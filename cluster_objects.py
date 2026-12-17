"""0.39.83 多服务器模型级放置：全局对象注册、定位与权限核心。

本模块只处理对象表/输入校验/映射/权限判定，不处理 HTTP、节点令牌、placement
运行时或节点回源网络：

- 全局对象主键 `obj_<32位小写hex>`；本地唯一四元组
  `(server_id, domain, kind, local_id)`，不同节点相同 local_id 不冲突，同节点
  同域同 kind 同 local_id 幂等返回同一全局 ID；
- 注册/更新只写中心共享元数据；`owner` 由调用方（中心从 placement 推导）给出，
  旧无 owner 行（NULL/空）默认仅管理员可见；
- 读取/删除先按全局 ID 定位并做 owner 鉴权；`expected_server_id` 不匹配按
  错节点 404（fail-closed，不泄露对象是否存在）；
- 旧只带本地 ID/文件名的兼容定位必须在当前 owner 可见范围内唯一匹配，重复
  即 fail-closed（ObjectAmbiguous / 位置约束返回空集）；
- 输入位置字段支持 object_id/upload_id/file_id/voice_id；命中已注册对象时
  位置是硬约束，无法唯一确定/跨 owner/冲突均 fail-closed；
- SQL 以 `?` 占位（pgdb 转换 openGauss `%s`），不使用 `ON CONFLICT`/`INSERT OR`
  等 SQLite 专有语法；DDL/迁移按 pg=True 走 openGauss
  `ADD COLUMN IF NOT EXISTS`，SQLite 走 PRAGMA 探测后 ALTER。
"""
from __future__ import annotations

import math
import re
import time
import uuid
from urllib.parse import unquote

DOMAINS = ("IMG", "VID", "TTS", "ASR", "OCR", "PADDLEOCR")
NAMESPACE_PREFIX = {"OCR": "/ocr/mineru", "PADDLEOCR": "/paddleocr"}
KINDS = frozenset({
    "task", "upload", "file", "asset", "output", "zip", "response_file",
    "job", "wav", "audio", "batch", "voice", "image", "thumbnail", "video",
    "history", "asr", "result", "book", "object",
})
LOCATOR_FIELDS = ("object_id", "upload_id", "file_id", "voice_id")
OBJECT_ID_RE = re.compile(r"^obj_[0-9a-f]{32}$")
_SERVER_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_STATUS_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_BAD_PERCENT_RE = re.compile(r"%(?![0-9A-Fa-f]{2})")

MAX_OBJECTS_PER_CALL = 256
MAX_LOCAL_ID_LEN = 256
MAX_PATH_LEN = 1024
MAX_OWNER_LEN = 256
MAX_SERVER_ID_LEN = 64
MAX_CREATED_FUTURE_S = 300.0
MAX_TIMESTAMP = 1e11
DEFAULT_LIST_LIMIT = 50
MAX_LIST_LIMIT = 200
MAX_LIST_OFFSET = 1_000_000

_REGISTER_KEYS = frozenset({
    "kind", "local_id", "local_path", "status", "created_at",
})
_REPORT_KEYS = frozenset({"object_id", "status", "local_path"})
_SORT_COLUMNS = {
    "created_at": "created_at",
    "updated_at": "updated_at",
    "object_id": "object_id",
    "kind": "kind",
    "domain": "domain",
    "status": "status",
}
_COLS = ("object_id", "server_id", "domain", "kind", "local_id",
         "local_path", "owner", "status", "created_at", "updated_at")
_SELECT_COLS = ",".join(_COLS)

_CREATE_TABLE = """CREATE TABLE IF NOT EXISTS cluster_objects(
    object_id TEXT PRIMARY KEY,
    server_id TEXT NOT NULL,
    domain TEXT NOT NULL,
    kind TEXT NOT NULL,
    local_id TEXT NOT NULL,
    local_path TEXT,
    owner TEXT,
    status TEXT,
    created_at DOUBLE PRECISION NOT NULL,
    updated_at DOUBLE PRECISION
)"""
_MIGRATION_COLUMNS = (
    ("owner", "TEXT"),
    ("local_path", "TEXT"),
    ("status", "TEXT"),
    ("created_at", "DOUBLE PRECISION"),
    ("updated_at", "DOUBLE PRECISION"),
)
_INDEXES = (
    "CREATE UNIQUE INDEX IF NOT EXISTS uq_cluster_objects_local "
    "ON cluster_objects(server_id, domain, kind, local_id)",
    "CREATE INDEX IF NOT EXISTS idx_cluster_objects_owner_created "
    "ON cluster_objects(owner, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_cluster_objects_created "
    "ON cluster_objects(created_at)",
)


class ObjectError(Exception):
    """对象核心异常基类。"""


class ObjectValidationError(ObjectError, ValueError):
    """输入非法（映射 HTTP 400）。"""


class ObjectConflict(ObjectError):
    """唯一键/owner/全局 ID 冲突（映射 HTTP 409）。"""


class ObjectAmbiguous(ObjectError):
    """旧本地标识在当前可见范围内重复匹配（映射 HTTP 409）。"""


class ObjectNotFound(ObjectError):
    """对象不存在或不属于指定节点（映射 HTTP 404）。"""


class ObjectForbidden(ObjectError):
    """越权或旧无 owner 非管理员访问（映射 HTTP 403）。"""


def _has_control(value: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in value)


def _ensure_utf8(value, field: str) -> str:
    """校验字符串可编码为 UTF-8（拒绝孤立 surrogate，避免落库 500）。"""
    if not isinstance(value, str):
        raise ObjectValidationError(f"{field} 非法")
    try:
        value.encode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        raise ObjectValidationError(f"{field} 非法")
    return value


def _finite_number(value, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ObjectValidationError(f"{field} 必须是有限数值")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ObjectValidationError(f"{field} 必须是有限数值")
    if not math.isfinite(number):
        raise ObjectValidationError(f"{field} 必须是有限数值")
    return number


def validate_server_id(value) -> str:
    value = _ensure_utf8(value, "server_id")
    if not value or len(value) > MAX_SERVER_ID_LEN:
        raise ObjectValidationError("server_id 非法")
    if not _SERVER_ID_RE.fullmatch(value):
        raise ObjectValidationError("server_id 非法")
    return value


def validate_domain(value) -> str:
    value = _ensure_utf8(value, "domain")
    dom = value.strip().upper()
    if dom not in DOMAINS:
        raise ObjectValidationError("domain 必须是 IMG/VID/TTS/ASR/OCR/PADDLEOCR")
    return dom


def validate_kind(value) -> str:
    value = _ensure_utf8(value, "kind")
    if value not in KINDS:
        raise ObjectValidationError("kind 非法")
    return value


def validate_owner(value) -> str:
    value = _ensure_utf8(value, "owner")
    if (not value or len(value) > MAX_OWNER_LEN
            or value != value.strip() or _has_control(value)):
        raise ObjectValidationError("owner 非法")
    if value.lower() in ("anonymous", "user:anonymous"):
        raise ObjectValidationError("owner 非法")
    return value


def _validate_identifier(value, field: str) -> str:
    value = _ensure_utf8(value, field)
    if (not value or len(value) > MAX_LOCAL_ID_LEN
            or value != value.strip() or _has_control(value)):
        raise ObjectValidationError(f"{field} 非法")
    if any(ch in value for ch in ("/", "\\", "?", "#")):
        raise ObjectValidationError(f"{field} 非法")
    if value in (".", ".."):
        raise ObjectValidationError(f"{field} 非法")
    return value


def validate_local_id(value) -> str:
    return _validate_identifier(value, "local_id")


def validate_object_id(value) -> str:
    value = _ensure_utf8(value, "object_id")
    if not OBJECT_ID_RE.fullmatch(value):
        raise ObjectValidationError("object_id 非法")
    return value


def _validate_path_layer(text: str, *, is_path: bool) -> None:
    if "\\" in text or _has_control(text):
        raise ObjectValidationError("local_path 非法")
    if "//" in text:
        raise ObjectValidationError("local_path 非法")
    if is_path:
        if any(seg in (".", "..") for seg in text.split("/")):
            raise ObjectValidationError("local_path 不允许路径穿越")
        return
    # 查询串每层先按 &、; 拆分量，再按 = 拆键值，再按 / 检查穿越段
    for item in re.split(r"[&;]", text):
        for component in item.split("="):
            if any(seg in (".", "..") for seg in component.split("/")):
                raise ObjectValidationError("local_path 不允许路径穿越")


def _validate_path_and_query_layer(text: str) -> None:
    """校验单个解码层：重新 partition('?') 分别校验 path 与 query。"""
    if "\\" in text or _has_control(text) or "#" in text:
        raise ObjectValidationError("local_path 非法")
    path_part, sep, query = text.partition("?")
    if not path_part or path_part == "/":
        raise ObjectValidationError("local_path 非法")
    _validate_path_layer(path_part, is_path=True)
    if sep:
        if not query or "?" in query:
            raise ObjectValidationError("local_path 查询串非法")
        _validate_path_layer(query, is_path=False)


def _validate_encoded_layers(raw: str) -> None:
    """最多 4 层循环解码直到稳定；每层重新 partition 并校验 path/query。"""
    _validate_path_and_query_layer(raw)
    current = raw
    for _ in range(4):
        try:
            nxt = unquote(current, errors="strict")
        except (UnicodeDecodeError, UnicodeEncodeError):
            raise ObjectValidationError("local_path 百分号编码非法")
        if nxt == current:
            return
        _validate_path_and_query_layer(nxt)
        current = nxt
    try:
        extra = unquote(current, errors="strict")
    except (UnicodeDecodeError, UnicodeEncodeError):
        raise ObjectValidationError("local_path 百分号编码非法")
    if extra != current:
        raise ObjectValidationError("local_path 编码层数过多")


def validate_path(value):
    if value is None:
        return None
    value = _ensure_utf8(value, "local_path")
    if not value or len(value) > MAX_PATH_LEN:
        raise ObjectValidationError("local_path 非法")
    if not value.startswith("/") or value.startswith("//"):
        raise ObjectValidationError("local_path 必须是以单个 / 开头的相对路径")
    if _has_control(value) or " " in value or "\\" in value or "#" in value:
        raise ObjectValidationError("local_path 非法")
    if _BAD_PERCENT_RE.search(value):
        raise ObjectValidationError("local_path 百分号编码非法")
    _validate_encoded_layers(value)
    return value


def validate_status(value) -> str:
    value = _ensure_utf8(value, "status")
    if not _STATUS_RE.fullmatch(value):
        raise ObjectValidationError("status 非法")
    return value


def validate_created_at(value, now: float) -> float:
    if value is None:
        return float(now)
    number = _finite_number(value, "created_at")
    if number < 0 or number > MAX_TIMESTAMP:
        raise ObjectValidationError("created_at 超出范围")
    if number > float(now) + MAX_CREATED_FUTURE_S:
        raise ObjectValidationError("created_at 不能超前当前时间")
    if number == 0:
        return float(now)
    return number


def _validate_now(now) -> float:
    if now is None:
        return time.time()
    number = _finite_number(now, "now")
    if number <= 0:
        raise ObjectValidationError("now 非法")
    return number


def _is_unique_violation(exc: Exception) -> bool:
    name = type(exc).__name__.lower()
    text = str(exc).lower()
    return ("unique" in name or "unique" in text
            or "duplicate key" in text or "duplicate entry" in text)


def build_object_url(domain: str, kind: str, local_id: str,
                     local_path, object_id: str) -> str:
    """构造中心全局对象 URL：OCR/PA 命名空间路径替换本地 ID，否则通用路径。"""
    del kind  # URL 规则只依赖 domain/path，保留参数便于调用方统一
    generic = f"/api/objects/{object_id}/content"
    prefix = NAMESPACE_PREFIX.get(domain)
    if not prefix or not local_path:
        return generic
    path_part, sep, query = local_path.partition("?")
    segments = path_part.split("/")
    replaced = False
    for idx, seg in enumerate(segments):
        if seg == local_id or unquote(seg) == local_id:
            segments[idx] = object_id
            replaced = True
            break
    if not replaced:
        return generic
    new_path = "/".join(segments)
    if new_path == prefix or new_path.startswith(prefix + "/"):
        out = new_path
    else:
        out = prefix + (new_path if new_path.startswith("/")
                        else "/" + new_path)
    if sep:
        out += "?" + query
    return out


def ensure_schema(conn, *, pg: bool = False) -> None:
    """创建/迁移 cluster_objects 表；不自行 commit，由调用方事务控制。"""
    conn.execute(_CREATE_TABLE)
    if pg:
        for col, typ in _MIGRATION_COLUMNS:
            conn.execute(
                f"ALTER TABLE cluster_objects ADD COLUMN IF NOT EXISTS "
                f"{col} {typ}")
    else:
        rows = conn.execute(
            "PRAGMA table_info(cluster_objects)").fetchall()
        existing = {str(r[1]) for r in rows if len(r) > 1}
        for col, typ in _MIGRATION_COLUMNS:
            if col not in existing:
                conn.execute(
                    f"ALTER TABLE cluster_objects ADD COLUMN {col} {typ}")
    for sql in _INDEXES:
        conn.execute(sql)


def _row_to_obj(row):
    if row is None:
        return None
    data = dict(zip(_COLS, row))
    if data.get("created_at") is not None:
        try:
            data["created_at"] = float(data["created_at"])
        except (TypeError, ValueError, OverflowError):
            data["created_at"] = None
    if data.get("updated_at") is not None:
        try:
            data["updated_at"] = float(data["updated_at"])
        except (TypeError, ValueError, OverflowError):
            data["updated_at"] = None
    return data


def public_object(obj: dict) -> dict:
    out = {key: obj.get(key) for key in _COLS}
    if obj.get("created_at") is not None:
        out["created_at"] = float(obj["created_at"])
    if obj.get("updated_at") is not None:
        out["updated_at"] = float(obj["updated_at"])
    out["url"] = build_object_url(
        obj.get("domain", ""), obj.get("kind", ""), obj.get("local_id", ""),
        obj.get("local_path"), obj.get("object_id", ""))
    return out


def _register_result(obj: dict) -> dict:
    return {
        "kind": obj["kind"],
        "local_id": obj["local_id"],
        "object_id": obj["object_id"],
        "url": build_object_url(obj["domain"], obj["kind"],
                                obj["local_id"], obj.get("local_path"),
                                obj["object_id"]),
    }


def _report_result(obj: dict) -> dict:
    return {
        "object_id": obj["object_id"],
        "kind": obj["kind"],
        "domain": obj["domain"],
        "local_id": obj["local_id"],
        "status": obj.get("status"),
        "local_path": obj.get("local_path"),
        "updated_at": obj.get("updated_at"),
        "url": build_object_url(obj["domain"], obj["kind"],
                                obj["local_id"], obj.get("local_path"),
                                obj["object_id"]),
    }


def _validate_register_object(raw, index: int, now: float) -> dict:
    if not isinstance(raw, dict):
        raise ObjectValidationError(f"objects[{index}] 必须是对象")
    extra = set(raw) - _REGISTER_KEYS
    if extra:
        raise ObjectValidationError(
            f"objects[{index}] 包含不支持的字段")
    if "kind" not in raw or "local_id" not in raw:
        raise ObjectValidationError(
            f"objects[{index}] 必须提供 kind 与 local_id")
    kind = validate_kind(raw.get("kind"))
    local_id = validate_local_id(raw.get("local_id"))
    local_path = None
    if "local_path" in raw and raw.get("local_path") is not None:
        local_path = validate_path(raw.get("local_path"))
    status = "queued"
    if "status" in raw and raw.get("status") is not None:
        status = validate_status(raw.get("status"))
    created_at = validate_created_at(raw.get("created_at"), now)
    return {
        "kind": kind,
        "local_id": local_id,
        "local_path": local_path,
        "status": status,
        "created_at": created_at,
    }


def register_objects(conn, *, server_id, domain, owner, objects, now=None,
                     id_factory=None, pg: bool = False) -> list[dict]:
    """注册对象批次（不 commit）；幂等键为本地四元组，全局 ID 冲突 409。

    pg=True 时在 SAVEPOINT 内执行 INSERT：openGauss/PostgreSQL 唯一冲突会使
    事务进入 aborted 状态，必须回滚到 savepoint 才能重新查询既有本地四元组。
    SQLite 约束错误不中止事务，无需 savepoint，避免最外层 RELEASE 提前提交批次。
    """
    sid = validate_server_id(server_id)
    dom = validate_domain(domain)
    own = validate_owner(owner)
    now_v = _validate_now(now)
    if not isinstance(objects, list):
        raise ObjectValidationError("objects 必须是数组")
    if not objects or len(objects) > MAX_OBJECTS_PER_CALL:
        raise ObjectValidationError(
            f"objects 数量必须在 1~{MAX_OBJECTS_PER_CALL} 之间")
    normalized = [
        _validate_register_object(raw, idx, now_v)
        for idx, raw in enumerate(objects)
    ]
    results = []
    for item in normalized:
        row = conn.execute(
            f"SELECT {_SELECT_COLS} FROM cluster_objects WHERE server_id=? "
            "AND domain=? AND kind=? AND local_id=?",
            (sid, dom, item["kind"], item["local_id"])).fetchone()
        existing = _row_to_obj(row)
        if existing is not None:
            if not existing.get("owner") or existing["owner"] != own:
                raise ObjectConflict("本地对象已存在但 owner 不一致")
            results.append(_register_result(existing))
            continue
        object_id = id_factory() if id_factory is not None else (
            "obj_" + uuid.uuid4().hex)
        if (not isinstance(object_id, str)
                or not OBJECT_ID_RE.fullmatch(object_id)):
            raise ObjectConflict("中心生成的全局对象 ID 非法")
        collision = conn.execute(
            f"SELECT {_SELECT_COLS} FROM cluster_objects WHERE object_id=?",
            (object_id,)).fetchone()
        if collision is not None:
            raise ObjectConflict("全局对象 ID 冲突")
        insert_params = (
            object_id, sid, dom, item["kind"], item["local_id"],
            item["local_path"], own, item["status"],
            item["created_at"], now_v)
        insert_sql = (
            "INSERT INTO cluster_objects(object_id,server_id,domain,kind,"
            "local_id,local_path,owner,status,created_at,updated_at) "
            "VALUES(?,?,?,?,?,?,?,?,?,?)")
        try:
            if pg:
                conn.execute("SAVEPOINT cluster_obj_insert")
                try:
                    conn.execute(insert_sql, insert_params)
                except Exception:
                    try:
                        conn.execute("ROLLBACK TO SAVEPOINT cluster_obj_insert")
                        conn.execute("RELEASE SAVEPOINT cluster_obj_insert")
                    except Exception:
                        pass
                    raise
                conn.execute("RELEASE SAVEPOINT cluster_obj_insert")
            else:
                conn.execute(insert_sql, insert_params)
        except Exception as exc:
            if _is_unique_violation(exc):
                # 跨进程并发：若另一个进程已用同一本地四元组注册，返回既有全局 ID
                row = conn.execute(
                    f"SELECT {_SELECT_COLS} FROM cluster_objects WHERE "
                    "server_id=? AND domain=? AND kind=? AND local_id=?",
                    (sid, dom, item["kind"], item["local_id"])).fetchone()
                existing = _row_to_obj(row)
                if existing is not None:
                    if (not existing.get("owner")
                            or existing["owner"] != own):
                        raise ObjectConflict("本地对象已存在但 owner 不一致")
                    results.append(_register_result(existing))
                    continue
                raise ObjectConflict("全局对象 ID 冲突")
            raise
        created = {
            "object_id": object_id,
            "server_id": sid,
            "domain": dom,
            "kind": item["kind"],
            "local_id": item["local_id"],
            "local_path": item["local_path"],
            "owner": own,
            "status": item["status"],
            "created_at": item["created_at"],
            "updated_at": now_v,
        }
        results.append(_register_result(created))
    return results


def _validate_report_object(raw, index: int) -> dict:
    if not isinstance(raw, dict):
        raise ObjectValidationError(f"objects[{index}] 必须是对象")
    extra = set(raw) - _REPORT_KEYS
    if extra:
        raise ObjectValidationError(
            f"objects[{index}] 包含不支持的字段")
    if "object_id" not in raw:
        raise ObjectValidationError(f"objects[{index}] 必须提供 object_id")
    object_id = validate_object_id(raw.get("object_id"))
    has_status = "status" in raw
    has_path = "local_path" in raw
    if not has_status and not has_path:
        raise ObjectValidationError(
            f"objects[{index}] 至少提供 status 或 local_path")
    status = validate_status(raw.get("status")) if has_status else None
    local_path = validate_path(raw.get("local_path")) if has_path else None
    if has_path and local_path is None:
        raise ObjectValidationError(
            f"objects[{index}].local_path 必须是字符串路径")
    return {
        "object_id": object_id,
        "has_status": has_status,
        "status": status,
        "has_path": has_path,
        "local_path": local_path,
    }


def report_objects(conn, *, server_id, objects, now=None) -> list[dict]:
    """按全局 ID 更新状态/路径（不依赖 placement，不创建对象，不 commit）。"""
    sid = validate_server_id(server_id)
    now_v = _validate_now(now)
    if not isinstance(objects, list):
        raise ObjectValidationError("objects 必须是数组")
    if not objects or len(objects) > MAX_OBJECTS_PER_CALL:
        raise ObjectValidationError(
            f"objects 数量必须在 1~{MAX_OBJECTS_PER_CALL} 之间")
    normalized = []
    seen = set()
    for idx, raw in enumerate(objects):
        item = _validate_report_object(raw, idx)
        if item["object_id"] in seen:
            raise ObjectValidationError("objects 中 object_id 重复")
        seen.add(item["object_id"])
        normalized.append(item)
    results = []
    for item in normalized:
        row = conn.execute(
            f"SELECT {_SELECT_COLS} FROM cluster_objects WHERE object_id=?",
            (item["object_id"],)).fetchone()
        existing = _row_to_obj(row)
        if existing is None:
            raise ObjectNotFound("对象不存在")
        if existing.get("server_id") != sid:
            raise ObjectNotFound("对象不属于当前节点")
        new_status = (item["status"] if item["has_status"]
                      else existing.get("status"))
        new_path = (item["local_path"] if item["has_path"]
                    else existing.get("local_path"))
        conn.execute(
            "UPDATE cluster_objects SET status=?, local_path=?, updated_at=? "
            "WHERE object_id=? AND server_id=?",
            (new_status, new_path, now_v, item["object_id"], sid))
        updated = dict(existing)
        updated["status"] = new_status
        updated["local_path"] = new_path
        updated["updated_at"] = now_v
        results.append(_report_result(updated))
    return results


def get_object(conn, object_id):
    if not isinstance(object_id, str) or not OBJECT_ID_RE.fullmatch(object_id):
        return None
    row = conn.execute(
        f"SELECT {_SELECT_COLS} FROM cluster_objects WHERE object_id=?",
        (object_id,)).fetchone()
    return _row_to_obj(row)


def authorize_object(obj, *, viewer_owner=None, is_admin=False) -> bool:
    """owner 鉴权：管理员全可；普通用户仅自己的对象；旧无 owner 仅管理员。"""
    if not isinstance(obj, dict):
        raise ObjectNotFound("对象不存在")
    if is_admin:
        return True
    owner = obj.get("owner")
    if not isinstance(owner, str) or not owner:
        raise ObjectForbidden("无权访问该对象")
    if (not isinstance(viewer_owner, str) or not viewer_owner
            or viewer_owner != owner):
        raise ObjectForbidden("无权访问该对象")
    return True


def get_authorized(conn, object_id, *, viewer_owner=None,
                   is_admin=False) -> dict:
    obj = get_object(conn, object_id)
    if obj is None:
        raise ObjectNotFound("对象不存在")
    authorize_object(obj, viewer_owner=viewer_owner, is_admin=is_admin)
    return obj


def locate_for_server(conn, object_id, server_id) -> dict:
    """节点回源定位：对象必须属于该 server，否则 404（不区分不存在/错节点）。"""
    sid = validate_server_id(server_id)
    obj = get_object(conn, object_id)
    if obj is None or obj.get("server_id") != sid:
        raise ObjectNotFound("对象不存在或不属于当前节点")
    return obj


def resolve_for_server_viewer(conn, object_id, server_id, *,
                              viewer_owner=None, is_admin=False) -> dict:
    obj = locate_for_server(conn, object_id, server_id)
    authorize_object(obj, viewer_owner=viewer_owner, is_admin=is_admin)
    return obj


def delete_object_record(conn, object_id, *, viewer_owner=None,
                         is_admin=False, expected_server_id=None) -> dict:
    """删除中心对象索引记录（不 commit）。

    节点回源删除由调用方先完成并确认成功后，再调用本函数删除索引；本函数只做
    定位/错节点 404/owner 鉴权与删除索引，不触碰节点文件。
    """
    obj = get_object(conn, object_id)
    if obj is None:
        raise ObjectNotFound("对象不存在")
    if expected_server_id is not None:
        sid = validate_server_id(expected_server_id)
        if obj.get("server_id") != sid:
            raise ObjectNotFound("对象不存在或不属于当前节点")
    authorize_object(obj, viewer_owner=viewer_owner, is_admin=is_admin)
    conn.execute("DELETE FROM cluster_objects WHERE object_id=?",
                 (obj["object_id"],))
    return obj


def _validate_list_limit(limit, offset) -> tuple[int, int]:
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise ObjectValidationError("limit 必须是整数")
    if limit < 1 or limit > MAX_LIST_LIMIT:
        raise ObjectValidationError(f"limit 必须在 1~{MAX_LIST_LIMIT} 之间")
    if isinstance(offset, bool) or not isinstance(offset, int):
        raise ObjectValidationError("offset 必须是整数")
    if offset < 0 or offset > MAX_LIST_OFFSET:
        raise ObjectValidationError(f"offset 必须在 0~{MAX_LIST_OFFSET} 之间")
    return limit, offset


def list_objects(conn, *, viewer_owner=None, is_admin=False, domain=None,
                 kind=None, status=None, server_id=None, sort="created_at",
                 order="desc", limit=DEFAULT_LIST_LIMIT, offset=0) -> dict:
    """聚合列表：统一 owner 过滤 + 白名单排序 + 有界分页。"""
    limit, offset = _validate_list_limit(limit, offset)
    if not isinstance(sort, str) or sort not in _SORT_COLUMNS:
        raise ObjectValidationError("sort 非法")
    if not isinstance(order, str) or order.lower() not in ("asc", "desc"):
        raise ObjectValidationError("order 必须是 asc/desc")
    direction = "ASC" if order.lower() == "asc" else "DESC"
    where = []
    params = []
    if not is_admin:
        if not isinstance(viewer_owner, str) or not viewer_owner:
            raise ObjectForbidden("需要登录身份")
        where.append("owner=?")
        params.append(viewer_owner)
    if domain is not None:
        where.append("domain=?")
        params.append(validate_domain(domain))
    if kind is not None:
        where.append("kind=?")
        params.append(validate_kind(kind))
    if status is not None:
        where.append("status=?")
        params.append(validate_status(status))
    if server_id is not None:
        where.append("server_id=?")
        params.append(validate_server_id(server_id))
    where_sql = (" WHERE " + " AND ".join(where)) if where else ""
    total_row = conn.execute(
        "SELECT COUNT(*) FROM cluster_objects" + where_sql,
        tuple(params)).fetchone()
    total = int(total_row[0] or 0) if total_row else 0
    column = _SORT_COLUMNS[sort]
    order_sql = f" ORDER BY {column} {direction} NULLS LAST"
    if column != "object_id":
        order_sql += f", object_id {direction} NULLS LAST"
    rows = conn.execute(
        f"SELECT {_SELECT_COLS} FROM cluster_objects{where_sql}"
        f"{order_sql} LIMIT ? OFFSET ?",
        tuple(params) + (limit, offset)).fetchall()
    return {
        "objects": [public_object(_row_to_obj(row)) for row in rows],
        "total": total,
        "limit": limit,
        "offset": offset,
    }


def _visible_local_rows(conn, local_id, *, viewer_owner=None,
                        is_admin=False, kinds=None, domain=None):
    where = ["local_id=?"]
    params = [local_id]
    if not is_admin:
        if not isinstance(viewer_owner, str) or not viewer_owner:
            return []
        where.append("owner=?")
        params.append(viewer_owner)
    if kinds:
        placeholders = ",".join("?" for _ in kinds)
        where.append(f"kind IN ({placeholders})")
        params.extend(kinds)
    if domain is not None:
        where.append("domain=?")
        params.append(domain)
    rows = conn.execute(
        f"SELECT {_SELECT_COLS} FROM cluster_objects WHERE "
        + " AND ".join(where) + " LIMIT 2",
        tuple(params)).fetchall()
    return [_row_to_obj(row) for row in rows]


def resolve_legacy_object(conn, local_id, *, viewer_owner=None,
                          is_admin=False, kind=None, domain=None) -> dict:
    """旧仅本地 ID/文件名兼容查询：当前可见范围内必须唯一匹配。"""
    lid = validate_local_id(local_id)
    kinds = None
    if kind is not None:
        kinds = (validate_kind(kind),)
    dom = validate_domain(domain) if domain is not None else None
    rows = _visible_local_rows(
        conn, lid, viewer_owner=viewer_owner, is_admin=is_admin,
        kinds=kinds, domain=dom)
    if not rows:
        raise ObjectNotFound("对象不存在")
    if len(rows) > 1:
        raise ObjectAmbiguous("旧本地标识存在重复匹配，拒绝猜测")
    return rows[0]


def _validate_locator_value(value) -> str:
    return _validate_identifier(value, "位置字段")


def resolve_input_servers(conn, fields, *, viewer_owner=None,
                          is_admin=False, domain=None, kinds=None):
    """解析输入定位字段 -> 硬约束 server 集合。

    返回 None 表示未提供任何位置字段（无约束）；返回空集合表示已绑定输入但
    无法在当前 owner 可见范围内唯一确定位置（调用方必须等待/fail-closed，不得
    改投其它节点报不存在）。
    """
    if fields is None:
        return None
    if not isinstance(fields, dict):
        raise ObjectValidationError("位置字段必须是对象")
    extra = set(fields) - set(LOCATOR_FIELDS)
    if extra:
        raise ObjectValidationError("不支持的位置字段")
    present = [(key, fields[key]) for key in LOCATOR_FIELDS
               if key in fields and fields[key] is not None]
    if not present:
        return None
    resolved = None
    for key, raw in present:
        value = _validate_locator_value(raw)
        if OBJECT_ID_RE.fullmatch(value):
            obj = get_object(conn, value)
            if obj is None:
                return set()
            try:
                authorize_object(obj, viewer_owner=viewer_owner,
                                 is_admin=is_admin)
            except ObjectForbidden:
                return set()
            if domain is not None and str(obj.get("domain") or "").upper() != str(domain).upper():
                return set()
            if kinds is not None and obj.get("kind") not in tuple(kinds):
                return set()
            server_id = obj.get("server_id")
            if not isinstance(server_id, str) or not server_id:
                return set()
        else:
            if key == "object_id" or value.startswith("obj_"):
                return set()
            if key == "upload_id":
                kinds = ("upload",)
            elif key == "file_id":
                kinds = ("file", "upload")
            else:  # voice_id
                kinds = ("voice",)
            rows = _visible_local_rows(
                conn, value, viewer_owner=viewer_owner, is_admin=is_admin,
                kinds=kinds, domain=domain)
            if len(rows) != 1:
                return set()
            if domain is not None and str(rows[0].get("domain") or "").upper() != str(domain).upper():
                return set()
            server_id = rows[0].get("server_id")
            if not isinstance(server_id, str) or not server_id:
                return set()
        current = {server_id}
        resolved = current if resolved is None else (resolved & current)
        if not resolved:
            return set()
    return resolved

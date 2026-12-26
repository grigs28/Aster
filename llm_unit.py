"""LLM 域 unit 控制原语（systemd 状态、启停、GPU 核验、空闲信号）。

全部系统调用（systemctl、docker、nvidia-smi、HTTP、/proc）都经可注入的
``host`` 对象；默认实现是 ``UnitHost``。判不了的情况一律返回 None /
"unknown" / False，不猜测。
"""
import json
import logging
import math
import os
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request

logger = logging.getLogger("llm_unit")

# 与 llm_schema.UNIT_DIR 一致的固定目录（不导入 llm_schema，保持原语独立）
UNIT_DIR = "/etc/systemd/system"


# --------------------------------------------------------------------- 工具

def _decode(value):
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", "ignore")
    return str(value)


def _run_cmd(argv, timeout):
    """执行命令并返回 (rc, stdout, stderr)；超时/异常不抛出。"""
    try:
        result = subprocess.run(argv, capture_output=True, text=True,
                                timeout=timeout)
        return (int(result.returncode), result.stdout or "",
                result.stderr or "")
    except subprocess.TimeoutExpired as e:
        return 124, _decode(e.stdout), _decode(e.stderr) or "timeout"
    except Exception as e:
        return 127, "", f"{type(e).__name__}: {e}"


def _docker_bin():
    if os.path.exists("/usr/bin/docker"):
        return "/usr/bin/docker"
    return shutil.which("docker") or "/usr/bin/docker"


def _read_cgroup(pid):
    try:
        pid = int(pid)
        if pid <= 0:
            return ""
        with open(f"/proc/{pid}/cgroup", "rb") as f:
            return f.read().decode("utf-8", "ignore")
    except Exception:
        return ""


def _parse_gpu_index_map(stdout):
    """解析 nvidia-smi --query-gpu=index,uuid 输出；空输出或任一非空行非法返回 None。"""
    mapping = {}
    for raw in str(stdout or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 2 or not parts[0].isdigit() or not parts[1]:
            return None
        idx = int(parts[0])
        if parts[1] in mapping and mapping[parts[1]] != idx:
            return None
        mapping[parts[1]] = idx
    return mapping or None


def _parse_gpu_apps_output(stdout, uuid_to_idx):
    """解析 nvidia-smi --query-compute-apps 输出；任一非空行非法返回 None。"""
    out = []
    for raw in str(stdout or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 3:
            return None
        try:
            pid = int(parts[0])
            mem_mb = int(float(parts[2]))
        except (TypeError, ValueError, OverflowError):
            return None
        if pid <= 0 or mem_mb < 0:
            return None
        gpu_idx = (uuid_to_idx or {}).get(parts[1])
        if gpu_idx is None:
            return None
        out.append((pid, gpu_idx, mem_mb))
    return out


def _gpu_uuid_index_map():
    """nvidia-smi UUID → GPU 索引；不可用返回 None。"""
    try:
        rr = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5)
        if rr.returncode != 0:
            return None
        mapping = _parse_gpu_index_map(rr.stdout)
        return mapping or None
    except Exception:
        return None


def _norm_unit(unit):
    """比较用的 unit 名：补 .service 后缀。"""
    text = str(unit or "").strip()
    if not text:
        return ""
    return text if text.endswith(".service") else text + ".service"


def _poll_step(timeout_s):
    try:
        t = float(timeout_s)
    except (TypeError, ValueError):
        t = 0.0
    if not math.isfinite(t) or t <= 0:
        return 0.01
    return min(0.2, max(0.01, t / 20.0))


# ----------------------------------------------------------------- 默认 host

def auth_headers(apikey) -> dict:
    """配置了 unit apikey 时的内部探测/转发头（空值返回 {}）。"""
    key = str(apikey or "").strip()
    if not key:
        return {}
    return {"Authorization": "Bearer " + key, "x-api-key": key}


class UnitHost:
    """默认 host 实现：systemctl、docker、urllib、/proc 与 nvidia-smi。"""

    def systemctl(self, *args, timeout=10.0):
        return _run_cmd(["systemctl"] + [str(a) for a in args], timeout)

    def docker(self, *args, timeout=10.0):
        return _run_cmd([_docker_bin()] + [str(a) for a in args], timeout)

    def http_get_text(self, url, timeout=3.0, headers=None, max_bytes=None):
        try:
            req = (urllib.request.Request(url, headers=headers)
                   if headers else url)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                if max_bytes is not None:
                    try:
                        limit = int(max_bytes)
                    except (TypeError, ValueError):
                        limit = 0
                    if limit <= 0:
                        return None
                    data = r.read(limit + 1)
                    if len(data) > limit:
                        return None
                    return data.decode("utf-8", "ignore")
                return r.read().decode("utf-8", "ignore")
        except Exception:
            return None

    def http_status(self, url, timeout=2.0, headers=None):
        try:
            req = (urllib.request.Request(url, headers=headers)
                   if headers else url)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                code = getattr(r, "status", None)
                if code is None:
                    code = r.getcode()
                return int(code)
        except urllib.error.HTTPError as e:
            try:
                return int(e.code)
            except Exception:
                return None
        except Exception:
            return None

    def gpu_apps(self):
        """[(pid, gpu_idx, used_mb)]；nvidia-smi 不可用/任一输出行非法返回 None。"""
        try:
            gpu_out = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,uuid",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5)
            if gpu_out.returncode != 0:
                return None
            uuid_to_idx = _parse_gpu_index_map(gpu_out.stdout)
            if uuid_to_idx is None:
                return None
            app_out = subprocess.run(
                ["nvidia-smi",
                 "--query-compute-apps=pid,gpu_uuid,used_memory",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5)
            if app_out.returncode != 0:
                return None
            return _parse_gpu_apps_output(app_out.stdout, uuid_to_idx)
        except Exception:
            return None

    def proc_unit(self, pid):
        """cgroup 对应的 systemd unit 名；非 systemd/读不到返回空串。"""
        raw = _read_cgroup(pid)
        m = re.search(r"system\.slice/(?:.*/)?([^/\s]+\.service)", raw)
        if not m:
            return ""
        unit = m.group(1)
        if unit.startswith("docker-") or unit.startswith("containerd-"):
            return ""
        return unit

    def proc_container(self, pid):
        """docker 容器 id；非容器/读不到返回空串。"""
        raw = _read_cgroup(pid)
        m = re.search(r"docker[-/]([0-9a-f]{12,64})\.scope", raw)
        if m:
            return m.group(1)
        m = re.search(r"/docker/([0-9a-f]{12,64})(?:/|$)", raw)
        return m.group(1) if m else ""

    def docker_gpus(self, container):
        """docker inspect 绑定 GPU 集合；无法确定/共享返回 None。"""
        ref = str(container or "").strip()
        if not ref:
            return None
        try:
            rr = subprocess.run(
                [_docker_bin(), "inspect", "--format",
                 "{{json .HostConfig.DeviceRequests}}", "--", ref],
                capture_output=True, text=True, timeout=5)
        except Exception:
            return None
        if rr.returncode != 0:
            return None
        try:
            reqs = json.loads((rr.stdout or "").strip() or "[]")
        except Exception:
            return None
        if not isinstance(reqs, list):
            return None
        gpus = set()
        found_req = False
        uuids = None
        for req in reqs:
            if not isinstance(req, dict):
                return None
            caps = req.get("Capabilities")
            cap_gpu = False
            if isinstance(caps, list):
                for c in caps:
                    if isinstance(c, list) and any(
                            isinstance(x, str) and x.lower() == "gpu"
                            for x in c):
                        cap_gpu = True
            if not cap_gpu:
                continue
            found_req = True
            driver = str(req.get("Driver") or "").strip().lower()
            if driver and driver != "nvidia":
                continue
            count = req.get("Count")
            if count not in (0, None):
                return None
            ids = req.get("DeviceIDs")
            if not isinstance(ids, list) or not ids:
                return None
            for item in ids:
                txt = str(item).strip()
                if not txt:
                    return None
                if txt.isdigit():
                    gpus.add(int(txt))
                else:
                    if uuids is None:
                        uuids = _gpu_uuid_index_map()
                    if not uuids or txt not in uuids:
                        return None
                    gpus.add(int(uuids[txt]))
        if not found_req or not gpus:
            return None
        return frozenset(gpus)

    def docker_container_name(self, container):
        """容器名（可选接口，用于把 cgroup 里的容器 id 对到 unit 的容器名）。"""
        ref = str(container or "").strip()
        if not ref:
            return ""
        rc, out, _err = self.docker(
            "inspect", "--format", "{{.Name}}", "--", ref, timeout=5.0)
        if rc != 0:
            return ""
        return (out or "").strip().lstrip("/")

    def docker_container_project(self, container):
        """容器所属 docker compose 项目名（可选接口）。"""
        ref = str(container or "").strip()
        if not ref:
            return ""
        rc, out, _err = self.docker(
            "inspect", "--format",
            '{{index .Config.Labels "com.docker.compose.project"}}',
            "--", ref, timeout=5.0)
        if rc != 0:
            return ""
        text = (out or "").strip()
        if not text or text.startswith("<"):
            return ""
        return text

    def docker_container_config_files(self, container):
        """容器所属 compose 配置文件列表（可选接口）。"""
        ref = str(container or "").strip()
        if not ref:
            return []
        rc, out, _err = self.docker(
            "inspect", "--format",
            '{{index .Config.Labels "com.docker.compose.project.config_files"}}',
            "--", ref, timeout=5.0)
        if rc != 0:
            return []
        text = (out or "").strip()
        if not text or text.startswith("<"):
            return []
        return [p.strip() for p in text.split(",") if p.strip()]

    def proc_start_epoch(self, pid):
        """把 /proc 启动刻度换成 wall-clock；未知返回 None。"""
        try:
            pid = int(pid)
            if pid <= 0:
                return None
            with open(f"/proc/{pid}/stat", "rb") as f:
                data = f.read()
            tail = data[data.rindex(b")") + 2:].split()
            ticks = int(tail[19])
            hz = int(os.sysconf("SC_CLK_TCK"))
            if ticks < 0 or hz <= 0:
                return None
            btime = None
            with open("/proc/stat", encoding="ascii") as f:
                for line in f:
                    if line.startswith("btime "):
                        btime = int(line.split()[1])
                        break
            if btime is None or btime <= 0:
                return None
            started = btime + ticks / float(hz)
            return started if math.isfinite(started) else None
        except (OSError, ValueError, TypeError, IndexError, AttributeError):
            return None

    def unit_dir(self):
        return UNIT_DIR


# --------------------------------------------------------------------- 原语

def unit_state(host, unit):
    """systemd 单元三态：active / inactive / unknown。"""
    try:
        _rc, out, _err = host.systemctl("is-active", unit, timeout=5.0)
    except Exception:
        return "unknown"
    text = (out or "").strip().lower()
    if text in ("active", "activating", "deactivating", "reloading",
                "refreshing"):
        return "active"
    if text in ("inactive", "failed", "dead"):
        return "inactive"
    return "unknown"


def _show_property(host, unit, prop):
    """读 systemctl show 的单个属性；读不到返回空串。兼容 --value 与 Key=Value。"""
    try:
        _rc, out, _err = host.systemctl(
            "show", unit, f"--property={prop}", "--value", timeout=10.0)
    except Exception:
        return ""
    text = out or ""
    if not text.strip():
        return ""
    lines = text.splitlines()
    prefix = f"{prop}="
    stripped = [line for line in lines if line.strip()]
    if stripped and all(line.startswith(prefix) for line in stripped):
        text = "\n".join(line[len(prefix):] for line in stripped)
    return text.strip()


def unit_pid(host, unit):
    """unit 的 MainPID；无/未知返回 None。"""
    raw = _show_property(host, unit, "MainPID")
    try:
        pid = int(raw.strip())
    except (TypeError, ValueError, AttributeError):
        return None
    return pid if pid > 0 else None


_GPUS_ENV_RE = re.compile(
    r"(?:^|\s)[\"']?CUDA_VISIBLE_DEVICES=[\"']?"
    r"([0-9]+(?:\s*,\s*[0-9]+)*)[\"']?(?=$|\s)")
_GPUS_FLAG_RE = re.compile(
    r"--gpus(?:=|\s+)[\"'\\]*device=([0-9]+(?:\s*,\s*[0-9]+)*)")


def _parse_gpu_list(text):
    if not text:
        return None
    out = set()
    for part in str(text).split(","):
        part = part.strip()
        if not part.isdigit():
            return None
        out.add(int(part))
    return frozenset(out) if out else None


def unit_declared_gpus(host, unit):
    """unit 声明的 GPU 集合；都没有声明返回 None。"""
    env = _show_property(host, unit, "Environment")
    m = _GPUS_ENV_RE.search(env or "")
    if m:
        parsed = _parse_gpu_list(m.group(1))
        if parsed is not None:
            return parsed
    exec_start = _show_property(host, unit, "ExecStart")
    gpus = set()
    for m in _GPUS_FLAG_RE.finditer(exec_start or ""):
        parsed = _parse_gpu_list(m.group(1))
        if parsed:
            gpus.update(parsed)
    return frozenset(gpus) if gpus else None


_NAME_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")
_PROJECT_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
_CONTAINER_ID_RE = re.compile(r"^[0-9a-f]{12,64}$")
# shell 元字符 / 变量引用：出现在参数值里一律失败关闭
_SHELL_META_RE = re.compile(r"[$`()|;&<>\n\r]")
_DOCKER_RUN_RE = re.compile(r"\bdocker\s+run\b([^;\n|&]*)")
_DOCKER_STOP_RE = re.compile(r"\bdocker\s+stop\b([^;\n|&]*)")
# compose 要一直看到参数值完整（含 ; | & 等），不能在这些字符处截断后误当静态值
_DOCKER_COMPOSE_RE = re.compile(r"\bdocker[\s-]+compose\b([^\n}]*)")
# compose 文件路径：只接受绝对路径与安全字符（无空白、无 shell 元字符、无 ..）
_COMPOSE_FILE_RE = re.compile(r"^/(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+$")


def _strip_quotes(text):
    text = str(text or "").strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        return text[1:-1]
    return text


def _quotes_balanced(text):
    """检查单/双引号是否配对；反斜杠转义按 shell 习惯跳过。"""
    quote = None
    escaped = False
    for ch in str(text or ""):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and quote != "'":
            escaped = True
            continue
        if quote is None:
            if ch in "\"'":
                quote = ch
        elif ch == quote:
            quote = None
    return quote is None


def _value_is_safe(value):
    """参数值静态安全校验：拒绝 shell 元字符、变量引用与不配对引号。"""
    text = str(value or "")
    if not text:
        return False
    if _SHELL_META_RE.search(text):
        return False
    return _quotes_balanced(text)


def _extract_docker_run_names(text):
    names = []
    for m in _DOCKER_RUN_RE.finditer(text):
        body = m.group(1)
        nm = re.search(
            r"--name(?:=|\s+)(?:\"([^\"]+)\"|'([^']+)'|"
            r"([A-Za-z0-9_][A-Za-z0-9_.-]*))", body)
        if not nm:
            continue
        name = next((g for g in nm.groups() if g), "")
        if _NAME_RE.match(name):
            names.append(name)
    return names


def _extract_docker_stop_names(text):
    names = []
    for m in _DOCKER_STOP_RE.finditer(text):
        body = m.group(1)
        if _SHELL_META_RE.search(body) or not _quotes_balanced(body):
            # 动态容器名/变量引用/引号不配对：不猜
            continue
        tokens = body.split()
        i = 0
        while i < len(tokens):
            tok = _strip_quotes(tokens[i])
            if tok.startswith("-"):
                if tok in ("-t", "--time", "-s", "--signal") and \
                        i + 1 < len(tokens):
                    i += 2
                    continue
                i += 1
                continue
            if _NAME_RE.match(tok):
                names.append(tok)
            i += 1
    return names


def _option_values(body, flags):
    values = []
    for flag in flags:
        pattern = re.compile(
            r"(?:^|\s)" + re.escape(flag) + r"(?:=|\s+)"
            r"(\"[^\"]*\"|'[^']*'|[^\s]+)")
        for m in pattern.finditer(body):
            values.append(m.group(1))
    return values


def _compose_file_safe(value):
    """compose -f 文件路径静态安全校验：绝对路径、无元字符、无 ..；不安全返回 None。"""
    text = _strip_quotes(value)
    if not text or not _value_is_safe(value):
        return None
    if not text.startswith("/"):
        return None
    if ".." in text.split("/"):
        return None
    if not _COMPOSE_FILE_RE.match(text):
        return None
    return text


def _extract_compose_specs(text):
    """解析 compose 命令：返回 (显式 -p 项目列表, 安全 -f 文件列表)。

    显式 -p 用项目标签查容器；无 -p 时用 -f 文件执行固定的
    ``docker compose -f <path> ps -q`` 查容器 ID。路径/项目值任一不安全则
    整条 compose 命令放弃；不从 -f 路径或默认规则猜测项目名。
    """
    projects = []
    files = []
    for m in _DOCKER_COMPOSE_RE.finditer(text):
        body = m.group(1)
        file_values = _option_values(body, ("-f", "--file"))
        proj_values = _option_values(body, ("-p", "--project-name"))
        # -f 与 -p 的值都要静态安全；任一不安全则整条 compose 命令放弃
        if any(not _value_is_safe(v) for v in file_values):
            continue
        if any(not _value_is_safe(v) for v in proj_values):
            continue
        parsed_files = []
        files_ok = True
        for raw in file_values:
            path = _compose_file_safe(raw)
            if path is None:
                files_ok = False
                break
            if path not in parsed_files:
                parsed_files.append(path)
        if not files_ok:
            continue
        parsed_projects = []
        for raw in proj_values:
            name = _strip_quotes(raw)
            if not name or not _value_is_safe(name):
                continue
            if _PROJECT_RE.match(name) and name not in parsed_projects:
                parsed_projects.append(name)
        for name in parsed_projects:
            if name not in projects:
                projects.append(name)
        if not parsed_projects:
            # 显式 -p 已有项目标签可查容器；仅无 -p 时保留 -f 文件
            for path in parsed_files:
                if path not in files:
                    files.append(path)
    return projects, files


def unit_containers(host, unit):
    """从 ExecStart/ExecStop 提取 unit 管理的容器名、compose 项目名与 compose 文件（分开返回）。"""
    exec_start = _show_property(host, unit, "ExecStart")
    exec_stop = _show_property(host, unit, "ExecStop")
    text = f"{exec_start}\n{exec_stop}"
    containers = []
    for name in (_extract_docker_run_names(text)
                 + _extract_docker_stop_names(text)):
        if name and name not in containers:
            containers.append(name)
    projects, files = _extract_compose_specs(text)
    out = {"containers": containers,
           "compose_projects": [n for n in projects if n]}
    if files:
        out["compose_files"] = [p for p in files if p]
    return out


def _proc_unit_safe(host, pid):
    try:
        value = host.proc_unit(pid)
    except Exception:
        return ""
    return _norm_unit(value)


def _proc_container_safe(host, pid):
    try:
        return str(host.proc_container(pid) or "").strip()
    except Exception:
        return ""


def _container_name(host, cid):
    fn = getattr(host, "docker_container_name", None)
    if not callable(fn):
        return ""
    try:
        return str(fn(cid) or "").strip().lstrip("/")
    except Exception:
        return ""


def _container_project(host, cid):
    fn = getattr(host, "docker_container_project", None)
    if not callable(fn):
        return ""
    try:
        return str(fn(cid) or "").strip()
    except Exception:
        return ""


def _normalize_config_files(values):
    out = set()
    for item in values or []:
        text = str(item or "").strip()
        if not text:
            continue
        out.add(os.path.normpath(text))
    return out


def _container_config_files(host, cid):
    """容器所属 compose 配置文件列表；无法读取返回空列表。"""
    if not cid:
        return []
    fn = getattr(host, "docker_container_config_files", None)
    if callable(fn):
        try:
            val = fn(cid)
        except Exception:
            return []
        if isinstance(val, (list, tuple, set)):
            return [str(p).strip() for p in val if str(p or "").strip()]
        if isinstance(val, str):
            return [p.strip() for p in val.split(",") if p.strip()]
        return []
    docker_fn = getattr(host, "docker", None)
    if not callable(docker_fn):
        return []
    try:
        res = docker_fn(
            "inspect", "--format",
            '{{index .Config.Labels "com.docker.compose.project.config_files"}}',
            "--", cid)
    except Exception:
        return []
    rc, out = _rc_out(res)
    if rc != 0:
        return []
    text = str(out or "").strip()
    if not text or text.startswith("<"):
        return []
    return [p.strip() for p in text.split(",") if p.strip()]


def _same_container_id(a, b):
    x = str(a or "").strip().lower()
    y = str(b or "").strip().lower()
    if not x or not y:
        return False
    if x == y:
        return True
    return len(x) >= 12 and len(y) >= 12 and (x.startswith(y) or y.startswith(x))


def _compose_file_has_container(host, path, cid):
    """回退归属：用固定参数 `docker compose -f <path> ps -q` 查容器 ID 是否包含 cid。"""
    safe = _compose_file_safe(path)
    if safe is None or not cid:
        return False
    fn = getattr(host, "docker", None)
    if not callable(fn):
        return False
    try:
        res = fn("compose", "-f", safe, "ps", "-q")
    except Exception:
        return False
    rc, out = _rc_out(res)
    if rc != 0:
        return False
    for item in str(out or "").split():
        if _CONTAINER_ID_RE.match(item) and _same_container_id(item, cid):
            return True
    return False


def _container_matches_unit(host, cid, spec):
    """容器进程归属：容器名精确匹配、compose 项目标签或配置文件精确匹配。"""
    if not cid or not isinstance(spec, dict):
        return False
    names = spec.get("containers") or []
    projects = spec.get("compose_projects") or []
    files = spec.get("compose_files") or []
    if cid in names:
        return True
    resolved = _container_name(host, cid)
    if resolved and resolved in names:
        return True
    if projects:
        project = _container_project(host, cid)
        if project and project in projects:
            return True
    if files:
        spec_files = _normalize_config_files(files)
        cont_files = _normalize_config_files(
            _container_config_files(host, cid))
        if spec_files and cont_files & spec_files:
            return True
        for path in files:
            if _compose_file_has_container(host, path, cid):
                return True
    return False


def unit_actual_gpus(host, unit):
    """unit 当前实际占用的 GPU 集合；GPU 探针不可用返回 None。"""
    try:
        apps = host.gpu_apps()
    except Exception:
        return None
    if apps is None:
        return None
    unit_norm = _norm_unit(unit)
    container_spec = None
    out = set()
    for app in apps or []:
        try:
            pid = app[0]
            gpu_i = int(app[1])
        except (TypeError, ValueError, IndexError):
            continue
        if _proc_unit_safe(host, pid) == unit_norm:
            out.add(gpu_i)
            continue
        cid = _proc_container_safe(host, pid)
        if not cid:
            continue
        if container_spec is None:
            container_spec = unit_containers(host, unit)
        if not _container_matches_unit(host, cid, container_spec):
            continue
        out.add(gpu_i)
        try:
            dg = host.docker_gpus(cid)
        except Exception:
            dg = None
        if dg:
            for g in dg:
                try:
                    out.add(int(g))
                except (TypeError, ValueError):
                    pass
    return frozenset(out)


_METRICS_LINE_RE = re.compile(
    r"^([A-Za-z_:][A-Za-z0-9_:]*)(?:\{[^}]*\})?\s+(\S+)")
_VLLM_RUNNING = "vllm:num_requests_running"
_VLLM_WAITING = "vllm:num_requests_waiting"


def _host_get_text(host, url, timeout, apikey="", max_bytes=None):
    hdrs = auth_headers(apikey)
    if max_bytes is not None:
        try:
            return host.http_get_text(url, timeout=timeout, headers=hdrs,
                                      max_bytes=max_bytes)
        except TypeError:
            pass
    if hdrs:
        try:
            return host.http_get_text(url, timeout=timeout, headers=hdrs)
        except TypeError:
            pass
    return host.http_get_text(url, timeout=timeout)


def _host_status(host, url, timeout, apikey=""):
    hdrs = auth_headers(apikey)
    if hdrs:
        try:
            return host.http_status(url, timeout=timeout, headers=hdrs)
        except TypeError:
            pass
    return host.http_status(url, timeout=timeout)


def idle_counts(host, kind, unit, port, apikey=""):
    """空闲信号 (active, queue)；取不到返回 None。

    kind=vllm 读 /metrics 的 num_requests_running/waiting（多行求和）；
    kind=other 读 systemd StatusText：IDLE→(0,0)、BUSY→(1,0)、其它 None。
    apikey 非空时内部探测同样携带鉴权头（鉴权型 unit 可正常判空闲）。
    """
    kind = str(kind or "")
    if kind == "vllm":
        try:
            port_i = int(port)
        except (TypeError, ValueError):
            return None
        url = f"http://127.0.0.1:{port_i}/metrics"
        try:
            text = _host_get_text(host, url, 3.0, apikey=apikey)
        except Exception:
            return None
        if not text:
            return None
        running = None
        waiting = None
        for raw in str(text).splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            m = _METRICS_LINE_RE.match(line)
            if not m:
                continue
            name, value_text = m.group(1), m.group(2)
            if name not in (_VLLM_RUNNING, _VLLM_WAITING):
                continue
            try:
                value = float(value_text)
            except (TypeError, ValueError):
                return None
            if not math.isfinite(value) or value < 0:
                return None
            if name == _VLLM_RUNNING:
                running = value if running is None else running + value
            else:
                waiting = value if waiting is None else waiting + value
        if running is None or waiting is None:
            return None
        return (int(round(running)), int(round(waiting)))
    if kind == "other":
        status = _show_property(host, unit, "StatusText").strip()
        if status == "IDLE":
            return (0, 0)
        if status == "BUSY":
            return (1, 0)
        return None
    return None


def is_ready(host, port, health_path="/health", timeout=2.0, apikey=""):
    """HTTP 健康检查是否返回 200（配置 apikey 时携带鉴权头）。"""
    try:
        port_i = int(port)
    except (TypeError, ValueError):
        return False
    path = str(health_path or "/health")
    if not path.startswith("/"):
        path = "/" + path
    url = f"http://127.0.0.1:{port_i}{path}"
    try:
        code = _host_status(host, url, timeout, apikey=apikey)
    except Exception:
        return False
    try:
        return int(code) == 200
    except (TypeError, ValueError):
        return False


def _normalize_timeout(timeout_s):
    try:
        value = float(timeout_s)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(value) or value < 0:
        return 0.0
    return value


_SERVED_MODEL_MAX_BYTES = 512 * 1024
_SERVED_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_SERVED_MODEL_MAX_COUNT = 64


def fetch_served_models(host, port, apikey="", timeout=5.0):
    """读取 unit 的 GET /v1/models 并返回 served 模型名列表；失败返回 None。

    固定访问 127.0.0.1:<port>（unit 需监听 127.0.0.1 或 0.0.0.0）；配置了
    apikey 时携带鉴权头。仅接受 JSON object.data[].id 字符串。
    """
    try:
        if isinstance(port, bool):
            return None
        port_i = int(port)
    except (TypeError, ValueError):
        return None
    if not 1 <= port_i <= 65535:
        return None
    url = f"http://127.0.0.1:{port_i}/v1/models"
    try:
        text = _host_get_text(host, url, timeout, apikey=apikey,
                              max_bytes=_SERVED_MODEL_MAX_BYTES)
    except Exception:
        return None
    if not text:
        return None
    try:
        if len(text.encode("utf-8", "ignore")) > _SERVED_MODEL_MAX_BYTES:
            return None
        data = json.loads(text)
    except Exception:
        return None
    if not isinstance(data, dict) or not isinstance(data.get("data"), list):
        return None
    out = []
    for item in data["data"]:
        if not isinstance(item, dict):
            continue
        mid = item.get("id")
        if not isinstance(mid, str):
            continue
        mid = mid.strip()
        if not _SERVED_MODEL_ID_RE.fullmatch(mid):
            continue
        if mid not in out:
            out.append(mid)
        if len(out) >= _SERVED_MODEL_MAX_COUNT:
            break
    return out


def start(host, unit, timeout_s, port=None, health_path="/health",
          apikey=""):
    """systemctl start 后等待就绪：给了 port 等健康检查 200，否则等 systemd active。

    总预算 timeout_s 覆盖 systemctl start 与就绪轮询，避免最坏翻倍。
    """
    timeout = _normalize_timeout(timeout_s)
    deadline = time.monotonic() + timeout
    try:
        rc, _out, _err = host.systemctl(
            "start", unit, timeout=max(1.0, timeout))
    except Exception:
        return False
    if rc not in (0, None):
        return False
    while True:
        if port is not None:
            if is_ready(host, port, health_path, apikey=apikey):
                return True
        else:
            if unit_state(host, unit) == "active":
                return True
        now = time.monotonic()
        if now >= deadline:
            return False
        remaining = deadline - now
        time.sleep(min(_poll_step(remaining), remaining))


def _wait_inactive_until(host, unit, deadline):
    while True:
        if unit_state(host, unit) == "inactive":
            return True
        now = time.monotonic()
        if now >= deadline:
            return False
        remaining = deadline - now
        time.sleep(min(_poll_step(remaining), remaining))


def _wait_inactive(host, unit, timeout_s):
    timeout = _normalize_timeout(timeout_s)
    return _wait_inactive_until(host, unit, time.monotonic() + timeout)


def _rc_out(result):
    try:
        return int(result[0]), str(result[1] or "")
    except Exception:
        return 0, ""


def _docker_kill_compose_projects(host, projects, seen=None):
    """compose 项目只通过项目标签查容器 ID，再按 ID docker kill；绝不对项目名 kill。"""
    if not projects:
        return
    fn = getattr(host, "docker", None)
    if not callable(fn):
        logger.warning("host 未提供 docker 调用接口，跳过 compose 容器处理: %s",
                       projects)
        return
    if seen is None:
        seen = set()
    for project in projects:
        project = str(project or "")
        if not _PROJECT_RE.match(project):
            logger.warning("跳过非法 compose 项目名: %r", project)
            continue
        try:
            res = fn("ps", "--filter",
                     f"label=com.docker.compose.project={project}", "-q")
        except Exception:
            logger.warning("docker ps 查询 compose 项目 %s 失败", project,
                           exc_info=True)
            continue
        rc, out = _rc_out(res)
        if rc != 0:
            logger.warning("docker ps 查询 compose 项目 %s 返回 %s",
                           project, rc)
            continue
        for cid in out.split():
            cid = cid.strip()
            if not _CONTAINER_ID_RE.match(cid):
                logger.warning("跳过非容器 ID 的 docker ps 输出: %r", cid)
                continue
            if cid in seen:
                continue
            seen.add(cid)
            try:
                fn("kill", cid)
            except Exception:
                logger.warning("docker kill 容器 %s 失败", cid,
                               exc_info=True)


def _docker_kill_compose_files(host, files, seen=None):
    """compose 文件只执行固定参数 `docker compose -f <path> ps -q` 查容器 ID 再 kill。"""
    if not files:
        return
    fn = getattr(host, "docker", None)
    if not callable(fn):
        logger.warning("host 未提供 docker 调用接口，跳过 compose 文件容器处理: %s",
                       files)
        return
    if seen is None:
        seen = set()
    for raw_path in files:
        path = _compose_file_safe(raw_path)
        if path is None:
            logger.warning("跳过非法 compose 文件路径: %r", raw_path)
            continue
        try:
            res = fn("compose", "-f", path, "ps", "-q")
        except Exception:
            logger.warning("docker compose -f %s ps -q 失败", path,
                           exc_info=True)
            continue
        rc, out = _rc_out(res)
        if rc != 0:
            logger.warning("docker compose -f %s ps -q 返回 %s", path, rc)
            continue
        for cid in out.split():
            cid = cid.strip()
            if not _CONTAINER_ID_RE.match(cid):
                logger.warning("跳过非容器 ID 的 compose ps 输出: %r", cid)
                continue
            if cid in seen:
                continue
            seen.add(cid)
            try:
                fn("kill", cid)
            except Exception:
                logger.warning("docker kill 容器 %s 失败", cid,
                               exc_info=True)


def _docker_kill_containers(host, containers):
    """只对明确的容器名执行 docker kill。"""
    if not containers:
        return
    fn = getattr(host, "docker", None)
    if not callable(fn):
        logger.warning("host 未提供 docker 调用接口，跳过 docker kill: %s",
                       containers)
        return
    for name in containers:
        name = str(name or "")
        if not _NAME_RE.match(name):
            logger.warning("跳过非法容器名: %r", name)
            continue
        try:
            fn("kill", name)
        except Exception:
            logger.warning("docker kill %s 调用失败", name, exc_info=True)


def _docker_stop_unit_containers(host, spec):
    if not isinstance(spec, dict):
        return
    containers = [str(c) for c in (spec.get("containers") or []) if c]
    projects = [str(p) for p in (spec.get("compose_projects") or []) if p]
    files = [str(p) for p in (spec.get("compose_files") or []) if p]
    _docker_kill_containers(host, containers)
    seen = set()
    _docker_kill_compose_projects(host, projects, seen=seen)
    _docker_kill_compose_files(host, files, seen=seen)


def stop_and_confirm(host, unit, timeout_s):
    """停 unit 并确认：先 systemctl stop；超时后才 systemctl kill；docker 型再处理容器。

    总预算 timeout_s 覆盖 stop 等待、kill 与再等待，避免最坏翻倍。
    """
    timeout = _normalize_timeout(timeout_s)
    deadline = time.monotonic() + timeout
    stop_issued = False
    try:
        host.systemctl("stop", unit, timeout=max(1.0, timeout))
        stop_issued = True
    except Exception:
        logger.warning("systemctl stop %s 调用失败", unit, exc_info=True)
    container_spec = unit_containers(host, unit)
    if _wait_inactive_until(host, unit, deadline):
        # systemctl stop 可能只杀掉 docker 客户端，容器仍需单独处理
        _docker_stop_unit_containers(host, container_spec)
        return True
    if not stop_issued:
        # stop 没有发出去：不允许 kill（避免带 Restart= 的 unit 被 systemd 拉起）
        return unit_state(host, unit) == "inactive"
    remaining = deadline - time.monotonic()
    try:
        host.systemctl(
            "kill", "--kill-who=all", "--signal=SIGKILL", unit,
            timeout=max(1.0, min(30.0, remaining if remaining > 0 else 0.0)))
    except Exception:
        logger.warning("systemctl kill %s 调用失败", unit, exc_info=True)
    _docker_stop_unit_containers(host, container_spec)
    if _wait_inactive_until(host, unit, deadline):
        return True
    return False


def release_verified(host, unit, gpus, vram_mb):
    """卸载核验：unit 非 active、目标卡无该 unit 进程、每卡显存不超过阈值。"""
    state = unit_state(host, unit)
    if state != "inactive":
        if state == "active":
            return (False, f"unit 仍在运行: {unit}")
        return (False, f"无法确认 unit {unit} 状态: {state}")
    try:
        vram_limit = float(vram_mb)
    except (TypeError, ValueError):
        return (False, f"显存阈值非法: {vram_mb!r}")
    target = set()
    for g in gpus or []:
        if isinstance(g, bool):
            continue
        try:
            target.add(int(g))
        except (TypeError, ValueError):
            continue
    try:
        apps = host.gpu_apps()
    except Exception:
        apps = None
    if apps is None:
        return (False, "GPU 探针不可用")
    unit_norm = _norm_unit(unit)
    container_spec = None
    totals = {}
    for app in apps or []:
        try:
            pid = app[0]
            gpu_i = int(app[1])
            mem = float(app[2])
        except (TypeError, ValueError, IndexError):
            continue
        if gpu_i not in target:
            continue
        totals[gpu_i] = totals.get(gpu_i, 0.0) + mem
        if _proc_unit_safe(host, pid) == unit_norm:
            return (False, f"目标卡 {gpu_i} 上仍有 {unit} 进程 pid={pid}")
        cid = _proc_container_safe(host, pid)
        if cid:
            if container_spec is None:
                container_spec = unit_containers(host, unit)
            if _container_matches_unit(host, cid, container_spec):
                return (False, f"目标卡 {gpu_i} 上仍有 {unit} "
                               f"容器进程 pid={pid} ({cid})")
    for gpu_i in sorted(totals):
        if totals[gpu_i] > vram_limit:
            return (False, f"GPU {gpu_i} 显存残留 "
                           f"{int(round(totals[gpu_i]))} MB "
                           f"超过阈值 {vram_limit:g} MB")
    return (True, "")


def list_unit_files(host):
    """列出 unit 目录下的普通 *.service 文件及状态（忽略子目录、符号链接、非普通文件）。"""
    try:
        directory = host.unit_dir()
    except Exception:
        return []
    names = []
    try:
        with os.scandir(directory) as it:
            for entry in it:
                if not entry.name.endswith(".service"):
                    continue
                try:
                    if entry.is_symlink():
                        continue
                    if not entry.is_file(follow_symlinks=False):
                        continue
                except OSError:
                    continue
                names.append(entry.name)
    except OSError:
        return []
    names.sort()
    return [{"name": name, "state": unit_state(host, name)} for name in names]

"""0.39.83 多服务器模型级放置：有界内存/磁盘暂存与可重放请求体。

本模块只处理“中心转发请求体”的内存/磁盘暂存、配额记账、安全目录、
可重放 ASGI receive 与文件型请求体；不处理放置选择、鉴权策略、签名头或
响应策略（由 app.py 编排）。

约束（0.40.23 大文件改造）：
- 单请求默认内存阈值 1 MiB；超过后整体 rollover 到专用临时目录；
- **不设固定单请求字节上限**（``max_request_bytes=0`` 表示不限；仅受磁盘配额
  与空闲水位约束），支持数 GB 上传/下载；显式给出正数上限时仍按实际字节 413；
- 全局内存预算 256 MiB（内存满转磁盘，不挤爆内存/磁盘任一方）；
- 默认磁盘配额不设固定上限，由 ``min_free_bytes``（默认 10 GiB）保护磁盘；
  显式设置正的全局/单域磁盘配额时仍按配额返回 429；
- 请求体读取 ``timeout`` 是**分块空闲超时**（两块之间无数据），不是整个大文件
  的总时长；持续传输的 GB 级请求不会被总时限截断；
- 目录权限 0700、临时文件 0600；磁盘创建/写入/读取失败返回 503，绝不回退为
  无界内存；
- 暂存句柄 close() 幂等，finally/超时/取消/异常路径释放字节记账并删除临时文件；
- 未鉴权暂存（请求体 apikey 尚未校验，Task 5b）的磁盘字节另有独立上限：默认
  全局 4 GiB、每域 1 GiB（显式正磁盘预算时仍按 ``ANON_DISK_RATIO`` 50% 派生），
  同一来源 IP 同时占用的未鉴权磁盘字节之和不超过 ``anon_ip_disk_budget``（默认
  256 MiB）；超出同样返回 429。校验成功后 ``promote_to_authenticated()`` 把占用
  转入已鉴权计量；
- ``RequestSpool.make_receive()`` 每次调用都从偏移 0 重放，供本地 call_next、
  重试或流式发送使用；``install_replay_receive`` 用于替换已消费流的 Request；
- 磁盘 I/O 走有界线程池，避免大量同步写阻塞中心事件循环。
"""
from __future__ import annotations

import asyncio
import os
import stat
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor

MIB = 1024 * 1024
DEFAULT_MEMORY_THRESHOLD = 1 * MIB
# 0 = 不设固定单请求上限（仅受磁盘配额/空闲水位约束）；显式正数仍生效
DEFAULT_MAX_BYTES = 0
DEFAULT_MEMORY_BUDGET = 256 * MIB
# 0 = 不设固定全局/单域磁盘配额，由 min_free_bytes 与真实磁盘容量约束
DEFAULT_DISK_BUDGET = 0
DEFAULT_DOMAIN_DISK_BUDGET = 0
# 未鉴权暂存磁盘上限：显式正磁盘预算时按比例派生；无固定磁盘预算时使用下值
ANON_DISK_RATIO = 0.5
DEFAULT_ANON_DISK_BUDGET = 4 * 1024 * MIB
DEFAULT_ANON_DOMAIN_DISK_BUDGET = 1024 * MIB
# 同一来源 IP 的未鉴权暂存请求同时占用的磁盘字节之和上限
DEFAULT_ANON_IP_DISK_BUDGET = 256 * MIB
DEFAULT_MIN_FREE_BYTES = 10 * 1024 * MIB
DEFAULT_CHUNK_SIZE = 64 * 1024
DEFAULT_IO_WORKERS = 4
SPOOL_DIR_MODE = 0o700
SPOOL_FILE_MODE = 0o600
_UNSET = object()

# 有界磁盘 I/O 执行器；不随并发请求无限创建线程。
_IO_EXECUTOR = ThreadPoolExecutor(
    max_workers=max(1, int(os.environ.get(
        "IMAGEHUB_FORWARD_SPOOL_IO_WORKERS", DEFAULT_IO_WORKERS))),
    thread_name_prefix="aster-spool-io")


async def _run_io(func, *args):
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_IO_EXECUTOR, func, *args)


class SpoolError(Exception):
    """暂存错误基类，status_code 供 HTTP 层映射。"""

    status_code = 500
    error = "spool_error"

    def __init__(self, message="", *, reason=None, limit=None, received=None,
                 status_code=None, error=None):
        super().__init__(message or self.error)
        self.reason = reason
        self.limit = limit
        self.received = received
        if status_code is not None:
            self.status_code = status_code
        if error is not None:
            self.error = error


class SpoolTooLarge(SpoolError):
    status_code = 413
    error = "request_too_large"


class SpoolQuotaExceeded(SpoolError):
    status_code = 429
    error = "spool_quota_exceeded"


class SpoolStorageError(SpoolError):
    status_code = 503
    error = "spool_storage_unavailable"


class SpoolTimeout(SpoolError):
    status_code = 408
    error = "request_body_timeout"


class SpoolAborted(SpoolError):
    status_code = 400
    error = "request_aborted"


# 常用别名，便于调用方/测试以更通用命名引用
RequestTooLarge = SpoolTooLarge
QuotaExceeded = SpoolQuotaExceeded
DiskError = SpoolStorageError


def _as_int(value, default, *, minimum=0):
    try:
        n = int(value)
    except (TypeError, ValueError):
        return default
    return n if n >= minimum else default


def ensure_spool_dir(path):
    """创建并校验中心专用暂存目录（0700）；失败映射 503。"""
    if not path:
        raise SpoolStorageError("spool directory not configured",
                                reason="spool_dir_unset")
    try:
        os.makedirs(path, mode=SPOOL_DIR_MODE, exist_ok=True)
        st = os.lstat(path)
        if not stat.S_ISDIR(st.st_mode):
            raise SpoolStorageError("spool path is not a directory",
                                    reason="spool_dir_invalid")
        mode = stat.S_IMODE(st.st_mode)
        # 去掉 group/other 权限（安全目录）；不修复属主自身不可写目录，
        # 让磁盘故障按 503 fail-closed 暴露而不是擅自改权限。
        if mode & 0o077:
            os.chmod(path, SPOOL_DIR_MODE)
    except SpoolError:
        raise
    except OSError as e:
        raise SpoolStorageError("cannot prepare spool directory",
                                reason="spool_dir_failed") from e
    return path


class SpoolBudget:
    """跨请求共享的内存/磁盘/域磁盘配额与空闲水位记账。"""

    def __init__(self, memory_budget=DEFAULT_MEMORY_BUDGET,
                 disk_budget=DEFAULT_DISK_BUDGET,
                 domain_disk_budget=DEFAULT_DOMAIN_DISK_BUDGET,
                 min_free_bytes=DEFAULT_MIN_FREE_BYTES,
                 spool_dir=None, *, memory_threshold=_UNSET,
                 max_request_bytes=_UNSET,
                 chunk_size=DEFAULT_CHUNK_SIZE,
                 anon_disk_budget=None, anon_domain_disk_budget=None,
                 anon_ip_disk_budget=None):
        threshold_defaulted = memory_threshold is _UNSET
        if threshold_defaulted:
            memory_threshold = DEFAULT_MEMORY_THRESHOLD
        if max_request_bytes is _UNSET:
            max_request_bytes = DEFAULT_MAX_BYTES
        self.memory_budget = max(0, int(memory_budget))
        self.disk_budget = max(0, int(disk_budget))
        self.domain_disk_budget = max(0, int(domain_disk_budget))
        self.min_free_bytes = max(0, int(min_free_bytes))
        self.memory_threshold = max(0, int(memory_threshold))
        self.max_request_bytes = max(0, int(max_request_bytes))
        if (self.max_request_bytes > 0
                and self.memory_threshold > self.max_request_bytes):
            if threshold_defaulted:
                self.memory_threshold = self.max_request_bytes
            else:
                raise ValueError(
                    "memory_threshold must not exceed max_request_bytes")
        self.chunk_size = _as_int(chunk_size, DEFAULT_CHUNK_SIZE, minimum=1)
        self.spool_dir = spool_dir
        # 未鉴权上限：未显式配置时按对应预算派生（属性可事后调整）
        self.anon_disk_budget = anon_disk_budget
        self.anon_domain_disk_budget = anon_domain_disk_budget
        self.anon_ip_disk_budget = (
            DEFAULT_ANON_IP_DISK_BUDGET if anon_ip_disk_budget is None
            else max(0, int(anon_ip_disk_budget)))
        self.lock = threading.RLock()
        self.memory_used = 0
        self.disk_used = 0
        self.domain_disk = {}
        # 未鉴权暂存的磁盘字节计量（全局 / 每域 / 每来源 IP）
        self.anon_disk_used = 0
        self.anon_domain_disk = {}
        self.anon_ip_disk = {}

    # ---- 未鉴权上限（默认按对应预算的 ANON_DISK_RATIO 派生） ----
    @property
    def anon_disk_budget(self):
        if self._anon_disk_budget is not None:
            return self._anon_disk_budget
        if self.disk_budget <= 0:
            return int(DEFAULT_ANON_DISK_BUDGET)
        return int(self.disk_budget * ANON_DISK_RATIO)

    @anon_disk_budget.setter
    def anon_disk_budget(self, value):
        self._anon_disk_budget = (None if value is None
                                  else max(0, int(value)))

    @property
    def anon_domain_disk_budget(self):
        if self._anon_domain_disk_budget is not None:
            return self._anon_domain_disk_budget
        if self.domain_disk_budget <= 0:
            return int(DEFAULT_ANON_DOMAIN_DISK_BUDGET)
        return int(self.domain_disk_budget * ANON_DISK_RATIO)

    @anon_domain_disk_budget.setter
    def anon_domain_disk_budget(self, value):
        self._anon_domain_disk_budget = (None if value is None
                                         else max(0, int(value)))

    # ---- 内存记账 ----
    def try_reserve_memory(self, n):
        n = int(n)
        if n <= 0:
            return True
        with self.lock:
            if self.memory_used + n > self.memory_budget:
                return False
            self.memory_used += n
            return True

    def reserve_memory(self, n):
        n = int(n)
        if n <= 0:
            return
        with self.lock:
            if self.memory_used + n > self.memory_budget:
                raise SpoolQuotaExceeded(
                    "spool memory budget exceeded", reason="memory_quota",
                    limit=self.memory_budget, received=self.memory_used + n)
            self.memory_used += n

    def release_memory(self, n):
        n = int(n)
        if n <= 0:
            return
        with self.lock:
            self.memory_used = max(0, self.memory_used - n)

    # ---- 磁盘记账 ----
    def free_bytes(self):
        if not self.spool_dir:
            raise SpoolStorageError("spool directory not configured",
                                    reason="spool_dir_unset")
        try:
            st = os.statvfs(self.spool_dir)
        except OSError as e:
            raise SpoolStorageError("cannot stat spool filesystem",
                                    reason="spool_statvfs_failed") from e
        return int(st.f_bavail) * int(st.f_frsize)

    def reserve_disk(self, domain, n, *, anon=False, source=None):
        """预留 n 字节磁盘；``anon=True`` 时同时受未鉴权上限约束并计入未鉴权
        计量（``source`` 给出来源 IP 时再受每 IP 字节上限约束）。任何一项超限
        抛 429 且不改变任何计量。"""
        n = int(n)
        if n <= 0:
            return
        key = str(domain or "")
        with self.lock:
            cur_dom = self.domain_disk.get(key, 0)
            if (self.domain_disk_budget > 0
                    and cur_dom + n > self.domain_disk_budget):
                raise SpoolQuotaExceeded(
                    "spool domain disk quota exceeded",
                    reason="domain_disk_quota",
                    limit=self.domain_disk_budget, received=cur_dom + n)
            if (self.disk_budget > 0
                    and self.disk_used + n > self.disk_budget):
                raise SpoolQuotaExceeded(
                    "spool global disk quota exceeded", reason="disk_quota",
                    limit=self.disk_budget, received=self.disk_used + n)
            if anon:
                self._check_anon_quota_locked(key, n, source)
            if self.min_free_bytes > 0:
                free = self.free_bytes()
                if free - n < self.min_free_bytes:
                    raise SpoolQuotaExceeded(
                        "spool disk free space below watermark",
                        reason="disk_low_space",
                        limit=self.min_free_bytes, received=n)
            self.disk_used += n
            self.domain_disk[key] = cur_dom + n
            if anon:
                self._anon_take_locked(key, n, source)

    def _check_anon_quota_locked(self, key, n, source):
        """持锁检查未鉴权上限：每域 → 全局 → 每来源 IP；预算 0 表示不限。"""
        cur_anon_dom = self.anon_domain_disk.get(key, 0)
        dom_limit = self.anon_domain_disk_budget
        if dom_limit > 0 and cur_anon_dom + n > dom_limit:
            raise SpoolQuotaExceeded(
                "spool anonymous domain disk quota exceeded",
                reason="anon_domain_disk_quota",
                limit=dom_limit,
                received=cur_anon_dom + n)
        glob_limit = self.anon_disk_budget
        if glob_limit > 0 and self.anon_disk_used + n > glob_limit:
            raise SpoolQuotaExceeded(
                "spool anonymous disk quota exceeded",
                reason="anon_disk_quota",
                limit=glob_limit,
                received=self.anon_disk_used + n)
        ip = str(source or "")
        if ip:
            cur_ip = self.anon_ip_disk.get(ip, 0)
            ip_limit = self.anon_ip_disk_budget
            if ip_limit > 0 and cur_ip + n > ip_limit:
                raise SpoolQuotaExceeded(
                    "per-source anonymous spool bytes exceeded",
                    reason="anon_ip_disk_quota",
                    limit=ip_limit, received=cur_ip + n)

    def _anon_take_locked(self, key, n, source):
        self.anon_disk_used += n
        self.anon_domain_disk[key] = self.anon_domain_disk.get(key, 0) + n
        ip = str(source or "")
        if ip:
            self.anon_ip_disk[ip] = self.anon_ip_disk.get(ip, 0) + n

    def _anon_release_locked(self, key, n, source):
        self.anon_disk_used = max(0, self.anon_disk_used - n)
        cur = self.anon_domain_disk.get(key, 0) - n
        if cur > 0:
            self.anon_domain_disk[key] = cur
        else:
            self.anon_domain_disk.pop(key, None)
        ip = str(source or "")
        if ip:
            cur_ip = self.anon_ip_disk.get(ip, 0) - n
            if cur_ip > 0:
                self.anon_ip_disk[ip] = cur_ip
            else:
                self.anon_ip_disk.pop(ip, None)

    def release_disk(self, domain, n, *, anon=False, source=None):
        """释放 ``reserve_disk`` 预留的字节；``anon``/``source`` 必须与预留时
        一致（已 ``promote_disk`` 的占用只释放总量）。"""
        n = int(n)
        if n <= 0:
            return
        key = str(domain or "")
        with self.lock:
            self.disk_used = max(0, self.disk_used - n)
            cur = self.domain_disk.get(key, 0) - n
            if cur > 0:
                self.domain_disk[key] = cur
            else:
                self.domain_disk.pop(key, None)
            if anon:
                self._anon_release_locked(key, n, source)

    def promote_disk(self, domain, n, *, source=None):
        """未鉴权占用转入已鉴权：总量与域计量不变，只扣减未鉴权（全局/域/
        每来源 IP）计量。"""
        n = int(n)
        if n <= 0:
            return
        key = str(domain or "")
        with self.lock:
            self._anon_release_locked(key, n, source)

    def anon_ip_would_exceed(self, source, n):
        """读体前预检：来源 IP 已占用的未鉴权磁盘字节 + 声明长度是否超上限。

        ``anon_ip_disk_budget <= 0`` 与写入路径一致表示该项不限，不预拒绝。
        """
        ip = str(source or "")
        if not ip:
            return False
        n = int(n)
        with self.lock:
            limit = self.anon_ip_disk_budget
            if limit <= 0:
                return False
            return self.anon_ip_disk.get(ip, 0) + n > limit

    def domain_used(self, domain):
        key = str(domain or "")
        with self.lock:
            return int(self.domain_disk.get(key, 0))

    domain_disk_used = domain_used

    def anon_domain_used(self, domain):
        key = str(domain or "")
        with self.lock:
            return int(self.anon_domain_disk.get(key, 0))

    anon_domain_disk_used = anon_domain_used

    def anon_ip_disk_used(self, source):
        ip = str(source or "")
        with self.lock:
            return int(self.anon_ip_disk.get(ip, 0))

    def snapshot(self):
        with self.lock:
            return {
                "memory_used": self.memory_used,
                "memory_budget": self.memory_budget,
                "disk_used": self.disk_used,
                "disk_budget": self.disk_budget,
                "domain_disk": dict(self.domain_disk),
                "domain_disk_budget": self.domain_disk_budget,
                "min_free_bytes": self.min_free_bytes,
                "memory_threshold": self.memory_threshold,
                "max_request_bytes": self.max_request_bytes,
                "spool_dir": self.spool_dir,
                "anon_disk_used": self.anon_disk_used,
                "anon_disk_budget": self.anon_disk_budget,
                "anon_domain_disk": dict(self.anon_domain_disk),
                "anon_domain_disk_budget": self.anon_domain_disk_budget,
                "anon_ip_disk_budget": self.anon_ip_disk_budget,
            }


class _MemoryReader:
    """从内存分片列表中按偏移读取，避免复制整个请求体。"""

    is_file = False

    def __init__(self, spool, parts):
        self._spool = spool
        self._parts = parts
        self._idx = 0
        self._off = 0
        self._closed = False
        self._lock = threading.Lock()

    def read(self, n=-1):
        with self._lock:
            if self._closed:
                return b""
            if n is None or n < 0:
                n = None
            out = bytearray()
            while self._idx < len(self._parts):
                part = self._parts[self._idx]
                avail = len(part) - self._off
                if avail <= 0:
                    self._idx += 1
                    self._off = 0
                    continue
                if n is None:
                    take = avail
                else:
                    take = min(avail, n - len(out))
                if take <= 0:
                    break
                if self._off == 0 and take == len(part):
                    out.extend(part)
                else:
                    out.extend(part[self._off:self._off + take])
                self._off += take
                if self._off >= len(part):
                    self._idx += 1
                    self._off = 0
                if n is not None and len(out) >= n:
                    break
            return bytes(out)

    def close(self):
        with self._lock:
            self._closed = True
            self._parts = []
        self._spool._forget_reader(self)


class _FileReader:
    """磁盘暂存文件的独立只读句柄（每次重放/发送新开，互不干扰）。"""

    is_file = True

    def __init__(self, spool, path):
        self._spool = spool
        self._lock = threading.Lock()
        try:
            self._fp = open(path, "rb")
        except OSError as e:
            self._fp = None
            raise SpoolStorageError("cannot open spool file for reading",
                                    reason="spool_read_open_failed") from e
        self._closed = False

    def read(self, n=-1):
        with self._lock:
            if self._closed or self._fp is None:
                return b""
            try:
                if n is None or n < 0:
                    return self._fp.read()
                return self._fp.read(int(n))
            except OSError as e:
                raise SpoolStorageError("cannot read spool file",
                                        reason="spool_read_failed") from e

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            fp = self._fp
            self._fp = None
        if fp is not None:
            try:
                fp.close()
            except OSError:
                pass
        self._spool._forget_reader(self)


class RequestSpool:
    """单次请求体的有界暂存（内存 <= 阈值，超出整体 rollover 到磁盘）。"""

    def __init__(self, budget, domain="",
                 memory_threshold=None, max_bytes=None, chunk_size=None,
                 allow_disk=True, prefer_disk=False, anon=False, source=None):
        if not isinstance(budget, SpoolBudget):
            raise TypeError("budget must be SpoolBudget")
        self.budget = budget
        self.domain = str(domain or "")
        # 未鉴权暂存：磁盘字节计入未鉴权上限与来源 IP 上限，校验成功后升级
        self.anon = bool(anon)
        self.source = str(source or "")
        self.memory_threshold = int(
            budget.memory_threshold if memory_threshold is None
            else memory_threshold)
        self.max_bytes = int(
            budget.max_request_bytes if max_bytes is None else max_bytes)
        self.chunk_size = _as_int(
            budget.chunk_size if chunk_size is None else chunk_size,
            DEFAULT_CHUNK_SIZE, minimum=1)
        self.allow_disk = bool(allow_disk)
        # 已知 Content-Length 明显超过内存阈值时可从第一块直接落盘
        self._prefer_disk = bool(prefer_disk)
        self._lock = threading.RLock()
        self._closed = False
        self._parts = []
        self._size = 0
        self._received = 0
        self._disk_fp = None
        self._disk_path = None
        self._mem_reserved = 0
        self._disk_reserved = 0
        self._readers = set()
        self._active_io = 0

    # ---- 状态属性 ----
    @property
    def size(self):
        with self._lock:
            return self._size

    @property
    def received(self):
        with self._lock:
            return self._received

    @property
    def closed(self):
        with self._lock:
            return self._closed

    @property
    def on_disk(self):
        with self._lock:
            return self._disk_fp is not None and not self._closed

    @property
    def in_memory(self):
        with self._lock:
            return self._disk_fp is None and not self._closed

    @property
    def disk_path(self):
        with self._lock:
            return self._disk_path

    def _check_size_locked(self, incoming):
        new_size = self._size + incoming
        self._received = new_size
        if self.max_bytes > 0 and new_size > self.max_bytes:
            raise SpoolTooLarge(
                "request body exceeds limit",
                limit=self.max_bytes, received=new_size)
        return new_size

    def _forget_reader(self, reader):
        with self._lock:
            self._readers.discard(reader)

    # ---- 写入 ----
    async def write(self, chunk):
        """追加一个实际接收分块（保持原始字节，不解析/不重编码）。"""
        if chunk is None:
            return
        if not isinstance(chunk, (bytes, bytearray, memoryview)):
            chunk = bytes(chunk)
        if not chunk:
            return
        if isinstance(chunk, memoryview):
            chunk = chunk.tobytes()
        elif isinstance(chunk, bytearray):
            chunk = bytes(chunk)
        with self._lock:
            if self._closed:
                raise SpoolStorageError("spool closed", reason="spool_closed")
            # 所有分支先按实际字节数检查硬上限（含内存快路径）
            new_size = self._size + len(chunk)
            if self.max_bytes > 0 and new_size > self.max_bytes:
                self._received = new_size
                raise SpoolTooLarge(
                    "request body exceeds limit",
                    limit=self.max_bytes, received=new_size)
            self._received = new_size
            # 快路径：仍在内存阈值与内存预算内，无需线程切换
            if self._disk_fp is None and not self.allow_disk:
                if new_size > self.memory_threshold:
                    raise SpoolQuotaExceeded(
                        "spool disk disabled", reason="disk_disabled",
                        limit=self.memory_threshold, received=new_size)
                if self.budget.try_reserve_memory(len(chunk)):
                    self._parts.append(chunk)
                    self._mem_reserved += len(chunk)
                    self._size = new_size
                    return
                raise SpoolQuotaExceeded(
                    "spool memory budget exceeded", reason="memory_quota",
                    limit=self.budget.memory_budget,
                    received=self.budget.memory_used + len(chunk))
            if (self._disk_fp is None and not self._prefer_disk
                    and new_size <= self.memory_threshold):
                if self.budget.try_reserve_memory(len(chunk)):
                    self._size = new_size
                    self._parts.append(chunk)
                    self._mem_reserved += len(chunk)
                    return
            # 需要磁盘（首次 rollover 或已在磁盘）：放到有界 I/O 线程池
        await _run_io(self._write_disk_path_sync, chunk)

    def _detach_locked(self):
        """在持有 _lock 时摘除全部资源，返回给锁外清理。"""
        readers = list(self._readers)
        self._readers.clear()
        fp = self._disk_fp
        self._disk_fp = None
        path = self._disk_path
        self._disk_path = None
        parts = self._parts
        self._parts = []
        mem_reserved = self._mem_reserved
        self._mem_reserved = 0
        disk_reserved = self._disk_reserved
        self._disk_reserved = 0
        anon = self.anon
        return readers, fp, path, parts, mem_reserved, disk_reserved, anon

    def _cleanup_resources(self, resources):
        (readers, fp, path, _parts, mem_reserved, disk_reserved,
         anon) = resources
        for reader in readers:
            try:
                reader.close()
            except Exception:
                pass
        if fp is not None:
            try:
                fp.close()
            except OSError:
                pass
        if path is not None:
            try:
                os.unlink(path)
            except OSError:
                pass
        if mem_reserved:
            self.budget.release_memory(mem_reserved)
        if disk_reserved:
            self.budget.release_disk(self.domain, disk_reserved, anon=anon,
                                     source=self.source)

    def promote_to_authenticated(self):
        """未鉴权暂存校验成功：把已占用的磁盘字节转入已鉴权计量。

        总量与域计量不变，只扣减未鉴权（全局/域/来源 IP）计量；之后 close()
        只释放总量。幂等；已关闭或仍有在途磁盘 I/O 时不升级并返回 False
        （此时保持未鉴权计量，释放路径仍然自洽）。
        """
        with self._lock:
            if not self.anon:
                return False
            if self._closed or self._active_io > 0:
                return False
            n = self._disk_reserved
            self.anon = False
        if n:
            self.budget.promote_disk(self.domain, n, source=self.source)
        return True

    def _finish_io_or_cleanup(self):
        """I/O 线程结束时调用：若 close 已请求且无在途 I/O，则摘除资源清理。"""
        cleanup = None
        with self._lock:
            self._active_io = max(0, self._active_io - 1)
            if self._closed and self._active_io == 0:
                cleanup = self._detach_locked()
        if cleanup is not None:
            self._cleanup_resources(cleanup)
        return cleanup is not None

    def _write_disk_path_sync(self, chunk):
        with self._lock:
            if self._closed:
                raise SpoolStorageError("spool closed", reason="spool_closed")
            new_size = self._size + len(chunk)
            if self.max_bytes > 0 and new_size > self.max_bytes:
                self._received = new_size
                raise SpoolTooLarge(
                    "request body exceeds limit",
                    limit=self.max_bytes, received=new_size)
            self._received = new_size
            if self._disk_fp is None:
                if not self._prefer_disk and \
                        new_size <= self.memory_threshold:
                    if self.budget.try_reserve_memory(len(chunk)):
                        self._parts.append(chunk)
                        self._mem_reserved += len(chunk)
                        self._size = new_size
                        return
                if not self.allow_disk:
                    raise SpoolQuotaExceeded(
                        "spool disk disabled", reason="disk_disabled",
                        limit=self.memory_threshold, received=new_size)
                self._active_io += 1
                spill = True
                parts_snapshot = list(self._parts)
                old_mem_reserved = self._mem_reserved
                total = new_size
                fp_existing = None
            else:
                self._active_io += 1
                spill = False
                parts_snapshot = None
                old_mem_reserved = 0
                total = None
                fp_existing = self._disk_fp
            # 预留与失败释放必须使用同一 anon/source 快照
            anon = self.anon
        if spill:
            self._do_spill_io(chunk, parts_snapshot, total,
                              old_mem_reserved, anon)
        else:
            self._do_append_io(chunk, fp_existing, new_size, anon)

    def _do_spill_io(self, chunk, parts_snapshot, total, old_mem_reserved,
                     anon=False):
        reserved = False
        fd = None
        path = None
        fp_new = None
        error = None
        try:
            ensure_spool_dir(self.budget.spool_dir)
            self.budget.reserve_disk(self.domain, total, anon=anon,
                                     source=self.source)
            reserved = True
            fd, path = tempfile.mkstemp(prefix="fhspool-",
                                        dir=self.budget.spool_dir)
            os.fchmod(fd, SPOOL_FILE_MODE)
            fp_new = os.fdopen(fd, "w+b")
            fd = None
            for part in parts_snapshot:
                fp_new.write(part)
            fp_new.write(chunk)
            fp_new.flush()
        except BaseException as e:
            error = e
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
            if fp_new is not None:
                try:
                    fp_new.close()
                except OSError:
                    pass
            if path is not None:
                try:
                    os.unlink(path)
                except OSError:
                    pass
            if reserved:
                self.budget.release_disk(self.domain, total, anon=anon,
                                         source=self.source)
        if error is None:
            aborted = False
            cleanup = None
            with self._lock:
                self._active_io = max(0, self._active_io - 1)
                if self._closed:
                    aborted = True
                    if self._active_io == 0:
                        cleanup = self._detach_locked()
                else:
                    self._disk_fp = fp_new
                    fp_new = None
                    self._disk_path = path
                    path = None
                    self._parts = []
                    self._mem_reserved = 0
                    self._disk_reserved = total
                    self._size = total
            if aborted:
                if reserved:
                    self.budget.release_disk(self.domain, total, anon=anon,
                                             source=self.source)
                if fp_new is not None:
                    try:
                        fp_new.close()
                    except OSError:
                        pass
                if path is not None:
                    try:
                        os.unlink(path)
                    except OSError:
                        pass
                if cleanup is not None:
                    self._cleanup_resources(cleanup)
                raise SpoolStorageError("spool closed", reason="spool_closed")
            if old_mem_reserved:
                self.budget.release_memory(old_mem_reserved)
            return
        self._finish_io_or_cleanup()
        if isinstance(error, OSError):
            raise SpoolStorageError("cannot create spool file",
                                    reason="spool_create_failed") from error
        raise error

    def _do_append_io(self, chunk, fp, new_size, anon=False):
        reserved = False
        error = None
        try:
            self.budget.reserve_disk(self.domain, len(chunk), anon=anon,
                                     source=self.source)
            reserved = True
            fp.write(chunk)
            fp.flush()
        except BaseException as e:
            error = e
            if reserved:
                self.budget.release_disk(self.domain, len(chunk), anon=anon,
                                         source=self.source)
        if error is None:
            aborted = False
            cleanup = None
            with self._lock:
                self._active_io = max(0, self._active_io - 1)
                if self._closed:
                    aborted = True
                    if self._active_io == 0:
                        cleanup = self._detach_locked()
                else:
                    self._disk_reserved += len(chunk)
                    self._size = new_size
            if aborted:
                self.budget.release_disk(self.domain, len(chunk), anon=anon,
                                         source=self.source)
                if cleanup is not None:
                    self._cleanup_resources(cleanup)
                raise SpoolStorageError("spool closed", reason="spool_closed")
            return
        self._finish_io_or_cleanup()
        if isinstance(error, OSError):
            raise SpoolStorageError("cannot write spool file",
                                    reason="spool_write_failed") from error
        raise error

    # ---- 读取/重放 ----
    def _open_disk_reader(self, path):
        # 磁盘 open 不在 _lock 内执行，避免慢盘阻塞 close()
        reader = _FileReader(self, path)
        with self._lock:
            if self._closed:
                try:
                    reader._fp.close()
                except Exception:
                    pass
                reader._closed = True
                raise SpoolStorageError("spool closed", reason="spool_closed")
            self._readers.add(reader)
        return reader

    def open_reader(self):
        with self._lock:
            if self._closed:
                raise SpoolStorageError("spool closed", reason="spool_closed")
            if self._disk_fp is not None:
                path = self._disk_path
                disk = True
                reader = None
            else:
                disk = False
                reader = _MemoryReader(self, list(self._parts))
                self._readers.add(reader)
                path = None
        if disk:
            reader = self._open_disk_reader(path)
        return reader

    def make_request_data(self):
        """返回 (data, closer) 供 urllib 作为请求体；文件型只在落盘时使用。"""
        with self._lock:
            if self._closed:
                raise SpoolStorageError("spool closed", reason="spool_closed")
            if self._size == 0:
                return None, None
            if self._disk_fp is None:
                # 内存请求体 <= 1 MiB，有界
                return b"".join(self._parts), None
            path = self._disk_path
        reader = self._open_disk_reader(path)
        return reader, reader.close

    def iter_chunks_sync(self, chunk_size=None):
        size = _as_int(chunk_size or self.chunk_size, DEFAULT_CHUNK_SIZE,
                       minimum=1)
        reader = self.open_reader()
        try:
            while True:
                if reader.is_file:
                    b = reader.read(size)
                else:
                    b = reader.read(size)
                if not b:
                    break
                yield b
        finally:
            reader.close()

    def read_all(self):
        return b"".join(self.iter_chunks_sync())

    def make_receive(self, chunk_size=None):
        """返回可重放的 ASGI receive；每次调用都从 offset 0 重新读取。"""
        size = _as_int(chunk_size or self.chunk_size, DEFAULT_CHUNK_SIZE,
                       minimum=1)
        with self._lock:
            if self._closed:
                raise SpoolStorageError("spool closed", reason="spool_closed")
            total = self._size
            if self._disk_fp is not None:
                path = self._disk_path
                disk = True
                reader = None
            else:
                disk = False
                reader = _MemoryReader(self, list(self._parts))
                self._readers.add(reader)
                path = None
        if disk:
            reader = self._open_disk_reader(path)
        state = {"done": False, "pos": 0}

        async def receive():
            if state["done"]:
                return {"type": "http.disconnect"}
            try:
                if reader.is_file:
                    chunk = await _run_io(reader.read, size)
                else:
                    chunk = reader.read(size)
            except BaseException:
                reader.close()
                state["done"] = True
                raise
            if not chunk:
                reader.close()
                state["done"] = True
                return {"type": "http.request", "body": b"",
                        "more_body": False}
            state["pos"] += len(chunk)
            more = state["pos"] < total
            if not more:
                reader.close()
                state["done"] = True
            return {"type": "http.request", "body": chunk, "more_body": more}

        return receive

    replay_receive = make_receive
    receive = make_receive

    def close(self):
        """幂等清理：不等待在途慢盘 I/O 锁；无在途 I/O 时立即释放。"""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._active_io > 0:
                # 由在途 I/O 线程结束时的 _finish_io_or_cleanup/_do_* 清理
                return
            resources = self._detach_locked()
        self._cleanup_resources(resources)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        self.close()
        return False

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def install_replay_receive(request, spool, chunk_size=None):
    """把已消费请求流的 Request 替换为 spool 的可重放 receive。

    同时复位 Starlette ``_CachedRequest`` 的消费状态，使 BaseHTTPMiddleware
    的 ``call_next`` 能在本地路由路径继续流式读取请求体。
    """
    receive = spool.make_receive(chunk_size=chunk_size)
    try:
        request._receive = receive
    except Exception:
        pass
    for attr, value in (("_stream_consumed", False),
                        ("_wrapped_rcv_consumed", False),
                        ("_wrapped_rcv_disconnected", False)):
        if hasattr(request, attr) or attr.startswith("_wrapped_rcv"):
            try:
                setattr(request, attr, value)
            except Exception:
                pass
    for attr in ("_body", "_json"):
        if hasattr(request, attr):
            try:
                delattr(request, attr)
            except Exception:
                pass
    if hasattr(request, "_form"):
        try:
            request._form = None
        except Exception:
            pass
    return receive


def replay_receive(spool, chunk_size=None):
    return spool.make_receive(chunk_size=chunk_size)


def _iter_async(chunks):
    """把同步可迭代对象包装为异步迭代器（bytes 本身视为单个块）。"""
    if hasattr(chunks, "__aiter__"):
        return chunks

    async def gen():
        if isinstance(chunks, (bytes, bytearray, memoryview)):
            yield chunks
            return
        for item in chunks:
            yield item

    return gen()


async def spool_stream(chunks, *, budget, domain="", max_bytes=None,
                       memory_threshold=None, content_length=None,
                       timeout=None, allow_disk=True, chunk_size=None,
                       anon=False, source=None):
    """从异步/同步分块流读取请求体到有界 spool。

    任何异常（超时、取消、读错、413/429/503）都会在本函数内清理暂存并释放
    配额；成功时返回的 RequestSpool 由调用方负责 close()。
    ``anon=True``（未鉴权暂存）时磁盘字节同时受未鉴权上限与 ``source``（来源
    IP）字节上限约束；校验成功后调用 ``spool.promote_to_authenticated()``。
    """
    limit = int(budget.max_request_bytes if max_bytes is None else max_bytes)
    declared = None
    if content_length is not None:
        try:
            declared = int(content_length)
        except (TypeError, ValueError):
            declared = None
        if limit > 0 and declared is not None and declared > limit:
            raise SpoolTooLarge("declared Content-Length exceeds limit",
                                limit=limit, received=declared)
    threshold = (budget.memory_threshold if memory_threshold is None
                 else int(memory_threshold))
    prefer_disk = declared is not None and declared > threshold
    spool = RequestSpool(budget, domain, memory_threshold=threshold,
                         max_bytes=limit, chunk_size=chunk_size,
                         allow_disk=allow_disk, prefer_disk=prefer_disk,
                         anon=anon, source=source)

    async def _consume():
        try:
            it = _iter_async(chunks).__aiter__()
            while True:
                if timeout is not None:
                    try:
                        chunk = await asyncio.wait_for(
                            it.__anext__(), timeout=timeout)
                    except StopAsyncIteration:
                        break
                    except asyncio.TimeoutError:
                        raise SpoolTimeout(
                            "request body idle timeout") from None
                else:
                    try:
                        chunk = await it.__anext__()
                    except StopAsyncIteration:
                        break
                await spool.write(chunk)
            return spool
        except BaseException:
            spool.close()
            raise

    try:
        return await _consume()
    except BaseException:
        spool.close()
        raise


def _content_length_from_request(request):
    headers = getattr(request, "headers", None)
    if headers is None:
        return None
    try:
        raw = headers.get("content-length")
    except Exception:
        raw = None
    if raw is None:
        try:
            for k, v in headers.items():
                if str(k).lower() == "content-length":
                    raw = v
                    break
        except Exception:
            raw = None
    if raw is None or raw == "":
        return None
    try:
        n = int(str(raw).strip())
    except (TypeError, ValueError):
        return None
    return n if n >= 0 else None


async def spool_request(request, *, budget, domain="", max_bytes=None,
                        memory_threshold=None, timeout=None,
                        allow_disk=True, chunk_size=None,
                        content_length=None, anon=False, source=None):
    """按 request.stream() 分块暂存请求体（不使用完整 request.body()）。"""
    if content_length is None:
        content_length = _content_length_from_request(request)
    stream = request.stream()
    return await spool_stream(
        stream, budget=budget, domain=domain, max_bytes=max_bytes,
        memory_threshold=memory_threshold, content_length=content_length,
        timeout=timeout, allow_disk=allow_disk, chunk_size=chunk_size,
        anon=anon, source=source)

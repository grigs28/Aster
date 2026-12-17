"""openGauss（PostgreSQL 协议）后端：连接池 + sqlite 风格兼容层。

仅当设置 IMAGEHUB_PG_DSN（或 IMAGEHUB_PG_HOST 等分项）时启用；
未设置时 app.py 继续走本地 SQLite。

兼容点：
- `?` 占位符 → `%s`
- `PRAGMA ...` 直接忽略
- `conn.execute(sql, params)` 返回带 fetchone/fetchall 的游标
- 每连接设置 search_path=imagehub,public
- readonly=True 时设置会话只读，归还连接前复位
- 连接归还幂等；异常/垃圾回收时自动归还，坏连接直接丢弃
"""
import os
import threading

import psycopg2
from psycopg2 import pool as pgpool

_BROKEN = (psycopg2.OperationalError, psycopg2.InterfaceError)


def _schema():
    return os.environ.get("IMAGEHUB_PG_SCHEMA", "imagehub").strip() or "imagehub"


def dsn():
    """按当前环境变量计算 DSN（延迟到调用时，确保 .env 已加载）。"""
    value = os.environ.get("IMAGEHUB_PG_DSN", "").strip()
    if value:
        return value
    host = os.environ.get("IMAGEHUB_PG_HOST", "").strip()
    if not host:
        return ""
    return " ".join([
        f"host={host}",
        f"port={os.environ.get('IMAGEHUB_PG_PORT', '5432')}",
        f"user={os.environ.get('IMAGEHUB_PG_USER', 'grigs')}",
        f"password={os.environ.get('IMAGEHUB_PG_PASSWORD', '')}",
        f"dbname={os.environ.get('IMAGEHUB_PG_DB', 'postgres')}",
        "connect_timeout=5",
    ])


def enabled():
    return bool(dsn())


class Cursor:
    def __init__(self, cur):
        self._c = cur

    def fetchone(self):
        return self._c.fetchone()

    def fetchall(self):
        return self._c.fetchall()

    def fetchmany(self, size=None):
        return self._c.fetchmany(size) if size else self._c.fetchmany()

    @property
    def rowcount(self):
        return self._c.rowcount

    @property
    def description(self):
        return self._c.description

    def close(self):
        try:
            self._c.close()
        except Exception:
            pass


class Conn:
    """psycopg2 连接的 sqlite 风格包装；close 幂等并归还连接池。"""

    def __init__(self, raw, pool, readonly=False):
        self._raw = raw
        self._pool = pool
        self._readonly = readonly
        self._closed = False
        self._broken = False

    # ---- sqlite 风格接口 ----
    def execute(self, sql, params=None):
        text = (sql or "").strip()
        if text.upper().startswith("PRAGMA"):
            return Cursor(self._raw.cursor())
        try:
            cur = self._raw.cursor()
            cur.execute((sql or "").replace("?", "%s"), params or None)
            return Cursor(cur)
        except _BROKEN:
            self._broken = True
            raise

    def cursor(self):
        return Cursor(self._raw.cursor())

    def commit(self):
        try:
            self._raw.commit()
        except _BROKEN:
            self._broken = True
            raise

    def rollback(self):
        try:
            self._raw.rollback()
        except Exception:
            self._broken = True

    # ---- 生命周期 ----
    def close(self):
        if self._closed:
            return
        self._closed = True
        raw = self._raw
        try:
            if self._readonly:
                try:
                    with raw.cursor() as c:
                        c.execute("SET default_transaction_read_only = off")
                    raw.commit()
                except Exception:
                    self._broken = True
            else:
                try:
                    raw.rollback()
                except Exception:
                    self._broken = True
        finally:
            try:
                self._pool.putconn(raw, close=self._broken)
            except Exception:
                try:
                    raw.close()
                except Exception:
                    pass

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc_type is not None:
                self.rollback()
        finally:
            self.close()
        return False


_pool = None
_pool_lock = threading.Lock()


def _get_pool():
    global _pool
    with _pool_lock:
        if _pool is None:
            _pool = pgpool.ThreadedConnectionPool(
                1, 32, dsn(),
                keepalives=1, keepalives_idle=60,
                keepalives_interval=10, keepalives_count=3,
                application_name="imagehub")
        return _pool


def connect(readonly=False):
    if not enabled():
        raise RuntimeError("openGauss 未配置")
    pool = _get_pool()
    raw = None
    for _attempt in (1, 2):
        raw = pool.getconn()
        try:
            with raw.cursor() as c:
                # 空闲连接可能已被服务端/网络超时断开：先探测，坏连接直接丢弃重取
                c.execute("SELECT 1")
                c.fetchone()
                c.execute(f"SET search_path TO {_schema()}, public")
                if readonly:
                    c.execute("SET default_transaction_read_only = on")
            raw.commit()
            return Conn(raw, pool, readonly=readonly)
        except Exception:
            try:
                pool.putconn(raw, close=True)
            except Exception:
                pass
            raw = None
    raise RuntimeError("openGauss 连接初始化失败")


_SCHEMA_READY = False
_SCHEMA_LOCK = threading.Lock()

_DDL = [
    """CREATE TABLE IF NOT EXISTS jobs(
        id TEXT PRIMARY KEY, prompt TEXT, models TEXT,
        created DOUBLE PRECISION, results TEXT,
        status TEXT DEFAULT 'done', project TEXT, owner TEXT)""",
    "ALTER TABLE jobs ADD COLUMN IF NOT EXISTS owner TEXT",
    """CREATE TABLE IF NOT EXISTS users(
        id TEXT PRIMARY KEY, username TEXT, display_name TEXT,
        is_admin INTEGER DEFAULT 0, source TEXT DEFAULT 'yz',
        synced_at DOUBLE PRECISION, updated_at DOUBLE PRECISION)""",
    """CREATE TABLE IF NOT EXISTS api_keys(
        id SERIAL PRIMARY KEY, name TEXT, key_hash TEXT UNIQUE,
        role TEXT DEFAULT 'user', enabled INTEGER DEFAULT 1,
        created DOUBLE PRECISION, last_used DOUBLE PRECISION,
        quota_json TEXT, key_plain TEXT)""",
    """CREATE TABLE IF NOT EXISTS audit(
        id SERIAL PRIMARY KEY, actor TEXT, action TEXT,
        detail TEXT, created DOUBLE PRECISION)""",
    """CREATE TABLE IF NOT EXISTS presets(
        id SERIAL PRIMARY KEY, kind TEXT, value TEXT,
        created DOUBLE PRECISION, UNIQUE(kind, value))""",
    """CREATE TABLE IF NOT EXISTS projects(
        id TEXT PRIMARY KEY, name TEXT, owner TEXT,
        created DOUBLE PRECISION)""",
    """CREATE TABLE IF NOT EXISTS assets(
        id TEXT PRIMARY KEY, project_id TEXT, kind TEXT, path TEXT,
        meta TEXT, created DOUBLE PRECISION)""",
    """CREATE TABLE IF NOT EXISTS tts_audio(
        id TEXT PRIMARY KEY, created DOUBLE PRECISION NOT NULL,
        variant TEXT, text TEXT, language TEXT, speaker TEXT,
        instruct TEXT, file TEXT, duration DOUBLE PRECISION,
        elapsed DOUBLE PRECISION, size INTEGER,
        status TEXT DEFAULT 'ok', error TEXT,
        model TEXT, grp TEXT, voice TEXT, owner TEXT, server_id TEXT)""",
    "ALTER TABLE tts_audio ADD COLUMN IF NOT EXISTS owner TEXT",
    "ALTER TABLE tts_audio ADD COLUMN IF NOT EXISTS server_id TEXT",
    """CREATE TABLE IF NOT EXISTS asr_results(
        id TEXT PRIMARY KEY, created DOUBLE PRECISION NOT NULL,
        model TEXT, language TEXT, text TEXT, chars INTEGER,
        duration DOUBLE PRECISION, elapsed DOUBLE PRECISION,
        rtf DOUBLE PRECISION, owner TEXT, server_id TEXT)""",
    "ALTER TABLE asr_results ADD COLUMN IF NOT EXISTS server_id TEXT",
    """CREATE TABLE IF NOT EXISTS tts_books(
        id TEXT PRIMARY KEY, name TEXT, source_path TEXT, encoding TEXT,
        chapters INTEGER, chars INTEGER, created DOUBLE PRECISION)""",
    """CREATE TABLE IF NOT EXISTS tts_book_chapters(
        book_id TEXT, idx INTEGER, title TEXT, chars INTEGER,
        status TEXT DEFAULT 'todo', file TEXT,
        duration DOUBLE PRECISION, error TEXT, updated DOUBLE PRECISION,
        PRIMARY KEY(book_id, idx))""",
    "CREATE INDEX IF NOT EXISTS idx_jobs_created ON jobs(created DESC)",
    "CREATE INDEX IF NOT EXISTS idx_jobs_project_created ON jobs(project, created DESC)",
    "CREATE INDEX IF NOT EXISTS idx_tts_audio_created ON tts_audio(created DESC)",
    "CREATE INDEX IF NOT EXISTS idx_tts_audio_server_owner ON tts_audio(server_id, owner, created DESC)",
    "CREATE INDEX IF NOT EXISTS idx_asr_results_created ON asr_results(created DESC)",
    "CREATE INDEX IF NOT EXISTS idx_asr_results_owner ON asr_results(owner, created DESC)",
    "CREATE INDEX IF NOT EXISTS idx_asr_results_server_owner ON asr_results(server_id, owner, created DESC)",
]


def ensure_schema():
    global _SCHEMA_READY
    if _SCHEMA_READY:
        return
    with _SCHEMA_LOCK:
        if _SCHEMA_READY:
            return
        schema = _schema()
        raw = psycopg2.connect(dsn())
        raw.autocommit = True
        try:
            with raw.cursor() as c:
                c.execute(f"CREATE SCHEMA IF NOT EXISTS {schema}")
                c.execute(f"SET search_path TO {schema}, public")
                for ddl in _DDL:
                    c.execute(ddl)
                c.execute("UPDATE jobs SET status='interrupted' "
                          "WHERE status IN ('running','queued')")
        finally:
            raw.close()
        _SCHEMA_READY = True

#!/usr/bin/env python3
"""把本地 SQLite（imagehub.db）全量迁移到 openGauss。

用法（需已配置 IMAGEHUB_PG_DSN 或 IMAGEHUB_PG_HOST/PORT/USER/PASSWORD/DB）：
  /opt/conda3/envs/imagegen/bin/python tools/migrate_sqlite_pg.py \
      --sqlite /opt/vLLM/imagehub/imagehub.db

可重复执行：按主键/唯一键 upsert，不重复插入。
"""
import argparse
import json
import os
import sqlite3
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pgdb  # noqa: E402

# 表 -> (主键/唯一键列, 需要更新的列)
TABLES = [
    # 安全列（is_admin/source/role/enabled/key_hash/key_plain）不在重跑时覆盖，
    # 避免旧快照把权限或凭据回滚；仅同步展示类字段。
    ("users", ["id"], ["display_name", "synced_at"]),
    ("api_keys", ["id"], ["name"]),
    ("audit", ["id"], ["actor", "action", "detail", "created"]),
    ("presets", ["id"], ["created"]),
    ("projects", ["id"], ["name", "owner", "created"]),
    ("assets", ["id"], ["project_id", "kind", "path", "meta", "created"]),
    ("jobs", ["id"], ["prompt", "models", "created", "results", "status",
                     "project", "owner"]),
    ("tts_audio", ["id"], ["created", "variant", "text", "language", "speaker",
                           "instruct", "file", "duration", "elapsed", "size",
                           "status", "error", "model", "grp", "voice",
                           "owner", "server_id"]),
    ("asr_results", ["id"], ["created", "model", "language", "text", "chars",
                             "duration", "elapsed", "rtf", "owner",
                             "server_id"]),
    ("tts_books", ["id"], ["name", "source_path", "encoding", "chapters",
                           "chars", "created"]),
    ("tts_book_chapters", ["book_id", "idx"],
     ["title", "chars", "status", "file", "duration", "error", "updated"]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sqlite", default="/opt/vLLM/imagehub/imagehub.db")
    args = ap.parse_args()
    if not pgdb.enabled():
        print("错误：未配置 IMAGEHUB_PG_DSN / IMAGEHUB_PG_HOST")
        return 1
    if not os.path.exists(args.sqlite):
        print("错误：SQLite 文件不存在", args.sqlite)
        return 1

    pgdb.ensure_schema()
    conn = pgdb.connect()
    src = sqlite3.connect(args.sqlite, timeout=10)
    try:
        for table, keys, update_cols in TABLES:
            try:
                cur = src.execute(f"SELECT * FROM {table}")
            except sqlite3.OperationalError:
                print(f"{table}: SQLite 中不存在，跳过")
                continue
            cols = [d[0] for d in cur.description]
            rows = cur.fetchall()
            if not rows:
                print(f"{table}: 0 行")
                continue
            upd = [c for c in update_cols if c in cols and c not in keys]
            insert = (f"INSERT INTO {table}({','.join(cols)}) "
                      f"VALUES({','.join(['%s'] * len(cols))})")
            if upd:
                insert += " ON DUPLICATE KEY UPDATE " + ",".join(
                    f"{c}=VALUES({c})" for c in upd)
            n = 0
            for row in rows:
                vals = list(row)
                for i, v in enumerate(vals):
                    if isinstance(v, (bytes, bytearray)):
                        vals[i] = v.decode("utf-8", "ignore")
                try:
                    conn.execute(insert, vals)
                    n += 1
                except Exception as e:
                    print(f"{table}: 跳过一行（{str(e).strip().splitlines()[0][:120]}）")
                    conn.rollback()
            conn.commit()
            print(f"{table}: {n}/{len(rows)} 行")
        # 自增序列对齐
        for table, col in (("api_keys", "id"), ("audit", "id"), ("presets", "id")):
            try:
                conn.execute(
                    f"SELECT setval(pg_get_serial_sequence('{pgdb.SCHEMA}.{table}','{col}'), "
                    f"coalesce((SELECT max({col}) FROM {table}), 1))")
                conn.commit()
            except Exception as e:
                print(f"{table} 序列对齐失败：{e}")
        print("迁移完成")
        return 0
    finally:
        src.close()
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())

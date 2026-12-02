"""每日清理：删除 tts_out 中超过 24 小时的文件，以及无 meta.json 的孤儿音色目录。"""
import os
import shutil
import time

CUTOFF = time.time() - 24 * 3600
TTS_OUT = os.environ.get("TTS_OUT_DIR", "/opt/vLLM/tts_out")
VOICES = os.environ.get("TTS_VOICES_DIR", "/opt/vLLM/imagehub/tts_voices")


def clean_dir(path, recursive=False):
    removed = 0
    if not os.path.isdir(path):
        return removed
    for name in os.listdir(path):
        p = os.path.join(path, name)
        try:
            if os.path.getmtime(p) >= CUTOFF:
                continue
            if os.path.isfile(p) or os.path.islink(p):
                os.unlink(p)
                removed += 1
            elif recursive and os.path.isdir(p):
                shutil.rmtree(p)
                removed += 1
        except OSError:
            pass
    return removed


def clean_orphan_voices():
    removed = 0
    if not os.path.isdir(VOICES):
        return removed
    for name in os.listdir(VOICES):
        p = os.path.join(VOICES, name)
        if not os.path.isdir(p):
            continue
        if os.path.exists(os.path.join(p, "meta.json")):
            continue
        try:
            if os.path.getmtime(p) < CUTOFF:
                shutil.rmtree(p)
                removed += 1
        except OSError:
            pass
    return removed


def main():
    n1 = clean_dir(TTS_OUT)
    n2 = clean_orphan_voices()
    print(f"cleanup done: tts_out={n1} orphan_voices={n2}")


if __name__ == "__main__":
    main()

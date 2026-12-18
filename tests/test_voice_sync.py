import asyncio
import base64
import json
import os
import pytest

import app as imagehub


def _voice_bytes(vid="v_1234567890abcdef", text="hi"):
    meta = json.dumps({"id": vid, "name": "n", "ref_text": "r"},
                      ensure_ascii=False).encode()
    ref = b"RIFF" + text.encode()
    return meta, ref, imagehub._voice_bytes_hash(meta, ref)


def test_voice_read_asset_supports_dir_and_flat(tmp_path, monkeypatch):
    monkeypatch.setattr(imagehub, "TTS_VOICES_DIR", str(tmp_path))
    meta, ref, digest = _voice_bytes("v_aaaaaaaaaaaaaaaa")
    d = tmp_path / "v_aaaaaaaaaaaaaaaa"
    d.mkdir()
    (d / "meta.json").write_bytes(meta)
    (d / "ref.wav").write_bytes(ref)
    assert imagehub._voice_content_hash("v_aaaaaaaaaaaaaaaa") == digest
    assert imagehub._voice_read_asset("v_aaaaaaaaaaaaaaaa")["layout"] == "dir"

    meta2, ref2, digest2 = _voice_bytes("v_bbbbbbbbbbbbbbbb")
    (tmp_path / "v_bbbbbbbbbbbbbbbb.json").write_bytes(meta2)
    (tmp_path / "v_bbbbbbbbbbbbbbbb.wav").write_bytes(ref2)
    assert imagehub._voice_content_hash("v_bbbbbbbbbbbbbbbb") == digest2
    assert imagehub._voice_read_asset("v_bbbbbbbbbbbbbbbb")["layout"] == "flat"
    assert imagehub._voice_read_asset("../bad") is None


def test_forward_voice_consistency_requires_both_same_hash(monkeypatch):
    def fake_live(domain, require_capability=False):
        return [("srv-70", {}), ("srv-71", {})]

    infos = {
        "srv-70": {"exists": True, "usable": True, "owner": "",
                   "public": True, "known": True, "hash_supported": True,
                   "content_hash": "H1"},
        "srv-71": {"exists": True, "usable": True, "owner": "",
                   "public": True, "known": True, "hash_supported": True,
                   "content_hash": "H1"},
    }

    async def fake_probe(*a, **k):
        return {k2: dict(v) for k2, v in infos.items()}

    monkeypatch.setattr(imagehub, "_forward_live_domain_servers", fake_live)
    monkeypatch.setattr(imagehub, "_forward_probe_nodes_voice_info", fake_probe)
    res = asyncio.run(imagehub._forward_voice_consistent_servers(
        None, "v_1234567890abcdef", "u", False))
    assert res == {"srv-70", "srv-71"}
    # 哈希不一致 -> fail-closed 503
    infos["srv-71"]["content_hash"] = "H2"
    with pytest.raises(imagehub._ForwardRouteError) as ei:
        asyncio.run(imagehub._forward_voice_consistent_servers(
            None, "v_1234567890abcdef", "u", False))
    assert ei.value.status_code == 503
    assert ei.value.reason == "voice_sync_mismatch"
    # 一台缺失 -> fail-closed 503
    infos["srv-71"]["exists"] = False
    with pytest.raises(imagehub._ForwardRouteError) as ei2:
        asyncio.run(imagehub._forward_voice_consistent_servers(
            None, "v_1234567890abcdef", "u", False))
    assert ei2.value.status_code == 503
    assert ei2.value.reason == "voice_sync_missing"


def test_center_voice_sync_authority_70_wins_and_71_new_syncs(monkeypatch):
    meta70, ref70, h70 = _voice_bytes("v_1234567890abcdef", "70")
    meta71, ref71, h71 = _voice_bytes("v_1234567890abcdef", "71")
    calls = []
    store = {"srv-70": {"meta": meta70, "ref": ref70, "sha": h70},
             "srv-71": {"meta": meta71, "ref": ref71, "sha": h71}}

    def fake_http(sid, method, path, payload=None, timeout=120):
        calls.append((sid, method, path, payload))
        if path.endswith("/export"):
            cur = store.get(sid)
            if not cur:
                return 404, {}
            return 200, {
                "ok": True, "voice_id": "v_1234567890abcdef",
                "layout": "dir",
                "meta_b64": base64.b64encode(cur["meta"]).decode(),
                "ref_b64": base64.b64encode(cur["ref"]).decode(),
                "sha256": cur["sha"]}
        if path.endswith("/import"):
            assert payload["voice_id"] == "v_1234567890abcdef"
            meta = base64.b64decode(payload["meta_b64"])
            ref = base64.b64decode(payload["ref_b64"])
            sha = imagehub._voice_bytes_hash(meta, ref)
            assert sha == payload["sha256"]
            store[sid] = {"meta": meta, "ref": ref, "sha": sha}
            return 200, {"ok": True, "voice_id": payload["voice_id"],
                         "sha256": sha}
        if path.endswith("/delete"):
            store.pop(sid, None)
            return 200, {"ok": True, "deleted": True}
        return 404, {}

    monkeypatch.setattr(imagehub, "_voice_sync_server_ids",
                        lambda: ["srv-70", "srv-71"])
    monkeypatch.setattr(imagehub, "_voice_authority_server_id",
                        lambda sids: "srv-70")
    monkeypatch.setattr(imagehub, "_voice_agent_http", fake_http)
    # 71 新建：70 不存在 -> 以 71 为源同步到 70
    store.pop("srv-70")
    res = imagehub._cluster_tts_voice_sync(
        "srv-71", {"voice_id": "v_1234567890abcdef", "op": "upsert"})
    assert res["ok"] is True and res["canonical"] == "srv-71"
    assert store["srv-70"]["sha"] == store["srv-71"]["sha"] == h71
    # 内容冲突：70 与 71 不同 -> 以 70 为准覆盖 71
    store["srv-70"] = {"meta": meta70, "ref": ref70, "sha": h70}
    store["srv-71"] = {"meta": meta71, "ref": ref71, "sha": h71}
    res = imagehub._cluster_tts_voice_sync(
        "srv-71", {"voice_id": "v_1234567890abcdef", "op": "upsert"})
    assert res["canonical"] == "srv-70"
    assert store["srv-71"]["sha"] == h70
    # 删除同步两台
    res = imagehub._cluster_tts_voice_sync(
        "srv-70", {"voice_id": "v_1234567890abcdef", "op": "delete"})
    # 源节点本地删除由源处理器完成后执行；中心只负责对端删除
    assert res["ok"] is True and set(store) == {"srv-70"}
    assert "srv-71" not in store

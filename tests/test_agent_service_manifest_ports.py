"""0.40.24：官方 Agent 服务清单必须包含 PA 5562 与 OCR 5555 代理端口。"""
import app as imagehub


def test_agent_service_manifest_includes_ocr_paddle_proxy_ports():
    man = imagehub._agent_service_manifest()
    ports = set(man.get("proxy_ports") or [])
    assert 5555 in ports                  # OCR/MinerU gateway
    assert 5562 in ports                  # PaddleOCR/PA ingress
    assert 5568 in ports and 5569 in ports
    assert man.get("version") == imagehub.APP_VERSION
    # PA/OCR 服务条目仍存在（容器白名单不能被清单误删）
    svcs = man.get("services") or {}
    assert "paddleocr-vl" in svcs and "paddleocr-vlm" in svcs
    assert "ppocrv6" in svcs and "ocr" in svcs

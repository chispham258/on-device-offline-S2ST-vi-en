"""Unit tests for the FastAPI MT Web Demo backend."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from scripts.mt_web_app import create_app


def test_health_and_models(tmp_path: Path) -> None:
    (tmp_path / "envit5-ct2-int8").mkdir()
    app = create_app(models_dir=tmp_path)
    client = TestClient(app)

    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}

    models_res = client.get("/api/models")
    assert models_res.status_code == 200
    backends = {b["id"]: b for b in models_res.json()["backends"]}
    assert backends["ct2_int8"]["available"] is True
    assert backends["ct2_float32"]["available"] is False
    assert backends["identity"]["available"] is True


def test_translate_identity_with_metrics(tmp_path: Path) -> None:
    app = create_app(models_dir=tmp_path)
    client = TestClient(app)

    res = client.post(
        "/api/translate",
        json={
            "text": "this is a simple test sentence",
            "src_lang": "en",
            "tgt_lang": "vi",
            "backend": "identity",
            "reference": "this is a simple test sentence",
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["translation"] == "this is a simple test sentence"
    assert body["word_count"] == 6
    assert body["bleu"] == 100.0
    assert body["chrf"] == 100.0
    assert body["latency_ms"] >= 0.0


def test_serves_built_frontend(tmp_path: Path) -> None:
    app = create_app(models_dir=tmp_path)
    client = TestClient(app)

    res = client.get("/")
    assert res.status_code == 200
    assert "OneVoice" in res.text


def test_ws_s2st_dummy_flow(tmp_path: Path) -> None:
    import numpy as np

    app = create_app(models_dir=tmp_path)
    client = TestClient(app)

    with client.websocket_connect("/ws/s2st?mode=dummy&direction=auto") as ws:
        msg1 = ws.receive_json()
        assert msg1["type"] == "status"
        msg2 = ws.receive_json()
        assert msg2["type"] == "ready"

        # Send loud chunk -> speech_start, then flush -> lid/asr/mt/tts/metrics
        loud = np.full(512, 0.25, dtype=np.float32)
        ws.send_bytes(loud.tobytes())
        ev_start = ws.receive_json()
        assert ev_start == {"type": "vad", "state": "speech_start"}

        ws.send_text('{"type": "flush"}')
        seen_types = []
        while True:
            ev = ws.receive_json()
            assert ev["type"] != "error", ev
            seen_types.append(ev["type"])
            if ev["type"] == "metrics":
                assert "e2s_ms" in ev
                assert "rtf" in ev
                break
        assert "lid" in seen_types
        assert "asr_final" in seen_types
        assert "mt_final" in seen_types
        assert "tts_audio" in seen_types


def test_register_components_populates_registry() -> None:
    from onevoice.registry import registered_names
    from onevoice.web_s2st import _register_components

    _register_components()
    assert "silero" in registered_names("vad")
    assert "gipformer" in registered_names("asr")
    assert "faster_whisper" in registered_names("asr")
    assert "envit5" in registered_names("mt")
    assert "language_router" in registered_names("tts")


def test_translate_rejects_same_language(tmp_path: Path) -> None:
    app = create_app(models_dir=tmp_path)
    client = TestClient(app)

    res = client.post(
        "/api/translate",
        json={
            "text": "xin chao",
            "src_lang": "vi",
            "tgt_lang": "vi",
            "backend": "identity",
        },
    )
    assert res.status_code == 400


def test_samples_endpoint(tmp_path: Path) -> None:
    app = create_app(models_dir=tmp_path)
    client = TestClient(app)

    res = client.get("/api/samples?direction=vi-en&limit=3")
    assert res.status_code == 200
    data = res.json()
    assert data["direction"] == "vi-en"
    assert len(data["samples"]) == 3
    assert "src_text" in data["samples"][0]
    assert "ref_text" in data["samples"][0]

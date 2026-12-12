"""FastAPI Web Demo backend for OneVoice MT (EnViT5 vi <-> en).

Serves both the JSON API (/api/*) and the built Vite React frontend (web/dist).

Usage:
    .venv/bin/python scripts/mt_web_app.py --host 0.0.0.0 --port 7860 --offline
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from onevoice.components.dummy.identity_mt import IdentityMT  # noqa: E402
from onevoice.components.t5_mt import EnViT5MT  # noqa: E402
from onevoice.eval.manifest import read_refs  # noqa: E402
from onevoice.eval.metrics.text import bleu, chrf  # noqa: E402
from onevoice.web_s2st import S2STPool, S2STSession  # noqa: E402

VALID_LANGS = ("vi", "en")
VALID_BACKENDS = ("ct2_int8", "ct2_float32", "hf", "identity")


class TranslateRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=4000)
    src_lang: str = Field("vi", pattern="^(vi|en)$")
    tgt_lang: str = Field("en", pattern="^(vi|en)$")
    backend: str = Field("ct2_int8")
    reference: str | None = Field(None, max_length=4000)


class TranslateResponse(BaseModel):
    translation: str
    latency_ms: float
    backend: str
    src_lang: str
    tgt_lang: str
    prefix: str
    word_count: int
    bleu: float | None = None
    chrf: float | None = None


def resolve_models_dir(explicit: str | Path | None = None) -> Path:
    """Find models directory (explicit > env > ./models > ../OneVoiceDemo/models)."""
    if explicit is not None:
        return Path(explicit)
    env_dir = os.environ.get("ONEVOICE_MODELS_DIR")
    if env_dir:
        return Path(env_dir)
    local = ROOT / "models"
    if local.exists():
        return local
    sibling = ROOT.parent / "OneVoiceDemo" / "models"
    if sibling.exists():
        return sibling
    return local


class MTService:
    """Thread-safe lazy loader and cache for MT backends."""

    def __init__(self, models_dir: Path) -> None:
        self.models_dir = models_dir
        self._lock = threading.Lock()
        self._cache: dict[tuple[str, str, str], Any] = {}

    def available_backends(self) -> list[dict[str, Any]]:
        ct2_int8_dir = self.models_dir / "envit5-ct2-int8"
        ct2_fp32_dir = self.models_dir / "envit5-ct2-float32"
        return [
            {
                "id": "ct2_int8",
                "label": "EnViT5 CT2 int8 (Default)",
                "available": ct2_int8_dir.is_dir(),
                "detail": str(ct2_int8_dir),
            },
            {
                "id": "ct2_float32",
                "label": "EnViT5 CT2 float32",
                "available": ct2_fp32_dir.is_dir(),
                "detail": str(ct2_fp32_dir),
            },
            {
                "id": "hf",
                "label": "EnViT5 PyTorch (HF)",
                "available": True,
                "detail": "VietAI/envit5-translation",
            },
            {
                "id": "identity",
                "label": "Identity (Dummy)",
                "available": True,
                "detail": "Echo input for smoke tests",
            },
        ]

    def get_model(self, backend: str, src_lang: str, tgt_lang: str) -> Any:
        if backend not in VALID_BACKENDS:
            raise ValueError(f"Unsupported backend: {backend!r}")
        if src_lang == tgt_lang:
            raise ValueError("Source and target languages must differ")

        key = (backend, src_lang, tgt_lang)
        with self._lock:
            if key in self._cache:
                return self._cache[key]

            if backend == "identity":
                model = IdentityMT()
            elif backend == "ct2_int8":
                ct2_dir = self.models_dir / "envit5-ct2-int8"
                if not ct2_dir.is_dir():
                    raise FileNotFoundError(
                        f"CT2 int8 model directory not found: {ct2_dir}"
                    )
                model = EnViT5MT(
                    src_lang=src_lang,
                    tgt_lang=tgt_lang,
                    ct2_model_dir=str(ct2_dir),
                    compute_type="int8",
                    intra_threads=2,
                    max_length_ratio=3.0,
                )
            elif backend == "ct2_float32":
                ct2_dir = self.models_dir / "envit5-ct2-float32"
                if not ct2_dir.is_dir():
                    raise FileNotFoundError(
                        f"CT2 float32 model directory not found: {ct2_dir}"
                    )
                model = EnViT5MT(
                    src_lang=src_lang,
                    tgt_lang=tgt_lang,
                    ct2_model_dir=str(ct2_dir),
                    compute_type="float32",
                    intra_threads=2,
                    max_length_ratio=3.0,
                )
            else:
                model = EnViT5MT(
                    src_lang=src_lang,
                    tgt_lang=tgt_lang,
                    max_length_ratio=3.0,
                )

            self._cache[key] = model
            return model

    def translate(self, req: TranslateRequest) -> TranslateResponse:
        model = self.get_model(req.backend, req.src_lang, req.tgt_lang)
        with self._lock:
            model.reset()
            t0 = time.perf_counter()
            hyp = ""
            for event in model.push(req.text, is_final=True):
                hyp = event.text
            for event in model.flush():
                hyp = event.text
            latency_ms = (time.perf_counter() - t0) * 1000.0

        bleu_score: float | None = None
        chrf_score: float | None = None
        ref = (req.reference or "").strip()
        if ref:
            bleu_score = round(bleu([hyp], [ref], tgt_lang=req.tgt_lang).value, 2)
            chrf_score = round(chrf([hyp], [ref]).value, 2)

        prefix = getattr(model, "_prefix", f"{req.src_lang}: ")
        return TranslateResponse(
            translation=hyp,
            latency_ms=round(latency_ms, 2),
            backend=req.backend,
            src_lang=req.src_lang,
            tgt_lang=req.tgt_lang,
            prefix=prefix,
            word_count=len(hyp.split()),
            bleu=bleu_score,
            chrf=chrf_score,
        )


def create_app(
    models_dir: Path | None = None,
    web_dist: Path | None = None,
) -> FastAPI:
    app = FastAPI(title="OneVoice MT & S2ST Web Demo", version="0.2.0")
    resolved_models = models_dir or resolve_models_dir()
    service = MTService(resolved_models)
    s2st_pool = S2STPool(root=ROOT, models_dir=resolved_models)
    dist_dir = web_dist or (ROOT / "web" / "dist")

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/models")
    def list_models() -> dict[str, Any]:
        return {
            "models_dir": str(service.models_dir),
            "backends": service.available_backends(),
        }

    @app.get("/api/samples")
    def list_samples(direction: str = "vi-en", limit: int = 8) -> dict[str, Any]:
        corpus_name = (
            "fleurs_vi_en_200" if direction == "vi-en" else "fleurs_en_vi_200"
        )
        refs_path = ROOT / "corpora" / corpus_name / "refs.jsonl"
        if not refs_path.exists():
            return {"direction": direction, "samples": []}
        refs = read_refs(refs_path)[: max(1, min(limit, 50))]
        return {
            "direction": direction,
            "samples": [
                {
                    "utt_id": r.utt_id,
                    "src_lang": r.src_lang,
                    "tgt_lang": r.tgt_lang,
                    "src_text": r.src_text,
                    "ref_text": r.ref_text,
                }
                for r in refs
            ],
        }

    @app.post("/api/translate", response_model=TranslateResponse)
    def translate(req: TranslateRequest) -> TranslateResponse:
        try:
            return service.translate(req)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.websocket("/ws/s2st")
    async def ws_s2st(
        websocket: WebSocket,
        mode: str = "offline",
        direction: str = "auto",
    ) -> None:
        await websocket.accept()
        try:
            await websocket.send_json(
                {
                    "type": "status",
                    "state": "loading",
                    "mode": mode,
                    "direction": direction,
                }
            )
            await asyncio.to_thread(s2st_pool.warm, mode, direction)
            session = S2STSession(s2st_pool, mode=mode, direction_mode=direction)
            await websocket.send_json(
                {
                    "type": "ready",
                    "mode": mode,
                    "direction": direction,
                }
            )

            while True:
                msg = await websocket.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if msg.get("bytes") is not None:
                    pcm = np.frombuffer(msg["bytes"], dtype=np.float32)
                    events = await asyncio.to_thread(session.process_pcm, pcm)
                    for ev in events:
                        await websocket.send_json(ev)
                elif msg.get("text") is not None:
                    cmd = json.loads(msg["text"])
                    if cmd.get("type") == "flush":
                        events = await asyncio.to_thread(session.finish_utterance)
                        for ev in events:
                            await websocket.send_json(ev)
                    elif cmd.get("type") == "reset":
                        await asyncio.to_thread(session.reset_all)
                        await websocket.send_json({"type": "status", "state": "idle"})
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            try:
                await websocket.send_json({"type": "error", "detail": str(exc)})
            except Exception:
                pass

    assets_dir = dist_dir / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    index_html = dist_dir / "index.html"
    if index_html.is_file():

        @app.get("/")
        def serve_index() -> FileResponse:
            return FileResponse(index_html)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="OneVoice MT Web Demo")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--models-dir", default=None)
    args = parser.parse_args()

    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    import uvicorn

    app = create_app(models_dir=resolve_models_dir(args.models_dir))
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()

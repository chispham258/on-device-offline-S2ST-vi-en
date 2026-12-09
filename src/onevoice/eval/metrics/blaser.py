"""BLASER 2.0 (Meta SONAR) multimodal speech-translation metric (lazy import per D7)."""

from __future__ import annotations

from pathlib import Path

from onevoice.eval.metrics.base import MetricResult


def blaser_available() -> bool:
    """True when `sonar` (sonar-space) and `fairseq2` are installed."""
    try:
        import fairseq2  # noqa: F401
        import sonar  # noqa: F401
    except Exception:
        return False
    return True


def blaser2(
    src_audio_paths: list[str | Path],
    hyp_audio_paths: list[str | Path],
    ref_audio_paths: list[str | Path] | None = None,
    src_lang: str = "vie",
    tgt_lang: str = "eng",
    mode: str = "qe",
) -> MetricResult:
    """Compute BLASER 2.0 QE or Ref score directly from source/target speech."""
    if len(src_audio_paths) != len(hyp_audio_paths):
        raise ValueError(
            f"length mismatch: src={len(src_audio_paths)} hyp={len(hyp_audio_paths)}"
        )
    if mode == "ref" and (
        ref_audio_paths is None or len(ref_audio_paths) != len(hyp_audio_paths)
    ):
        raise ValueError("mode='ref' requires ref_audio_paths matching hyp_audio_paths")
    if not blaser_available():
        raise RuntimeError(
            "BLASER 2.0 requires `sonar-space` and `fairseq2` (~2-4 GB SONAR); "
            "run on Kaggle GPU via kaggle_eval_heavy_metrics.py."
        )
    import torch
    from sonar.inference_pipelines.speech import SpeechToEmbeddingModelPipeline
    from sonar.models.blaser.loader import load_blaser_model

    s2e_src = SpeechToEmbeddingModelPipeline(encoder=f"sonar_speech_encoder_{src_lang}")
    s2e_tgt = SpeechToEmbeddingModelPipeline(encoder=f"sonar_speech_encoder_{tgt_lang}")
    src_emb = s2e_src.predict([str(p) for p in src_audio_paths])
    hyp_emb = s2e_tgt.predict([str(p) for p in hyp_audio_paths])

    model_name = "blaser_2_0_ref" if mode == "ref" else "blaser_2_0_qe"
    model = load_blaser_model(model_name).eval()
    with torch.no_grad():
        if mode == "ref":
            assert ref_audio_paths is not None
            ref_emb = s2e_tgt.predict([str(p) for p in ref_audio_paths])
            scores = model(src=src_emb, ref=ref_emb, mt=hyp_emb).squeeze(-1)
        else:
            scores = model(src=src_emb, mt=hyp_emb).squeeze(-1)
    mean_score = float(scores.mean().item())
    return MetricResult(
        name=f"blaser2_{mode}",
        value=mean_score,
        detail={
            "model": model_name,
            "src_lang": src_lang,
            "tgt_lang": tgt_lang,
            "n": len(src_audio_paths),
        },
    )

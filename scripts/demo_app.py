"""Minimalist Gradio Web Demo for OneVoice offline S2ST with audible noise mixer.

Allows users to record or upload speech (or pick a sample), mix audible
background noise (fan, mic static/hum, white noise, car horn, factory) at a
chosen SNR (including 0 dB / -5 dB / -10 dB stress levels), preview the noisy
source audio immediately, run Version A (Offline Gipformer) or Version B
(Streaming Zipformer), and inspect recognized source text (ASR) and translated
target text (MT) directly below each audio player.

Usage:
    .venv/bin/python scripts/demo_app.py --host 0.0.0.0 --port 7860 --offline
    .venv/bin/python scripts/demo_app.py --share --offline
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

TARGET_SR = 16000

MODES: dict[str, str] = {
    "Offline — Gipformer 1.5 (Default)": "configs/full_vi_en_gipformer.yaml",
    "Streaming — Zipformer 30M + LA-2": "configs/full_vi_en_zipformer_streaming.yaml",
}

DIRECTIONS: tuple[str, ...] = (
    "Auto (LID vi ↔ en)",
    "Vietnamese → English (vi → en)",
    "English → Vietnamese (en → vi)",
)

EN_VI_CONFIG = "configs/full_en_vi_faster_whisper.yaml"

NOISE_PRESETS: tuple[str, ...] = (
    "Clean (No Noise)",
    "Fan Noise (Tiếng quạt)",
    "Mic Static & Hum (Tiếng rè mic)",
    "White Noise",
    "Car Horn & Traffic (Tiếng còi xe)",
    "Factory Noise (Tiếng ồn nhà xưởng)",
)

SNR_OPTIONS: dict[str, float | None] = {
    "Clean": None,
    "10 dB (Light)": 10.0,
    "5 dB (Moderate)": 5.0,
    "0 dB (Loud)": 0.0,
    "-5 dB (Very Loud)": -5.0,
    "-10 dB (Extreme)": -10.0,
}

MINIMAL_CSS = """
.gradio-container {
    max-width: 960px !important;
    margin: 0 auto !important;
    padding: 28px 18px !important;
    background: #FAF9F7 !important;
    font-family: -apple-system, BlinkMacSystemFont, "Inter", sans-serif !important;
    color: #18181B !important;
}
.ov-header {
    margin-bottom: 18px;
}
.ov-header h1 {
    font-size: 1.55rem !important;
    font-weight: 600 !important;
    letter-spacing: -0.02em;
    margin: 0 0 4px 0 !important;
    color: #18181B !important;
}
.ov-header p {
    font-size: 0.92rem !important;
    color: #71717A !important;
    margin: 0 !important;
}
.ov-card {
    background: #FFFFFF !important;
    border: 1px solid #E4E4E7 !important;
    border-radius: 10px !important;
    padding: 16px !important;
}
.ov-btn-primary button {
    background: #0F766E !important;
    border: none !important;
    color: #FFFFFF !important;
    font-weight: 500 !important;
    border-radius: 8px !important;
    min-height: 42px !important;
}
.ov-btn-primary button:hover {
    background: #115E59 !important;
}
.ov-stats textarea {
    font-size: 0.84rem !important;
    color: #52525B !important;
    background: #F4F4F5 !important;
    border: none !important;
}
"""


def bridge_sherpa(root: Path = ROOT) -> None:
    """Add .venv-sherpa site-packages to sys.path if sherpa_onnx is missing."""
    try:
        import sherpa_onnx  # noqa: F401
        return
    except ImportError:
        pass
    for sp in sorted((root / ".venv-sherpa" / "lib").glob("python*/site-packages")):
        if str(sp) not in sys.path:
            sys.path.append(str(sp))


def to_mono_float32(pcm: np.ndarray) -> np.ndarray:
    """Convert integer or multi-channel audio array to mono float32 in [-1, 1]."""
    arr = np.asarray(pcm)
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    if np.issubdtype(arr.dtype, np.integer):
        max_val = float(np.iinfo(arr.dtype).max)
        arr = arr.astype(np.float32) / max_val
    else:
        arr = arr.astype(np.float32)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak > 1.0:
        arr = arr / peak
    return arr


def resample_linear(
    pcm: np.ndarray, orig_sr: int, target_sr: int = TARGET_SR
) -> np.ndarray:
    """Resample 1D float32 audio to target_sr (polyphase anti-aliasing if available)."""
    if orig_sr == target_sr or pcm.size == 0:
        return pcm.astype(np.float32, copy=False)
    try:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(int(orig_sr), int(target_sr))
        up = int(target_sr) // g
        down = int(orig_sr) // g
        return resample_poly(pcm, up, down).astype(np.float32)
    except ImportError:
        new_len = max(1, int(round(len(pcm) * target_sr / orig_sr)))
        x_old = np.linspace(0.0, 1.0, len(pcm), endpoint=False)
        x_new = np.linspace(0.0, 1.0, new_len, endpoint=False)
        return np.interp(x_new, x_old, pcm).astype(np.float32)


def _colored_noise(rng: np.random.Generator, n: int, alpha: float) -> np.ndarray:
    """First-order IIR noise (lower alpha = brighter mid-band presence)."""
    white = rng.standard_normal(n).astype(np.float32)
    out = np.empty(n, dtype=np.float32)
    acc = 0.0
    for i in range(n):
        acc = alpha * acc + (1.0 - alpha) * float(white[i])
        out[i] = acc
    return out


def generate_noise(
    preset: str,
    num_samples: int,
    sample_rate: int = TARGET_SR,
    seed: int = 42,
) -> np.ndarray:
    """Synthesize deterministic, clearly audible noise for common environments."""
    if num_samples <= 0 or preset == "Clean (No Noise)":
        return np.zeros(max(0, num_samples), dtype=np.float32)

    rng = np.random.default_rng(seed)
    t = np.arange(num_samples, dtype=np.float32) / float(sample_rate)

    if preset == "White Noise":
        noise = rng.standard_normal(num_samples).astype(np.float32)
    elif preset == "Fan Noise (Tiếng quạt)":
        # Brighter airflow (alpha=0.78) so blade whoosh is audible on small speakers
        airflow = _colored_noise(rng, num_samples, alpha=0.78)
        blade_mod = 1.0 + 0.35 * np.sin(2.0 * np.pi * 18.0 * t)
        motor = (
            0.22 * np.sin(2.0 * np.pi * 120.0 * t)
            + 0.16 * np.sin(2.0 * np.pi * 240.0 * t)
            + 0.10 * np.sin(2.0 * np.pi * 360.0 * t)
        )
        noise = airflow * blade_mod + motor
    elif preset == "Mic Static & Hum (Tiếng rè mic)":
        hum = (
            0.40 * np.sin(2.0 * np.pi * 60.0 * t)
            + 0.35 * np.sin(2.0 * np.pi * 180.0 * t)
            + 0.25 * np.sin(2.0 * np.pi * 300.0 * t)
        )
        hiss = 0.45 * rng.standard_normal(num_samples).astype(np.float32)
        crackle_mask = rng.random(num_samples) < 0.008
        crackle = (
            crackle_mask.astype(np.float32)
            * rng.uniform(-1.0, 1.0, num_samples).astype(np.float32)
            * 1.4
        )
        noise = hum + hiss + crackle
    elif preset == "Car Horn & Traffic (Tiếng còi xe)":
        road = _colored_noise(rng, num_samples, alpha=0.84)
        horn_env = ((t % 1.8) < 0.7).astype(np.float32)
        horn = horn_env * (
            0.55 * np.sin(2.0 * np.pi * 440.0 * t)
            + 0.45 * np.sin(2.0 * np.pi * 554.0 * t)
            + 0.20 * np.sin(2.0 * np.pi * 880.0 * t)
        )
        noise = road + horn
    elif preset == "Factory Noise (Tiếng ồn nhà xưởng)":
        machinery = _colored_noise(rng, num_samples, alpha=0.80)
        drone = (
            0.30 * np.sin(2.0 * np.pi * 120.0 * t)
            + 0.20 * np.sin(2.0 * np.pi * 240.0 * t)
        )
        phase = t % 0.6
        clank = (
            np.exp(-phase * 28.0)
            * rng.standard_normal(num_samples).astype(np.float32)
            * 0.9
        )
        noise = machinery + drone + clank
    else:
        raise ValueError(f"Unknown noise preset: {preset!r}")

    rms = float(np.sqrt(np.mean(noise**2))) if noise.size else 0.0
    if rms > 1e-8:
        noise = noise / rms
    return noise.astype(np.float32)


def _active_speech_rms(clean: np.ndarray) -> float:
    """Compute RMS over active speech samples so pauses don't dilute noise."""
    if clean.size == 0:
        return 0.0
    peak = float(np.max(np.abs(clean)))
    if peak < 1e-8:
        return 0.0
    active = clean[np.abs(clean) > 0.05 * peak]
    target = active if active.size >= 160 else clean
    return float(np.sqrt(np.mean(target**2)))


def mix_audio_with_noise(
    pcm: np.ndarray,
    sample_rate: int,
    noise_preset: str,
    snr_db: float | None,
    seed: int = 42,
) -> np.ndarray:
    """Mix mono float32 audio with a noise preset at the requested active SNR."""
    clean = to_mono_float32(pcm)
    if clean.size == 0 or noise_preset == "Clean (No Noise)" or snr_db is None:
        return clean

    sig_rms = _active_speech_rms(clean)
    if sig_rms < 1e-8:
        return clean

    noise = generate_noise(
        noise_preset, len(clean), sample_rate=sample_rate, seed=seed
    )
    target_noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    mixed = clean + noise * target_noise_rms
    peak = float(np.max(np.abs(mixed)))
    if peak > 0.98:
        mixed = mixed * (0.98 / peak)
    return mixed.astype(np.float32)


def _load_audio_16k(audio_input: tuple[int, np.ndarray] | str | Path) -> np.ndarray:
    """Read Gradio audio tuple or WAV path and resample to 16 kHz mono float32."""
    from onevoice.audio import read_wav

    if isinstance(audio_input, (str, Path)):
        pcm, sr = read_wav(Path(audio_input))
    else:
        sr, pcm = audio_input
    return resample_linear(to_mono_float32(pcm), int(sr), TARGET_SR)


def preview_mixed_audio(
    audio_input: tuple[int, np.ndarray] | str | None,
    noise_preset: str,
    snr_label: str,
) -> tuple[int, np.ndarray] | None:
    """Instant preview of src + noise without running the translation pipeline."""
    if audio_input is None:
        return None
    pcm_16k = _load_audio_16k(audio_input)
    snr_db = SNR_OPTIONS.get(snr_label)
    if noise_preset != "Clean (No Noise)" and snr_db is None:
        snr_db = 0.0
    mixed = mix_audio_with_noise(pcm_16k, TARGET_SR, noise_preset, snr_db)
    mixed_i16 = np.clip(mixed * 32767.0, -32768, 32767).astype(np.int16)
    return (TARGET_SR, mixed_i16)


def _discover_samples(root: Path = ROOT) -> dict[str, Path]:
    """Find tracked/local sample WAVs for one-click testing."""
    samples: dict[str, Path] = {}
    for corpus_dir in (
        "fleurs_vi_en_200/audio",
        "fleurs_en_vi_200/audio",
        "mini_vi_en/audio",
    ):
        d = root / "corpora" / corpus_dir
        if d.is_dir():
            for wav in sorted(d.glob("*.wav"))[:4]:
                samples[f"{corpus_dir.split('/')[0]} / {wav.name}"] = wav
    return samples


def resolve_direction(
    direction_label: str,
    pcm_16k: np.ndarray,
    lid: Any | None = None,
) -> tuple[str, str, str]:
    """Resolve `(src_lang, tgt_lang, lid_note)` from UI selection or WhisperLID."""
    if direction_label == "Vietnamese → English (vi → en)":
        return "vi", "en", "manual"
    if direction_label == "English → Vietnamese (en → vi)":
        return "en", "vi", "manual"

    if lid is None:
        from onevoice.components.whisper_lid import WhisperLID

        lid = WhisperLID(model_size="tiny", compute_type="int8", cpu_threads=4)
    src_lang, scores = lid.detect(pcm_16k, sample_rate=TARGET_SR)
    tgt_lang = "en" if src_lang == "vi" else "vi"
    prob = scores.get(src_lang, 0.0)
    return src_lang, tgt_lang, f"LID {src_lang} ({prob:.0%})"


class PipelineRunner:
    """Thread-safe lazy wrapper around OneVoice async_pipeline."""

    def __init__(self, root: Path = ROOT) -> None:
        self.root = root
        self._cache: dict[tuple[str, str], tuple[Any, dict[str, Any]]] = {}
        self._lid: Any | None = None
        self._lock = threading.Lock()
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._loop.run_forever, daemon=True, name="onevoice-demo-loop"
        )
        self._thread.start()

    def _get_lid(self) -> Any:
        if self._lid is None:
            from onevoice.components.whisper_lid import WhisperLID

            self._lid = WhisperLID(
                model_size="tiny", compute_type="int8", cpu_threads=4, window_s=2.0
            )
        return self._lid

    def _get_pipeline(
        self, mode_label: str, src_lang: str
    ) -> tuple[Any, dict[str, Any]]:
        key = (mode_label, src_lang)
        if key not in self._cache:
            bridge_sherpa(self.root)
            import onevoice.components.faster_whisper_asr  # noqa: F401
            import onevoice.components.gipformer_asr  # noqa: F401
            import onevoice.components.language_router_tts  # noqa: F401
            import onevoice.components.piper_tts  # noqa: F401
            import onevoice.components.silero_vad  # noqa: F401
            import onevoice.components.t5_mt  # noqa: F401
            from onevoice.async_pipeline import build_async_components
            from onevoice.config import load_config

            cfg_rel = EN_VI_CONFIG if src_lang == "en" else MODES[mode_label]
            cfg = load_config(self.root / cfg_rel)
            vad, components, _ = build_async_components(cfg)
            self._cache[key] = (vad, components)
        return self._cache[key]

    def run(
        self,
        audio_input: tuple[int, np.ndarray] | str | None,
        mode_label: str,
        direction_label: str,
        noise_preset: str,
        snr_label: str,
    ) -> tuple[tuple[int, np.ndarray] | None, str, str | None, str, str]:
        if audio_input is None:
            return (
                None,
                "",
                None,
                "",
                "Record, upload a WAV, or select a sample first.",
            )

        from onevoice.async_pipeline import run_utterance_async
        from onevoice.audio import write_wav
        from onevoice.eval.manifest import RefRecord
        from onevoice.types import SystemClock, TimingTrace

        pcm_16k = _load_audio_16k(audio_input)
        snr_db = SNR_OPTIONS.get(snr_label)
        if noise_preset != "Clean (No Noise)" and snr_db is None:
            snr_db = 0.0
        mixed_16k = mix_audio_with_noise(pcm_16k, TARGET_SR, noise_preset, snr_db)

        work_dir = Path(tempfile.mkdtemp(prefix="onevoice_demo_"))
        (work_dir / "audio").mkdir(parents=True, exist_ok=True)
        src_wav = work_dir / "src_mixed.wav"
        write_wav(src_wav, mixed_16k, TARGET_SR)

        with self._lock:
            lid = (
                self._get_lid()
                if direction_label == DIRECTIONS[0]
                else None
            )
            src_lang, tgt_lang, lid_note = resolve_direction(
                direction_label, mixed_16k, lid=lid
            )
            utt_id = uuid.uuid4().hex[:8]
            ref = RefRecord(
                utt_id=utt_id,
                audio_path="src_mixed.wav",
                src_lang=src_lang,
                tgt_lang=tgt_lang,
                src_text="",
                ref_text="",
                speech_start_s=0.0,
                speech_end_s=len(mixed_16k) / float(TARGET_SR),
            )
            vad, components = self._get_pipeline(mode_label, src_lang)
            trace = TimingTrace(SystemClock())
            trace.stamp("stream_start")
            future = asyncio.run_coroutine_threadsafe(
                run_utterance_async(
                    ref, vad, components, trace, work_dir, work_dir
                ),
                self._loop,
            )
            record = future.result()

        tgt_wav = (
            str(work_dir / record.hyp_audio_path) if record.hyp_audio_path else None
        )
        e2s = record.timing.get("end_to_speech_ms")
        rtf = record.timing.get("pipeline_rtf")
        e2s_str = f"{e2s:.0f} ms" if isinstance(e2s, (int, float)) else "n/a"
        rtf_str = f"{rtf:.3f}" if isinstance(rtf, (int, float)) else "n/a"
        effective_snr = "Clean" if snr_db is None else f"{snr_db:g} dB"
        stats = (
            f"{src_lang}→{tgt_lang} ({lid_note})  |  "
            f"Noise: {noise_preset} ({effective_snr})  |  "
            f"Duration: {record.audio_duration_s:.2f}s  |  "
            f"Latency: {e2s_str}  |  RTF: {rtf_str}"
        )
        mixed_int16 = np.clip(mixed_16k * 32767.0, -32768, 32767).astype(np.int16)
        return (
            (TARGET_SR, mixed_int16),
            record.asr_text,
            tgt_wav,
            record.hyp_text,
            stats,
        )


def build_demo(runner: PipelineRunner | None = None):
    """Construct the minimalist Gradio Blocks web application."""
    import gradio as gr

    runner = runner or PipelineRunner()
    samples = _discover_samples(runner.root)

    with gr.Blocks(title="OneVoice") as demo:
        gr.HTML(
            '<div class="ov-header">'
            "<h1>OneVoice</h1>"
            "<p>Offline bidirectional Vietnamese ↔ English speech translation "
            "with Auto-LID &amp; noise stress-testing</p>"
            "</div>"
        )

        with gr.Row():
            dir_dd = gr.Dropdown(
                choices=list(DIRECTIONS),
                value=DIRECTIONS[0],
                label="Direction",
            )
            mode_dd = gr.Dropdown(
                choices=list(MODES.keys()),
                value=list(MODES.keys())[0],
                label="vi → en Mode",
            )
            noise_dd = gr.Dropdown(
                choices=list(NOISE_PRESETS),
                value=NOISE_PRESETS[0],
                label="Noise",
            )
            snr_dd = gr.Dropdown(
                choices=list(SNR_OPTIONS.keys()),
                value="5 dB (Moderate)",
                label="Noise Level (SNR)",
            )

        with gr.Row(equal_height=True):
            with gr.Column(elem_classes=["ov-card"]):
                gr.Markdown("**Source Speech**")
                src_input = gr.Audio(
                    sources=["microphone", "upload"],
                    type="numpy",
                    label="Input Speech",
                )
                if samples:
                    sample_dd = gr.Dropdown(
                        choices=list(samples.keys()),
                        value=None,
                        label="Sample Audio",
                    )

                    def _load_sample(name: str | None):
                        if not name or name not in samples:
                            return None
                        return str(samples[name])

                    sample_dd.change(
                        _load_sample, inputs=[sample_dd], outputs=[src_input]
                    )

                src_mixed_audio = gr.Audio(
                    label="Noisy Source Preview", interactive=False
                )
                asr_box = gr.Textbox(
                    label="Recognized Text (ASR)", lines=3, interactive=False
                )

            with gr.Column(elem_classes=["ov-card"]):
                gr.Markdown("**Translated Target**")
                tgt_audio = gr.Audio(
                    label="Translated Speech (TTS)", interactive=False
                )
                mt_box = gr.Textbox(
                    label="Translated Text (MT)", lines=3, interactive=False
                )

        run_btn = gr.Button(
            "Translate", variant="primary", elem_classes=["ov-btn-primary"]
        )
        stats_box = gr.Textbox(
            show_label=False,
            lines=1,
            interactive=False,
            elem_classes=["ov-stats"],
        )

        # Auto-preview noisy source whenever audio, noise preset, or SNR changes
        for trigger in (src_input.change, noise_dd.change, snr_dd.change):
            trigger(
                fn=preview_mixed_audio,
                inputs=[src_input, noise_dd, snr_dd],
                outputs=[src_mixed_audio],
            )

        run_btn.click(
            fn=runner.run,
            inputs=[src_input, mode_dd, dir_dd, noise_dd, snr_dd],
            outputs=[src_mixed_audio, asr_box, tgt_audio, mt_box, stats_box],
        )

    return demo


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0", help="Server bind address")
    parser.add_argument("--port", type=int, default=7860, help="Server port")
    parser.add_argument(
        "--share", action="store_true", help="Create public gradio.live link"
    )
    parser.add_argument(
        "--offline", action="store_true", help="Force HF_HUB_OFFLINE=1"
    )
    args = parser.parse_args(argv)

    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"

    demo = build_demo()
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        css=MINIMAL_CSS,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

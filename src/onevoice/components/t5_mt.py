"""T5-family MT wrappers: envit5 and MADLAD (D7 lazy import, D56 Gate D carriers).

Both are `t5` architecture and both need a **prefix on the source text** to
select the translation direction. That prefix is the danger: omit it and the
model still emits fluent text, just not the translation you asked for. The
failure is silent and looks like a bad model rather than a bad harness, which
is why the formats were pre-registered before scoring and why each wrapper
asserts its direction is expressible rather than defaulting.

- **envit5** (`VietAI/envit5-translation`) prefixes `"<src>: "`, e.g. `"vi: "`.
- **MADLAD** (`google/madlad400-*`) prefixes a target token `"<2xx> "`, e.g.
  `"<2en> "`.

Batch-shaped per D6, like every other MT wrapper: push() buffers, flush()
translates once.

Optional CTranslate2 backend (`ct2_model_dir`, made by
`scripts/convert_envit5_to_ct2.py`): same tokenizer and prefix, greedy decode.
float32 is byte-identical to HF on fixed 22 and 1.37x faster on the host;
int8 is 2x faster but moves COMET by -0.010 (pre-deploy plan, 2026-11-22).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

from onevoice.interfaces import BaseMT
from onevoice.provenance import describe_hub_model
from onevoice.registry import register
from onevoice.types import MtEvent

logger = logging.getLogger(__name__)

#: envit5 is trained on exactly this pair; anything else is out of scope.
ENVIT5_LANGS = ("vi", "en")

#: MADLAD target tokens. Raising beats guessing: a wrong or missing token
#: silently produces the wrong direction (same discipline as NLLB's FLORES map).
MADLAD_TARGET = {"en": "<2en>", "vi": "<2vi>", "zh": "<2zh>", "ko": "<2ko>"}


def _safe_partial_prefix(
    agreed: list[str], prev_hyp: Sequence[str], hyp: Sequence[str]
) -> list[str]:
    """Trim agreed tokens back from mid-word subword splits and trailing periods."""
    end = len(agreed)
    while end > 0:
        cut_mid_word = any(
            end < len(seq)
            and seq[end]
            and not seq[end].startswith("▁")
            and seq[end][0].isalnum()
            for seq in (prev_hyp, hyp)
        )
        if not cut_mid_word:
            break
        while end > 0 and not agreed[end - 1].startswith("▁"):
            end -= 1
        if end > 0:
            end -= 1
    while end > 0 and agreed[end - 1].lstrip("▁") in (".", "!", "?"):
        end -= 1
    return agreed[:end]


class _ConfigHolder:
    """Lets `hub_commit()` read the source checkpoint's config on the CT2 path."""

    def __init__(self, config: object) -> None:
        self.config = config


def _longest_common_prefix(a: Sequence[str], b: Sequence[str]) -> list[str]:
    out: list[str] = []
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        out.append(x)
    return out


def _compute_max_length(source: str, max_length_ratio: float | None) -> int:
    if max_length_ratio is None:
        return 512
    words = len(source.split())
    return min(512, max(32, int(round(max_length_ratio * words))))


class _T5MT(BaseMT):
    """Shared buffering and generation; subclasses supply the prefix."""

    def __init__(
        self,
        model_name: str,
        src_lang: str,
        tgt_lang: str,
        ct2_model_dir: str | None = None,
        compute_type: str = "float32",
        intra_threads: int = 0,
        max_length_ratio: float | None = None,
        local_agreement: bool = False,
        min_commit_words: int = 1,
    ) -> None:
        if local_agreement and ct2_model_dir is None:
            raise ValueError("local_agreement requires ct2_model_dir")
        try:
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                f"{type(self).__name__} requires the mt extra, which is not "
                "installed. Install it with: uv sync --extra mt"
            ) from exc

        self._torch = torch
        self._model_name = model_name
        self._src_lang = src_lang
        self._tgt_lang = tgt_lang
        self._prefix = self._build_prefix(src_lang, tgt_lang)
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._ct2_model_dir = ct2_model_dir
        self._compute_type = compute_type if ct2_model_dir else None
        self._intra_threads = intra_threads
        self._max_length_ratio = max_length_ratio
        self._local_agreement = local_agreement
        self._min_commit_words = min_commit_words
        if ct2_model_dir is None:
            self._model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
            self._model.eval()
        else:
            try:
                import ctranslate2
            except ImportError as exc:
                raise RuntimeError(
                    "ct2_model_dir requires ctranslate2, which is not installed. "
                    "Install it with: uv sync --extra asr-faster-whisper"
                ) from exc
            from transformers import AutoConfig

            self._model = None
            self._translator = ctranslate2.Translator(
                ct2_model_dir,
                device="cpu",
                compute_type=compute_type,
                intra_threads=intra_threads,
            )
            # The CT2 directory carries no Hub commit; the source checkpoint's
            # config does, and provenance must anchor on it (D46).
            self._hub_config_holder = _ConfigHolder(
                AutoConfig.from_pretrained(model_name)
            )
        self._segments: list[str] = []
        self._committed_tokens: list[str] = []
        self._prev_hyp_tokens: list[str] | None = None
        self._emitted_text: str = ""

    def _build_prefix(self, src_lang: str, tgt_lang: str) -> str:
        raise NotImplementedError

    def _delta_text(self, full_clean: str) -> str:
        if self._emitted_text and full_clean.startswith(self._emitted_text):
            delta = full_clean[len(self._emitted_text) :].lstrip()
        else:
            delta = full_clean
        self._emitted_text = full_clean
        return delta

    def push(self, text: str, is_final: bool = False) -> Sequence[MtEvent]:
        self._check_not_flushed()
        # Handle AsrEvent payload from ASR flush
        if hasattr(text, "text"):
            text = text.text
        if text.strip():
            logger.debug("push: %.50r is_final=%s", text, is_final)
            self._segments.append(text)
            if getattr(self, "_local_agreement", False):
                source = " ".join(self._segments)
                hyp = self._translate_ct2_tokens(
                    self._prefix + source,
                    target_prefix=self._committed_tokens or None,
                )
                if self._prev_hyp_tokens is not None:
                    agreed = _safe_partial_prefix(
                        _longest_common_prefix(self._prev_hyp_tokens, hyp),
                        self._prev_hyp_tokens,
                        hyp,
                    )
                    if len(agreed) > len(self._committed_tokens):
                        full_clean = self._clean(self._decode_ct2_tokens(agreed))
                        if self._emitted_text and full_clean.startswith(
                            self._emitted_text
                        ):
                            delta = full_clean[len(self._emitted_text) :].lstrip()
                        else:
                            delta = full_clean
                        min_words = getattr(self, "_min_commit_words", 1)
                        if delta and (
                            len(delta.split()) >= min_words or delta[-1] in ",;"
                        ):
                            self._committed_tokens = agreed
                            self._emitted_text = full_clean
                            self._prev_hyp_tokens = hyp
                            return [MtEvent(text=delta, is_final=False, t_wall=0.0)]
                self._prev_hyp_tokens = hyp
        return []

    def flush(self) -> Sequence[MtEvent]:
        self._mark_flushed()
        logger.debug("flush: %s segments buffered", len(self._segments))
        if not self._segments:
            return []
        source = " ".join(self._segments)
        logger.debug("translating: %.50r", source)
        if self._model is None:
            if getattr(self, "_local_agreement", False):
                hyp = self._translate_ct2_tokens(
                    self._prefix + source,
                    target_prefix=self._committed_tokens or None,
                )
                full_clean = self._clean(self._decode_ct2_tokens(hyp))
                delta = self._delta_text(full_clean)
                if not delta:
                    return []
                return [MtEvent(text=delta, is_final=True, t_wall=0.0)]
            text = self._translate_ct2(self._prefix + source)
        else:
            inputs = self._tokenizer(
                self._prefix + source, return_tensors="pt", truncation=True
            )
            with self._torch.no_grad():
                generated = self._model.generate(**inputs, max_new_tokens=512)
            text = self._tokenizer.batch_decode(
                generated, skip_special_tokens=True
            )[0]
        logger.debug("translated: %.50r", text)
        return [MtEvent(text=self._clean(text), is_final=True, t_wall=0.0)]

    def _translate_ct2_tokens(
        self, source: str, target_prefix: list[str] | None = None
    ) -> list[str]:
        tokens = self._tokenizer.convert_ids_to_tokens(self._tokenizer.encode(source))
        max_len = _compute_max_length(source, getattr(self, "_max_length_ratio", None))
        kwargs: dict[str, object] = {"beam_size": 1, "max_decoding_length": max_len}
        if target_prefix:
            kwargs["target_prefix"] = [target_prefix]
        result = self._translator.translate_batch([tokens], **kwargs)
        return list(result[0].hypotheses[0])

    def _decode_ct2_tokens(self, tokens: Sequence[str]) -> str:
        ids = self._tokenizer.convert_tokens_to_ids(list(tokens))
        return self._tokenizer.decode(ids, skip_special_tokens=True)

    def _translate_ct2(self, source: str) -> str:
        return self._decode_ct2_tokens(self._translate_ct2_tokens(source))

    def _clean(self, text: str) -> str:
        """Strip any output-format tag the model emits.

        Default: nothing. Subclasses override where the model echoes a language
        tag into its output — that is a formatting convention, not translation
        content, and scoring it would penalise the model for its own output
        format exactly as raw WER penalised Whisper for punctuation (D49).

        The fix belongs in the wrapper, never in the corpus: the corpus stays
        identical for every candidate.
        """
        return text.strip()

    def reset(self) -> None:
        super().reset()
        self._segments = []
        self._committed_tokens = []
        self._prev_hyp_tokens = None
        self._emitted_text = ""

    def _provenance(self, component: str) -> dict[str, object]:
        backend: dict[str, object] = {"backend": "hf"}
        if self._ct2_model_dir is not None:
            backend = {
                "backend": "ct2",
                "ct2_model_dir": self._ct2_model_dir,
                "compute_type": self._compute_type,
            }
            # 0 = CT2 default; recorded only when set so default hashes hold.
            if getattr(self, "_intra_threads", 0):
                backend["intra_threads"] = self._intra_threads
        return describe_hub_model(
            component=component,
            implementation=type(self),
            model_id=self._model_name,
            model=self._model if self._model is not None else self._hub_config_holder,
            tokenizer_revision="same-repo-as-model",
            params={
                "model_name": self._model_name,
                "src_lang": self._src_lang,
                "tgt_lang": self._tgt_lang,
                # HF params stay as before so archived params_hash values hold.
                **(
                    {
                        "ct2_model_dir": self._ct2_model_dir,
                        "compute_type": self._compute_type,
                        **(
                            {"intra_threads": self._intra_threads}
                            if getattr(self, "_intra_threads", 0)
                            else {}
                        ),
                    }
                    if self._ct2_model_dir is not None
                    else {}
                ),
            },
            invocation={
                "src_lang": self._src_lang,
                "tgt_lang": self._tgt_lang,
                "route": "direct",
                # Recorded because it is the silent-failure surface: a run whose
                # prefix was wrong is indistinguishable from a bad model unless
                # the prefix itself is in the record.
                "prefix": self._prefix,
                **backend,
            },
        )


@register("mt", "envit5")
class EnViT5MT(_T5MT):
    """`VietAI/envit5-translation` — en<->vi only."""

    def __init__(
        self,
        model_name: str = "VietAI/envit5-translation",
        src_lang: str = "vi",
        tgt_lang: str = "en",
        ct2_model_dir: str | None = None,
        compute_type: str = "float32",
        intra_threads: int = 0,
        max_length_ratio: float | None = None,
        local_agreement: bool = False,
        min_commit_words: int = 1,
    ) -> None:
        super().__init__(
            model_name,
            src_lang,
            tgt_lang,
            ct2_model_dir,
            compute_type,
            intra_threads,
            max_length_ratio=max_length_ratio,
            local_agreement=local_agreement,
            min_commit_words=min_commit_words,
        )

    def _clean(self, text: str) -> str:
        """envit5 echoes the target tag, e.g. `"en: Hello"`. Verified by smoke
        test 2026-08-15 before any scoring."""
        out = text.strip()
        for code in ENVIT5_LANGS:
            if out == f"{code}:":
                return ""
            tag = f"{code}: "
            if out.startswith(tag):
                return out[len(tag) :].strip()
        return out

    def _build_prefix(self, src_lang: str, tgt_lang: str) -> str:
        for code, role in ((src_lang, "source"), (tgt_lang, "target")):
            if code not in ENVIT5_LANGS:
                raise ValueError(
                    f"envit5 supports only {list(ENVIT5_LANGS)}; got {role} "
                    f"{code!r}. It cannot serve this direction, and producing "
                    "fluent output for it would be worse than refusing."
                )
        return f"{src_lang}: "

    def provenance(self) -> dict[str, object]:
        return self._provenance("envit5")


@register("mt", "madlad")
class MadladMT(_T5MT):
    """`google/madlad400-*` — target-token prefixed."""

    def __init__(
        self,
        model_name: str = "google/madlad400-3b-mt",
        src_lang: str = "vi",
        tgt_lang: str = "en",
    ) -> None:
        super().__init__(model_name, src_lang, tgt_lang)

    def _build_prefix(self, src_lang: str, tgt_lang: str) -> str:
        try:
            token = MADLAD_TARGET[tgt_lang]
        except KeyError:
            raise ValueError(
                f"no MADLAD target token mapped for {tgt_lang!r}; known: "
                f"{sorted(MADLAD_TARGET)}. A missing token silently translates "
                "into the wrong language."
            ) from None
        return f"{token} "

    def provenance(self) -> dict[str, object]:
        return self._provenance("madlad")

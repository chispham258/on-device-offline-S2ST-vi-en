"""BLEU and chrF.

D14: the BLEU tokenizer is chosen by target language. sacreBLEU's default 13a
splits on whitespace, which is meaningless for unsegmented Chinese and wrong for
Korean morphology. A wrong tokenizer does not fail loudly - it returns a
plausible, stable, fabricated number - so an unknown language raises instead.
"""

from __future__ import annotations

import re

import sacrebleu

from onevoice.eval.metrics.base import MetricResult

_TOKENIZERS = {
    "vi": "13a",
    "en": "13a",
    "zh": "zh",
    "ko": "ko-mecab",
}


def tokenizer_for(tgt_lang: str) -> str:
    """Return the sacreBLEU tokenizer for a target language."""
    try:
        return _TOKENIZERS[tgt_lang]
    except KeyError:
        supported = ", ".join(sorted(_TOKENIZERS))
        raise ValueError(
            f"no BLEU tokenizer configured for target language {tgt_lang!r}; "
            f"supported: {supported}"
        ) from None


def _check_lengths(hyps: list[str], refs: list[str]) -> None:
    if len(hyps) != len(refs):
        raise ValueError(
            f"hypothesis/reference length mismatch: {len(hyps)} vs {len(refs)}"
        )


_OPTIONAL_TOKENIZER_EXTRAS = {"ko-mecab": "ko"}


def bleu(hyps: list[str], refs: list[str], tgt_lang: str) -> MetricResult:
    """Corpus BLEU via sacreBLEU, tokenized per D14."""
    _check_lengths(hyps, refs)
    tokenizer = tokenizer_for(tgt_lang)
    try:
        score = sacrebleu.corpus_bleu(hyps, [refs], tokenize=tokenizer)
    except Exception as exc:
        # sacreBLEU's own tokenizers (e.g. TokenizerKoMecab) catch ImportError
        # internally and raise a bare RuntimeError with a pip-install message,
        # so a handler scoped to (ImportError, ModuleNotFoundError) never
        # fires for the case it exists for. Catch broadly instead, and
        # re-raise with this repo's install command while keeping sacreBLEU's
        # own diagnosis visible via chaining.
        extra = _OPTIONAL_TOKENIZER_EXTRAS.get(tokenizer)
        if extra is not None:
            remedy = f"Install it with: uv sync --extra {extra}."
        else:
            remedy = (
                "Falling back to a different tokenizer would produce a "
                "plausible but meaningless score, so this raises instead."
            )
        raise RuntimeError(
            f"BLEU for {tgt_lang!r} using the {tokenizer!r} tokenizer failed: "
            f"{exc}. {remedy}"
        ) from exc
    return MetricResult(
        name="bleu",
        value=score.score,
        detail={"tokenizer": tokenizer, "signature": str(score)},
    )


def chrf(hyps: list[str], refs: list[str]) -> MetricResult:
    """Corpus chrF. Character-based, so it needs no tokenizer."""
    _check_lengths(hyps, refs)
    score = sacrebleu.corpus_chrf(hyps, [refs])
    return MetricResult(name="chrf", value=score.score, detail={})


def chrfpp(hyps: list[str], refs: list[str]) -> MetricResult:
    """Corpus chrF++ (word_order=2), capturing word-level n-grams alongside chars."""
    _check_lengths(hyps, refs)
    score = sacrebleu.corpus_chrf(hyps, [refs], word_order=2)
    return MetricResult(name="chrfpp", value=score.score, detail={"word_order": 2})


def ter(hyps: list[str], refs: list[str]) -> MetricResult:
    """Corpus Translation Edit Rate (lower is better)."""
    _check_lengths(hyps, refs)
    score = sacrebleu.corpus_ter(hyps, [refs])
    return MetricResult(name="ter", value=score.score, detail={})


_TERM_RE = re.compile(r"\b(?:\d+(?:[.,]\d+)*|[A-Z][A-Za-z0-9-]{1,})\b")


def extract_critical_terms(texts: list[str]) -> list[list[str]]:
    """Extract numbers and non-sentence-initial capitalized/acronym terms."""
    out: list[list[str]] = []
    for text in texts:
        terms: list[str] = []
        for idx, tok in enumerate(text.split()):
            for m in _TERM_RE.finditer(tok):
                val = m.group(0)
                if idx == 0 and not any(c.isdigit() for c in val) and val[1:].islower():
                    continue
                if val not in terms:
                    terms.append(val)
        out.append(terms)
    return out


def term_accuracy(
    hyps: list[str],
    refs: list[str],
    terms_per_utt: list[list[str]] | None = None,
) -> MetricResult:
    """Fraction of critical terms preserved in hypotheses (and Critical-Error Rate)."""
    _check_lengths(hyps, refs)
    if terms_per_utt is None:
        terms_per_utt = extract_critical_terms(refs)
    if len(terms_per_utt) != len(hyps):
        raise ValueError(
            f"terms_per_utt length mismatch: {len(terms_per_utt)} vs {len(hyps)}"
        )
    matched = 0
    total = 0
    for hyp, terms in zip(hyps, terms_per_utt, strict=True):
        hyp_low = hyp.lower()
        for term in terms:
            total += 1
            if term.lower() in hyp_low:
                matched += 1
    acc = matched / total if total else 1.0
    return MetricResult(
        name="term_accuracy",
        value=acc,
        detail={
            "matched": matched,
            "total": total,
            "critical_error_rate": round(1.0 - acc, 6),
        },
    )

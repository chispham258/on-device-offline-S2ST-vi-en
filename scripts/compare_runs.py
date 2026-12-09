"""Judge a paired device run: base arm vs candidate arm (Pi 5 CPU optimisation).

    python -m scripts.compare_runs BASE_DIR CAND_DIR [--out result.json]

Each directory holds `run.jsonl` and optionally `device_run.json`. Reads
archived manifests only (D5): no model or pipeline code is imported.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path

from onevoice.eval.manifest import RunRecord, read_run
from onevoice.eval.metrics.timing import end_to_speech_ms
from onevoice.stats import paired_bootstrap

DEFAULT_STAGES = ("asr_flush_ms", "mt_flush_ms", "tts_process_ms")


def _p50(values: Sequence[float]) -> float:
    """Nearest-rank median, same rule as `eval.metrics.timing`."""
    if not values:
        return math.nan
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.5 * len(ordered)) - 1)]


def _stage_values(records: Sequence[RunRecord], stage: str) -> list[float]:
    return [r.timing[stage] for r in records if stage in r.timing]


def _device_problems(run_dir: Path, label: str) -> list[str]:
    """Reasons a device run is untrustworthy: throttled or governor not performance.

    A governor of "unknown" or an absent field (Mac, no cpufreq) is allowed.
    """
    path = run_dir / "device_run.json"
    if not path.exists():
        return []
    dev = json.loads(path.read_text(encoding="utf-8"))
    out: list[str] = []
    if dev.get("throttle_warning"):
        out.append(f"{label} run throttled (throttle_warning)")
    for phase in ("before", "after"):
        gov = (dev.get(phase) or {}).get("governor")
        if gov is not None and gov not in ("unknown", "performance"):
            out.append(f"{label} governor {gov!r} at {phase}, not performance")
    return out


def compare(
    base_dir: Path,
    cand_dir: Path,
    *,
    stages: Sequence[str] = DEFAULT_STAGES,
) -> dict[str, object]:
    """Compare a candidate run against a base run, utterance-paired."""
    base_dir, cand_dir = Path(base_dir), Path(cand_dir)
    base = {r.utt_id: r for r in read_run(base_dir / "run.jsonl")}
    cand = {r.utt_id: r for r in read_run(cand_dir / "run.jsonl")}

    missing = [u for u in base if u not in cand]
    common = [u for u in base if u in cand]
    identical = sum(1 for u in common if base[u].hyp_text == cand[u].hyp_text)
    empty_or_error = sum(
        1 for r in cand.values() if r.status == "error" or not r.hyp_text.strip()
    )

    stage_p50: dict[str, dict[str, float]] = {}
    for stage in stages:
        b = _p50(_stage_values(list(base.values()), stage))
        c = _p50(_stage_values(list(cand.values()), stage))
        ok = b and not math.isnan(b) and not math.isnan(c)
        drop = (b - c) / b if ok else math.nan
        stage_p50[stage] = {"base": b, "cand": c, "drop": drop}

    e2s_base = {u: end_to_speech_ms(base[u]) for u in common}
    e2s_cand = {u: end_to_speech_ms(cand[u]) for u in common}
    paired = [u for u in common if e2s_base[u] is not None and e2s_cand[u] is not None]
    if paired:

        def score_base(ids: Sequence[str]) -> float:
            return _p50([e2s_base[i] for i in ids])  # type: ignore[misc]

        def score_cand(ids: Sequence[str]) -> float:
            return _p50([e2s_cand[i] for i in ids])  # type: ignore[misc]

        cmp = paired_bootstrap(
            paired,
            score_base,
            score_cand,
            name="end_to_speech_ms p50",
            level=0.95,
        )
        e2s = {"delta": cmp.delta, "low": cmp.low, "high": cmp.high}
    else:
        e2s = {"delta": math.nan, "low": math.nan, "high": math.nan}

    reasons: list[str] = []
    if missing:
        reasons.append(f"missing utterances in candidate: {missing}")
    for label, d in (("base", base_dir), ("cand", cand_dir)):
        reasons.extend(_device_problems(d, label))

    return {
        "identical_hyp": identical,
        "n": len(base),
        "missing": missing,
        "empty_or_error": empty_or_error,
        "stage_p50": stage_p50,
        "e2s_p50_delta": e2s,
        "valid": not reasons,
        "invalid_reasons": reasons,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("base", type=Path)
    ap.add_argument("cand", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    r = compare(args.base, args.cand)
    print(f"identical_hyp: {r['identical_hyp']}/{r['n']}")
    print(f"missing: {r['missing']}")
    print(f"empty_or_error: {r['empty_or_error']}")
    for stage, v in r["stage_p50"].items():  # type: ignore[union-attr]
        print(
            f"{stage}: base={v['base']:.1f} cand={v['cand']:.1f} drop={v['drop']:+.1%}"
        )
    e = r["e2s_p50_delta"]
    print(f"e2s_p50_delta: {e['delta']:+.1f} ms [{e['low']:+.1f}, {e['high']:+.1f}]")  # type: ignore[index]
    print(f"valid: {r['valid']}")
    for reason in r["invalid_reasons"]:  # type: ignore[union-attr]
        print(f"  invalid: {reason}")
    if args.out:
        args.out.write_text(json.dumps(r, indent=2), encoding="utf-8")
    return 0 if r["valid"] else 1


if __name__ == "__main__":
    sys.exit(main())

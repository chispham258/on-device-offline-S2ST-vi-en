"""Step 2: Benchmark welcomyou/vibert-capu-onnx (fp32 & int8) on IWSLT15 & FLEURS-200."""

from __future__ import annotations

import json
import re
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

OUT_JSON = Path(__file__).parent / "exp_punct_onnx.json"
_PUNCT_RE = re.compile(r"[^\w\s]|_")
_START_TOKEN = "$START"


def _strip(s: str) -> str:
    return " ".join(_PUNCT_RE.sub(" ", unicodedata.normalize("NFC", s).lower()).split())


def main() -> None:
    import onnxruntime as ort
    from huggingface_hub import snapshot_download
    from transformers import BertTokenizerFast

    hf_dir = Path(snapshot_download("welcomyou/vibert-capu-onnx", local_files_only=True))

    def _apply_case(token: str, action: str) -> str:
        if action.endswith("LOWER"):
            return token.lower()
        if action.endswith("UPPER"):
            return token.upper()
        if action.endswith("CAPITAL"):
            return token.capitalize()
        if action.endswith("CAPITAL_1"):
            return token[0] + token[1:].capitalize() if len(token) > 1 else token
        if action.endswith("UPPER_-1"):
            return token[:-1].upper() + token[-1] if len(token) > 1 else token.upper()
        return token

    def get_target_sent_by_edits(source_tokens: list[str], edits: list[tuple[int, int, str, float]]) -> list[str]:
        target_tokens = source_tokens[:]
        shift_idx = 0
        for start, end, label, _ in edits:
            target_pos = start + shift_idx
            if start < 0:
                continue
            source_token = target_tokens[target_pos] if len(target_tokens) > target_pos else ""
            if label == "":
                del target_tokens[target_pos]
                shift_idx -= 1
            elif start == end:
                word = label.replace("$APPEND_", "")
                if (target_pos < len(target_tokens) and target_tokens[target_pos] == word) or (
                    target_pos > 0 and target_tokens[target_pos - 1] == word
                ):
                    continue
                target_tokens[target_pos:target_pos] = [word]
                shift_idx += 1
            elif label.startswith("$TRANSFORM_CASE_"):
                target_tokens[target_pos] = _apply_case(source_token, label)
            elif label.startswith("$MERGE_"):
                target_tokens[target_pos + 1 : target_pos + 1] = [label]
                shift_idx += 1
        if any(x.startswith("$MERGE_") for x in target_tokens):
            if target_tokens and target_tokens[0].startswith("$MERGE_"):
                target_tokens = target_tokens[1:]
            if target_tokens and target_tokens[-1].startswith("$MERGE_"):
                target_tokens = target_tokens[:-1]
            line = " ".join(target_tokens).replace(" $MERGE_SPACE ", "")
            target_tokens = line.split()
        return target_tokens

    tok = BertTokenizerFast(
        vocab_file=str(hf_dir / "vocab.txt"),
        do_lower_case=False,
        do_basic_tokenize=False,
    )
    tok.add_tokens([_START_TOKEN])

    labels_file = hf_dir / "vocabulary" / "labels.txt"
    labels = [x.strip() for x in labels_file.read_text(encoding="utf-8").splitlines() if x.strip()]
    id2label = {i: lab for i, lab in enumerate(labels)}
    noop_index = labels.index("$KEEP")

    fp32_path = hf_dir / "vibert-capu.onnx"
    int8_path = hf_dir / "vibert-capu.int8.onnx"
    print("fp32 MB:", round(fp32_path.stat().st_size / 1e6, 1), "int8 MB:", round(int8_path.stat().st_size / 1e6, 1))

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2

    def make_restorer(onnx_path: Path, iterations: int = 3, max_len: int = 128):
        sess = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])

        def restore(text: str) -> tuple[str, float]:
            words = text.split()
            if len(words) < 3:
                return text, 0.0
            t0 = time.perf_counter()
            cur_words = words[:]
            for _ in range(iterations):
                head = cur_words[:max_len]
                tail = cur_words[max_len:]
                seq = [_START_TOKEN] + head
                enc = tok(
                    [seq],
                    is_split_into_words=True,
                    add_special_tokens=False,
                    truncation=True,
                    max_length=256,
                    return_tensors="np",
                )
                wids = enc.word_ids(0)
                offsets = [0]
                for i in range(1, len(wids)):
                    if wids[i] != wids[i - 1]:
                        offsets.append(i)
                feed = {
                    "input_ids": enc["input_ids"].astype(np.int64),
                    "attention_mask": enc["attention_mask"].astype(np.int64),
                    "token_type_ids": np.zeros_like(enc["input_ids"], dtype=np.int64),
                    "input_offsets": np.array([offsets], dtype=np.int64),
                }
                logits = sess.run(None, feed)[0][0]
                idxs = logits.argmax(axis=-1)
                if int(idxs.max()) == noop_index:
                    break
                edits = []
                for i in range(len(head) + 1):
                    if i >= len(idxs) or int(idxs[i]) == noop_index:
                        continue
                    sugg = id2label.get(int(idxs[i]), "$KEEP")
                    if sugg in ("@@UNKNOWN@@", "@@PADDING@@", "$KEEP"):
                        continue
                    if sugg.startswith(("$REPLACE_", "$TRANSFORM_")) or sugg == "$DELETE":
                        start_pos, end_pos = i, i + 1
                    elif sugg.startswith(("$APPEND_", "$MERGE_")):
                        start_pos, end_pos = i + 1, i + 1
                    else:
                        continue
                    if sugg == "$DELETE":
                        clear = ""
                    elif sugg.startswith(("$TRANSFORM_", "$MERGE_")):
                        clear = sugg
                    else:
                        clear = sugg[sugg.index("_") + 1 :]
                    edits.append((start_pos - 1, end_pos - 1, clear, 1.0))
                if not edits:
                    break
                next_head = get_target_sent_by_edits(head, edits)
                next_words = next_head + tail
                if next_words == cur_words:
                    break
                cur_words = next_words
            out = re.sub(r"\s+([:.,?])", r"\1", " ".join(cur_words))
            return out, (time.perf_counter() - t0) * 1000.0

        return restore

    restore_int8_1 = make_restorer(int8_path, iterations=1)
    restore_int8_3 = make_restorer(int8_path, iterations=3)
    restore_fp32_3 = make_restorer(fp32_path, iterations=3)

    sanity_in = "hà nội là thủ đô việt nam tôi yêu nó"
    sanity_1, _ = restore_int8_1(sanity_in)
    sanity_3, _ = restore_int8_3(sanity_in)
    print("Sanity 1iter:", sanity_1)
    print("Sanity 3iter:", sanity_3)

    iw_rows = [json.loads(x) for x in (ROOT / "runs/ood_eval/iwslt15_vi_en_200.jsonl").read_text().splitlines() if x.strip()]
    fl_refs = [json.loads(x) for x in (ROOT / "corpora/fleurs_vi_en_200/refs.jsonl").read_text().splitlines() if x.strip()]
    fl_gip = [json.loads(x)["asr_text"] for x in (ROOT / "runs/ood_eval/fleurs200_gipformer_greedy.jsonl").read_text().splitlines() if x.strip()]

    from onevoice.components.t5_mt import EnViT5MT
    from onevoice.eval.metrics.text import bleu, chrf

    mt = EnViT5MT(
        ct2_model_dir=str(ROOT / "models" / "envit5-ct2-int8"),
        compute_type="int8",
        intra_threads=2,
        max_length_ratio=3.0,
    )

    def eval_mt(srcs: list[str], golds: list[str]) -> tuple[float, float]:
        hyps = []
        for s in srcs:
            mt.reset()
            mt.push(s, is_final=True)
            hyps.append(" ".join(e.text for e in mt.flush() if e.text).strip())
        return round(bleu(hyps, golds, "en").value, 2), round(chrf(hyps, golds).value, 2)

    iw_vi = [r["vi"] for r in iw_rows]
    iw_en = [r["en"] for r in iw_rows]
    iw_nopunct = [_strip(s) for s in iw_vi]

    iw_int8_1, lats_int8_1 = zip(*(restore_int8_1(s) for s in iw_nopunct))
    iw_int8_3, lats_int8_3 = zip(*(restore_int8_3(s) for s in iw_nopunct))
    iw_fp32_3, lats_fp32_3 = zip(*(restore_fp32_3(s) for s in iw_nopunct))

    fl_golds = [r["ref_text"] for r in fl_refs]
    fl_int8_1, fl_lats_1 = zip(*(restore_int8_1(s) for s in fl_gip))
    fl_int8_3, fl_lats_3 = zip(*(restore_int8_3(s) for s in fl_gip))

    results = {
        "fp32_mb": round(fp32_path.stat().st_size / 1e6, 1),
        "int8_mb": round(int8_path.stat().st_size / 1e6, 1),
        "sample_sanity_int8_1iter": sanity_1,
        "sample_sanity_int8_3iter": sanity_3,
        "punct_int8_1iter_ms_p50": round(float(np.percentile(lats_int8_1, 50)), 1),
        "punct_int8_1iter_ms_p95": round(float(np.percentile(lats_int8_1, 95)), 1),
        "punct_int8_3iter_ms_p50": round(float(np.percentile(lats_int8_3, 50)), 1),
        "punct_int8_3iter_ms_p95": round(float(np.percentile(lats_int8_3, 95)), 1),
        "punct_fp32_3iter_ms_p50": round(float(np.percentile(lats_fp32_3, 50)), 1),
        "iwslt_200": {
            "nopunct": eval_mt(iw_nopunct, iw_en),
            "vibert_int8_1iter": eval_mt(list(iw_int8_1), iw_en),
            "vibert_int8_3iter": eval_mt(list(iw_int8_3), iw_en),
            "vibert_fp32_3iter": eval_mt(list(iw_fp32_3), iw_en),
            "oracle_orig": eval_mt(iw_vi, iw_en),
        },
        "fleurs_200_gipformer": {
            "ms_p50_1iter": round(float(np.percentile(fl_lats_1, 50)), 1),
            "ms_p50_3iter": round(float(np.percentile(fl_lats_3, 50)), 1),
            "raw_gipformer": eval_mt(fl_gip, fl_golds),
            "gipformer_vibert_int8_1iter": eval_mt(list(fl_int8_1), fl_golds),
            "gipformer_vibert_int8_3iter": eval_mt(list(fl_int8_3), fl_golds),
        },
        "sample_iwslt_int8": iw_int8_3[0],
    }
    print(json.dumps(results, indent=2, ensure_ascii=False))
    OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()

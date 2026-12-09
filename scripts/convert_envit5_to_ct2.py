#!/usr/bin/env python3
"""Convert VietAI/envit5-translation to CTranslate2 for `EnViT5MT(ct2_model_dir=...)`.

    uv run python scripts/convert_envit5_to_ct2.py                 # float32
    uv run python scripts/convert_envit5_to_ct2.py --quantization int8

float32 is the lossless default (byte-identical to HF on fixed 22). The source
commit is written next to the model so a CT2 directory can be traced back to
the checkpoint it came from.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ctranslate2.converters import TransformersConverter
from transformers import AutoConfig

MODEL = "VietAI/envit5-translation"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quantization", default="float32",
                        choices=["float32", "int8", "int8_float32", "float16"])
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    out = Path(args.output or f"models/envit5-ct2-{args.quantization}")

    TransformersConverter(MODEL).convert(
        str(out), quantization=args.quantization, force=True
    )
    source = {
        "model_id": MODEL,
        "commit_hash": AutoConfig.from_pretrained(MODEL)._commit_hash,
        "quantization": args.quantization,
    }
    (out / "source.json").write_text(json.dumps(source, indent=2) + "\n")
    print(out, source)


if __name__ == "__main__":
    main()

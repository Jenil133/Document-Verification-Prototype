#!/usr/bin/env python3
"""CLI: generate synthetic train/val/test files (JSONL + CSV) and manifest."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow `python scripts/generate_dataset.py` without a prior editable install.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from docv_behavior.synthetic import SyntheticConfig, generate_split_files


def main() -> None:
    p = argparse.ArgumentParser(description="Generate synthetic DocV session dataset.")
    p.add_argument("--out-dir", type=Path, default=Path("data/synthetic"), help="Output directory.")
    p.add_argument("--n", type=int, default=10_000, help="Total rows (>=10000 recommended).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fraud-fraction", type=float, default=0.5, dest="fraud_fraction")
    args = p.parse_args()
    if args.n < 1000:
        raise SystemExit("--n should be at least 1000 for meaningful POC splits")
    cfg = SyntheticConfig(seed=args.seed, fraud_fraction=args.fraud_fraction)
    paths = generate_split_files(args.out_dir, n=args.n, cfg=cfg)
    for k, v in paths.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()

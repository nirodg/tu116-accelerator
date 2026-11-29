#!/usr/bin/env python3
"""Screen same-weight perplexity changes; not an equivalence or significance test."""
import math
import os
import re
import sys
from pathlib import Path

def read_ppl(path):
    text = path.read_text(errors="replace")
    matches = re.findall(r"Final estimate:\s*PPL\s*=\s*(\S+)\s*\+/-\s*(\S+)", text)
    if not matches:
        raise ValueError(f"No final PPL estimate: {path}")
    ppl, sd = map(float, matches[-1])
    if not (math.isfinite(ppl) and ppl > 0 and math.isfinite(sd) and sd >= 0):
        raise ValueError(f"Invalid PPL estimate: {path}")
    chunks = re.findall(r"(?:computing|calculating perplexity) over (\d+) chunks", text)
    if not chunks or int(chunks[-1]) < 2:
        raise ValueError(f"Missing chunk count or corpus too short: {path}")
    return ppl, sd, int(chunks[-1])

def main():
    root = Path(sys.argv[1])
    tolerance = float(os.getenv("PPL_TOLERANCE_PCT", "1.0"))
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Invalid PPL_TOLERANCE_PCT")
    failed = False
    print("| Quant | Stock PPL | Pascal PPL | Relative change | Chunks | Screen |")
    print("|---|---:|---:|---:|---:|---|")
    for q in ("Q4_0", "Q8_0", "BF16"):
        a, sa, na = read_ppl(root / "stock-cuda12" / f"{q}.log")
        b, sb, nb = read_ppl(root / "pascal-mmq" / f"{q}.log")
        if na != nb:
            raise ValueError(f"Chunk mismatch for {q}")
        delta = 100 * (b / a - 1)
        flag = abs(delta) > tolerance
        failed |= flag
        print(f"| {q} | {a:.4f} ± {sa:.5f} | {b:.4f} ± {sb:.5f} | {delta:+.3f}% | {na} | {'REVIEW' if flag else 'Within threshold'} |")
    print(f"\nScreen threshold: ±{tolerance:g}%. Not a proof of equivalent logits or task accuracy.")
    return int(failed)

if __name__ == "__main__":
    sys.exit(main())

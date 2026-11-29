#!/usr/bin/env python3
"""Compare matching llama-bench test cases; reject changed experimental controls."""
import argparse
import difflib
import json
import sys
from pathlib import Path
from statistics import mean

QUANTS = ('Q4_0', 'Q8_0', 'BF16')
CONTROLS = ('source-revision', 'revision', 'SHA256SUMS', 'args.txt', 'gpu-identity.txt', 'cpu.txt', 'kernel.txt', 'cuda.txt')
KEYS = ('n_prompt', 'n_gen', 'n_depth', 'n_batch', 'n_ubatch', 'n_threads', 'n_gpu_layers', 'flash_attn', 'type_k', 'type_v')

# lscpu includes live clock readings; they are telemetry, not CPU identity.
VOLATILE_CPU_FIELDS = {'CPU(s) scaling MHz', 'CPU MHz'}

def cpu_control(path):
    lines = []
    for line in path.read_text().splitlines():
        key, sep, value = line.partition(':')
        if sep and key.strip() in VOLATILE_CPU_FIELDS:
            continue
        lines.append(f'{key.strip()}: {value.strip()}' if sep else line.strip())
    return lines

def load(folder):
    if not (folder / 'COMPLETE').exists():
        raise ValueError(f'Incomplete run: {folder}')
    data = {}
    for quant in QUANTS:
        for row in json.loads((folder / f'{quant}.json').read_text()):
            if 'CUDA' not in str(row.get('backends', row.get('backend', ''))).upper():
                raise ValueError(f'CUDA backend not confirmed: {folder}/{quant}')
            key = (quant, *(str(row.get(k, '')) for k in KEYS))
            if key in data:
                raise ValueError(f'Duplicate test: {key}')
            data[key] = (float(row['avg_ts']), float(row.get('stddev_ts', 0)))
    return data

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('before', type=Path)
    p.add_argument('after', type=Path)
    p.add_argument('before_repeat', type=Path, nargs='?')
    args = p.parse_args()
    dirs = [args.before, args.after] + ([args.before_repeat] if args.before_repeat else [])
    for control in CONTROLS:
        for folder in dirs[1:]:
            a, b = dirs[0] / control, folder / control
            if a.read_bytes() == b.read_bytes():
                continue
            if control == 'cpu.txt':
                stable_a, stable_b = cpu_control(a), cpu_control(b)
                if stable_a == stable_b:
                    print(f'Note: ignoring live CPU frequency/formatting changes: {folder}', file=sys.stderr)
                    continue
                print('\n'.join(difflib.unified_diff(stable_a, stable_b, fromfile=str(a), tofile=str(b), lineterm='')), file=sys.stderr)
            raise SystemExit(f'Unmatched control {control}: {folder}')
    data = [load(d) for d in dirs]
    if any(set(d) != set(data[0]) for d in data[1:]):
        raise SystemExit('Test case mismatch')
    print('# TU116 benchmark comparison\n')
    print('| Quant | Test | Before t/s | After t/s | Change | After SD | A/A drift |')
    print('|---|---|---:|---:|---:|---:|---:|')
    for key, (a, _) in data[0].items():
        b, sd = data[1][key]
        baseline = mean([a, data[2][key][0]]) if len(data)==3 else a
        drift = f'{100*(data[2][key][0]/a-1):+.1f}%' if len(data)==3 else '—'
        quant, pp, tg, *_ = key
        print(f'| {quant} | pp{pp}/tg{tg} | {baseline:.2f} | {b:.2f} | {100*(b/baseline-1):+.2f}% | {sd:.2f} | {drift} |')
    print('\nBefore = average of A1/A2 if supplied. SD = within-run standard deviation, not a significance test.\nCheck telemetry, A/A drift and correctness before accepting a speedup.')

if __name__ == '__main__':
    main()

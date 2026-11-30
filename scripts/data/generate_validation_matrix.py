#!/usr/bin/env python3
"""Small SPD grid with uneven row lengths and non-multiple-of-warp row count."""
import argparse
from pathlib import Path
parser = argparse.ArgumentParser()
parser.add_argument('output', type=Path)
parser.add_argument('--side', type=int, default=17)
args = parser.parse_args()
if args.side < 1:
    parser.error('--side must be positive')
side = args.side
entries = []
for row in range(side):
    for col in range(side):
        i = row * side + col + 1
        entries.append((i, i, 4))
        if row:
            entries.append((i, i - side, -1))
        if col:
            entries.append((i, i - 1, -1))
args.output.parent.mkdir(parents=True, exist_ok=True)
with args.output.open('w') as stream:
    stream.write(f'%%MatrixMarket matrix coordinate real symmetric\n{side*side} {side*side} {len(entries)}\n')
    for i, j, value in entries:
        stream.write(f'{i} {j} {value}\n')

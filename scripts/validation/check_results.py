#!/usr/bin/env python3
"""Reject failed CSVs and compare solver settings/iterations for A/B runs."""
import argparse
import csv
import math
from pathlib import Path


def load(path):
    with open(path, newline='') as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f'{path}: no measured rows')
    for row in rows:
        residual = float(row['relative_residual'])
        if (row['status'] != 'converged' or row['correct'] != '1' or
                not math.isfinite(residual) or residual > float(row['rtol'])):
            raise ValueError(f'{path}: failed residual/status: {row}')
        if not math.isfinite(float(row['solve_ms'])) or float(row['solve_ms']) < 0:
            raise ValueError(f'{path}: invalid timing')
    return rows


def compare(reference, candidate):
    import statistics
    keys = ('matrix', 'n', 'nnz', 'ordering', 'solver', 'rhs', 'rtol', 'atol', 'max_iterations')
    def grouped(rows):
        groups = {}
        for row in rows:
            key = tuple(row[k] if k not in ('rtol', 'atol') else float(row[k]) for k in keys)
            groups.setdefault(key, []).append(int(row['iterations']))
        return groups
    left, right = grouped(reference), grouped(candidate)
    if left.keys() != right.keys():
        raise ValueError('A/B matrix, ordering, solver or stopping settings differ')
    for key, values in left.items():
        baseline = statistics.median(values)
        if any(abs(value - baseline) > max(2, 0.05 * baseline) for value in right[key]):
            raise ValueError(f'A/B iteration drift exceeds 5% (minimum 2): {key}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('csvs', nargs='+', type=Path)
    parser.add_argument('--reference', type=Path)
    args = parser.parse_args()
    reference = load(args.reference) if args.reference else None
    for path in args.csvs:
        rows = load(path)
        if reference is not None:
            compare(reference, rows)
        print(f'PASS {path}: {len(rows)} certified rows')

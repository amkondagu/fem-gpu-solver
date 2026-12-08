#!/usr/bin/env python3
"""Offline analysis only; the GPU-node runner itself does not require Python.

python3 scripts/analysis/summarize_final.py RUN_DIRECTORY [--plots]
"""
import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


def write_csv(path, rows, fields=None):
    if not fields:
        fields = list(rows[0]) if rows else ['note']
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def summarize(rows, expected):
    result = []
    groups = defaultdict(list)
    identity = ('matrix', 'ordering', 'case', 'backend', 'threads', 'spmv', 'lanes')
    for row in rows:
        groups[tuple(row.get(key, '') for key in identity)].append(row)
    for key, values in sorted(groups.items()):
        entry = dict(zip(identity, key))
        entry.update(n=values[0]['n'], nnz=values[0]['nnz'], runs=len(values))
        valid = (len(values) == expected and
                 {int(row['repeat']) for row in values} == set(range(expected)))
        for row in values:
            residual = float(row['relative_residual'])
            valid = (valid and row.get('analysis_settings_match', '1') == '1' and row['status'] == 'converged' and row['correct'] == '1'
                     and math.isfinite(residual) and 0 <= residual <= float(row['rtol'])
                     and row['solver'] == 'jacobi_pcg' and row['rhs'] == 'ones'
                     and all(math.isfinite(float(row[name])) and float(row[name]) >= 0
                             for name in ('verified_solve_ms', 'solve_ms', 'accounted_total_ms')))
        entry['valid'] = int(valid)
        metrics = {'verified_ms': 'verified_solve_ms', 'solve_ms': 'solve_ms',
                   'first_use_ms': 'accounted_total_ms', 'iterations': 'iterations'}
        for name, source in metrics.items():
            entry[name] = statistics.median(float(row[source]) for row in values) if valid else ''
        times = [float(row['verified_solve_ms']) for row in values]
        entry['min_verified_ms'] = min(times) if valid else ''
        entry['max_verified_ms'] = max(times) if valid else ''
        entry['rcm_preprocess_ms'] = statistics.median(
            float(row.get('reordering_ms') or 0) + float(row.get('rhs_permutation_ms') or 0)
            for row in values) if valid else ''
        result.append(entry)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--plots', action='store_true')
    args = parser.parse_args()
    root = args.run.resolve()
    out = root / 'analysis'
    out.mkdir(exist_ok=True)
    method = dict(line.split('=', 1) for line in (root/'methodology.txt').read_text().splitlines() if '=' in line)
    expected = int(method['repeats'])
    all_rows = []
    for path in sorted((root/'measurements').glob('*.csv')):
        case = path.stem.rsplit('.', 1)[-1]
        for row in read_csv(path):
            matches = (row['solver'] == method['solver'] and row['rhs'] == method['rhs']
                       and float(row['rtol']) == float(method['rtol']) and float(row['atol']) == float(method['atol'])
                       and int(row['max_iterations']) == int(method['max_iterations']))
            row.update(case=case, source_csv=str(path.relative_to(root)), analysis_settings_match=str(int(matches)))
            all_rows.append(row)
    if not all_rows:
        raise SystemExit('No final measurements; tuning and validation data are never substituted.')
    fields = list(dict.fromkeys(key for row in all_rows for key in row))
    write_csv(out/'measurements.csv', all_rows, fields)
    summary = summarize(all_rows, expected)
    write_csv(out/'summary.csv', summary)
    valid = [row for row in summary if row['valid']]
    best = []
    for matrix in sorted({row['matrix'] for row in all_rows}):
        entry = {'matrix': matrix, 'n': next(row['n'] for row in all_rows if row['matrix'] == matrix)}
        for case in ('single', 'parallel', 'gpu'):
            candidates = [row for row in valid if row['matrix'] == matrix and row['case'] == case]
            for metric in ('verified_ms', 'first_use_ms'):
                winner = min(candidates, key=lambda row: row[metric]) if candidates else None
                entry[case+'_'+metric] = winner[metric] if winner else ''
                entry[case+'_'+metric+'_ordering'] = winner['ordering'] if winner else ''
            winner = min(candidates, key=lambda row: row['verified_ms']) if candidates else None
            entry[case+'_configuration'] = ('{} threads={} kernel={} lanes={}'.format(
                winner['backend'], winner['threads'], winner['spmv'], winner['lanes'])) if winner else ''
        for case in ('parallel', 'gpu'):
            for metric in ('verified_ms', 'first_use_ms'):
                baseline, candidate = entry['single_'+metric], entry[case+'_'+metric]
                entry[case+'_speedup_'+metric] = baseline/candidate if baseline and candidate else ''
        best.append(entry)
    write_csv(out/'best.csv', best)
    rcm = []
    for original in valid:
        if original['ordering'] != 'original':
            continue
        reordered = next((row for row in valid if row['matrix'] == original['matrix']
                          and row['case'] == original['case'] and row['ordering'] == 'reordered'), None)
        if reordered:
            saving = original['verified_ms'] - reordered['verified_ms']
            rcm.append(dict(matrix=original['matrix'], case=original['case'],
                            original_ms=original['verified_ms'], reordered_ms=reordered['verified_ms'],
                            speedup=original['verified_ms']/reordered['verified_ms'],
                            preprocess_ms=reordered['rcm_preprocess_ms'],
                            approximate_break_even_solves=max(1, math.ceil(reordered['rcm_preprocess_ms']/saving)) if saving > 0 else '',
                            assumption='RCM and RHS mapping reused; other setup differences excluded'))
    write_csv(out/'rcm.csv', rcm)
    scaling_rows = []
    for path in sorted((root/'scaling').glob('*.csv')):
        for row in read_csv(path):
            row['case'] = 'scaling'
            scaling_rows.append(row)
    scaling = summarize(scaling_rows, expected)
    for row in scaling:
        baseline = next((other for other in scaling if other['matrix'] == row['matrix']
                         and other['threads'] == '1' and other['valid']), None)
        speedup = baseline['verified_ms']/row['verified_ms'] if baseline and row['valid'] else ''
        count = int(row['threads'])
        row['speedup_vs_parallel_one_thread'] = speedup
        row['ideal_speedup'] = count
        row['effective_serial_fraction'] = ((1/speedup - 1/count)/(1 - 1/count)) if speedup and count > 1 else ''
    write_csv(out/'scaling.csv', scaling)
    optimization = []
    for path in sorted((root/'optimization').glob('*.csv')):
        source = read_csv(path)
        for row in source:
            row['case'] = 'old_warp'
        for before in summarize(source, expected):
            after = next((row for row in valid if row['matrix'] == before['matrix'] and row['case'] == 'gpu'
                          and row['ordering'] == before['ordering']), None)
            if before['valid'] and after:
                optimization.append(dict(matrix=before['matrix'], ordering=before['ordering'],
                                         warp_ms=before['verified_ms'], selected_ms=after['verified_ms'],
                                         speedup=before['verified_ms']/after['verified_ms'],
                                         selected_kernel=after['spmv'], selected_lanes=after['lanes']))
    write_csv(out/'optimization.csv', optimization)
    meta = json.loads((root/'metadata.json').read_text())
    machine_file = next(iter(sorted((root/'logs').glob('*-environment.out'))), None)
    machine = machine_file.read_text().splitlines()[0] if machine_file else 'see metadata'
    title = '{} | {} | {} measured runs/point'.format(machine, meta['commit'][:8], expected)
    if args.plots:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        for matrix in sorted({row['matrix'] for row in scaling}):
            points = sorted((row for row in scaling if row['matrix'] == matrix and row['valid']
                             and row['speedup_vs_parallel_one_thread']), key=lambda row: int(row['threads']))
            if points:
                ax.plot([int(row['threads']) for row in points], [row['speedup_vs_parallel_one_thread'] for row in points], 'o-', label=matrix)
        counts = sorted({int(row['threads']) for row in scaling})
        if counts:
            ax.plot(counts, counts, '--', color='gray', label='ideal')
        ax.set(xlabel='CPU threads', ylabel='Speedup versus same backend at 1 thread', title=title)
        ax.legend(); fig.tight_layout(); fig.savefig(out/'figure1-cpu-scaling.png', dpi=180); plt.close(fig)
        fig, ax = plt.subplots()
        for case in ('single', 'parallel', 'gpu'):
            points = [row for row in best if row[case+'_verified_ms']]
            ax.scatter([int(row['n']) for row in points], [row[case+'_verified_ms'] for row in points], label=case)
        ax.set(xlabel='Unknowns (matrix rows)', ylabel='Verified solve time (ms)', xscale='log', yscale='log', title=title)
        ax.legend(); fig.tight_layout(); fig.savefig(out/'figure2-runtime-vs-size.png', dpi=180); plt.close(fig)
    # A complete summary requires every matrix/case/ordering, not just surviving files.
    expected_ids = []
    for line in (root/'requested_cases.tsv').read_text().splitlines():
        if line and not line.startswith('#'):
            expected_ids.append(line.split('\t')[0])
    observed = {(row['matrix'],row['case'],row['ordering']) for row in valid}
    missing = [(matrix,case,ordering) for matrix in expected_ids for case in ('single','parallel','gpu')
               for ordering in ('original','reordered') if (matrix,case,ordering) not in observed]
    report = dict(expected_matrices=len(expected_ids), measured_rows=len(all_rows),
                  valid_configuration_groups=len(valid), missing_or_invalid_groups=missing,
                  run_status=(root/'status.txt').read_text().strip(),
                  note='No failed groups or tuning/profiler timings enter the summary. Amdahl fraction includes parallel overhead. First-use excludes file I/O.')
    (out/'coverage.json').write_text(json.dumps(report, indent=2)+'\n')
    print('Wrote {}'.format(out))
    print('Measured rows: {}; valid groups: {}; missing/invalid groups: {}'.format(len(all_rows),len(valid),len(missing)))
    if missing:
        raise SystemExit(2)


if __name__ == '__main__':
    main()

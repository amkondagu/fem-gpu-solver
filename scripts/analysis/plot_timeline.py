#!/usr/bin/env python3
"""Plot Figure 3 from an exported Nsight Systems SQLite trace (offline).

python3 scripts/analysis/plot_timeline.py TRACE.sqlite --output OUTPUT_DIR
Inclusive host/API/GPU lanes overlap; they are never added into a fake total.
"""
import argparse
import csv
import json
import sqlite3
from pathlib import Path


def merged(intervals):
    result = []
    for start, end in sorted(intervals):
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(end, result[-1][1]))
        else:
            result.append((start, end))
    return result


def duration(intervals):
    return sum(end-start for start, end in merged(intervals))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sqlite', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--ordering', choices=('original', 'reordered', 'application'), default='original')
    args = parser.parse_args()
    connection = sqlite3.connect(str(args.sqlite))
    connection.row_factory = sqlite3.Row
    tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    strings = dict(connection.execute('SELECT id,value FROM StringIds')) if 'StringIds' in tables else {}
    def rows(table):
        return [dict(row) for row in connection.execute('SELECT * FROM "'+table+'"')] if table in tables else []
    def name(row):
        return row.get('text') or strings.get(row.get('textId'), '') or strings.get(row.get('nameId'), '')
    nvtx = [row for row in rows('NVTX_EVENTS') if row.get('end') is not None and row['end'] > row['start']]
    regions = [row for row in nvtx if name(row) == args.ordering]
    if not regions:
        raise SystemExit('Required NVTX range absent. Use gpu_cg_profile with a successful NVTX-enabled build; do not invent phase times.')
    region = min(regions, key=lambda row: row['start'])
    start, end = region['start'], region['end']
    intervals = []
    def add(lane, row, label):
        begin, finish = max(start,row['start']), min(end,row['end'])
        if finish > begin:
            intervals.append(dict(lane=lane, start_ms=(begin-start)/1e6, end_ms=(finish-start)/1e6,
                                  duration_ms=(finish-begin)/1e6, label=label))
    for row in nvtx:
        if name(row) not in ('application','original','reordered'):
            add('Host phases (inclusive)', row, name(row))
    for row in rows('CUPTI_ACTIVITY_KIND_RUNTIME'):
        label = name(row)
        add('Host synchronization' if 'Synchronize' in label else 'Other CUDA API', row, label)
    for row in rows('CUPTI_ACTIVITY_KIND_KERNEL'):
        add('GPU kernels', row, strings.get(row.get('demangledName'), 'kernel'))
    for row in rows('CUPTI_ACTIVITY_KIND_MEMCPY'):
        kind = row.get('copyKind')
        add('H2D' if kind == 1 else 'D2H' if kind == 2 else 'Other GPU copies', row, 'copyKind='+str(kind))
    for row in rows('CUPTI_ACTIVITY_KIND_MEMSET'):
        add('Other GPU copies', row, 'memset')
    if not any(row['lane'] == 'GPU kernels' for row in intervals):
        raise SystemExit('No kernel activities: collect with --cuda-graph-trace=node.')
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output/'phase_intervals.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(intervals[0]))
        writer.writeheader(); writer.writerows(intervals)
    lanes = ['Host phases (inclusive)','Host synchronization','Other CUDA API','GPU kernels','H2D','D2H','Other GPU copies']
    totals = {lane:duration([(row['start_ms'],row['end_ms']) for row in intervals if row['lane']==lane]) for lane in lanes}
    wall = (end-start)/1e6
    totals.update(profiled_region_ms=wall, gpu_kernel_active_fraction=totals['GPU kernels']/wall,
                  scope=args.ordering, source=str(args.sqlite),
                  warning='Profiled times include tracing overhead. Host phase and CUDA API intervals overlap GPU activity; do not sum lanes. Synchronization is API wall time, not pure CPU idle time. Ordering range includes setup and cleanup; original range excludes file I/O, context initialization and earlier RCM preprocessing. Its profiled wall duration is not the reusable-data timer.')
    (args.output/'phase_summary.json').write_text(json.dumps(totals,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    campaign = args.sqlite.resolve().parent.parent
    metadata = json.loads((campaign/'metadata.json').read_text()) if (campaign/'metadata.json').exists() else {}
    environments = sorted((campaign/'logs').glob('*-environment.out')) if (campaign/'logs').exists() else []
    machine = environments[0].read_text().splitlines()[0] if environments else 'machine: see run metadata'
    caption = '{} | {} | {}'.format(machine,args.sqlite.stem,metadata.get('commit','unknown')[:8])
    fig, ax = plt.subplots(figsize=(12,5))
    colors = ['0.7','tab:orange','tab:gray','tab:green','tab:blue','tab:purple','tab:brown']
    for i,(lane,color) in enumerate(zip(lanes,colors)):
        bars = [(row['start_ms'],row['duration_ms']) for row in intervals if row['lane']==lane]
        if bars:
            ax.broken_barh(bars,(i-.35,.7),facecolors=color)
    ax.set(yticks=range(len(lanes)), yticklabels=lanes, xlabel='Time within profiled {} solve (ms)'.format(args.ordering),
           title=caption+' | one diagnostic solve; overlapping lanes',xlim=(0,wall))
    ax.invert_yaxis(); fig.tight_layout(); fig.savefig(args.output/'figure3-timeline.png',dpi=180)
    print('Wrote timeline and phase intervals to {}'.format(args.output))


if __name__ == '__main__':
    main()

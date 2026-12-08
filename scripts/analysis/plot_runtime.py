#!/usr/bin/env python3
"""Generate Figure 2 from fresh, certified benchmark CSVs (not saved medians)."""
import argparse
import csv
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]


def collect(manifest, results, selected=None):
    with manifest.open() as f:
        cases = list(csv.DictReader(f, delimiter='\t'))
    if selected:
        cases = [c for c in cases if c['matrix'] in selected]
        if {c['matrix'] for c in cases} != set(selected):
            raise ValueError('Unknown matrix in --matrix')
    points = []
    commits = set()
    for c in cases:
        name = c['matrix']
        for series in ('single', 'parallel', 'gpu'):
            if series == 'single' and c['single'] == 'none':
                continue
            folder = results / ('gpu' if series == 'gpu' else 'cpu') / name
            if not (folder / 'SUCCESS').is_file():
                raise ValueError(f'Incomplete task: {folder}')
            commits.add((folder / 'commit.txt').read_text().strip())
            path = folder / (series + '.csv')
            with path.open() as f:
                rows = [r for r in csv.DictReader(f) if r['ordering'] == 'original']
            if len(rows) != 5 or {int(r['repeat']) for r in rows} != set(range(5)):
                raise ValueError(f'Expected exactly five original-order repetitions: {path}')
            for r in rows:
                valid = (r['matrix'] == name and int(r['n']) == int(c['n'])
                         and r['status'] == 'converged' and r['correct'] == '1'
                         and r['solver'] == 'jacobi_pcg' and r['rhs'] == 'ones'
                         and float(r['rtol']) == 1e-8 and float(r['atol']) == 0
                         and int(r['max_iterations']) == 50000
                         and 0 <= float(r['relative_residual']) <= 1e-8
                         and math.isfinite(float(r['verified_solve_ms']))
                         and float(r['verified_solve_ms']) > 0)
                if series == 'gpu':
                    valid &= (r['spmv'] == c['spmv'] and r['lanes'] == c['lanes']
                              and r['block_threads'] == '256' and r['broadcast'] == '0'
                              and r['max_blocks'] == '0')
                else:
                    serial = series == 'single' and c['single'] == 'serial'
                    valid &= (r['backend'] == ('serial' if serial else 'openmp_pcg')
                              and int(r['threads']) == (1 if series == 'single' else int(c['threads']))
                              and (serial or r['schedule'] == 'static'))
                if not valid:
                    raise ValueError(f'Invalid measurement/configuration: {path}')
            points.append(dict(matrix=name, n=int(c['n']), series=series,
                               runs=5, median_ms=median(float(r['verified_solve_ms']) for r in rows)))
        cpu_hash = (results/'cpu'/name/'input.sha256').read_text().split()[0]
        gpu_hash = (results/'gpu'/name/'input.sha256').read_text().split()[0]
        if cpu_hash != gpu_hash:
            raise ValueError(f'CPU/GPU input hashes differ: {name}')
    if len(commits) != 1:
        raise ValueError('Results mix source commits')
    return points


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', type=Path, default=ROOT/'reproduction_results'/'figure2')
    p.add_argument('--output', type=Path, default=ROOT/'reproduction_results'/'figure2'/'runtime.pdf')
    p.add_argument('--matrix', nargs='+', help='Subset for smoke testing only')
    a = p.parse_args()
    points = collect(ROOT/'config'/'reproduction_cases.tsv', a.results, a.matrix)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig, axs = plt.subplots(1,2,figsize=(7.4,3.1),sharey=True)
    for ax, generated, title in zip(axs, (False,True), ('(a) Real matrices','(b) Generated Laplacians')):
        for i,(series,label) in enumerate((('single','One-thread CPU'),('parallel','Selected OpenMP'),('gpu','Selected GPU'))):
            rows = sorted((r for r in points if r['matrix'].startswith('lap2d_') == generated and r['series']==series),key=lambda r:r['n'])
            color = str(.1+.25*i)
            ax.loglog([r['n'] for r in rows],[r['median_ms']/1000 for r in rows],marker=['o','s','^'][i],ls=['-','--','-.'][i] if generated else 'None',color=color,markerfacecolor='none' if i==1 else color,ms=4.5,lw=1.2,label=label)
        ax.set(title=title,xlabel='Unknowns (rows)'); ax.grid(alpha=.18,which='both')
    axs[0].set_ylabel('Median verified solve time (s)'); axs[1].legend(loc='lower right',fontsize=7)
    if a.matrix: fig.suptitle('Smoke test — selected matrices only', fontsize=10)
    fig.tight_layout(pad=.7)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(a.output)
    with a.output.with_suffix('.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['matrix','n','series','runs','median_ms']); w.writeheader(); w.writerows(points)
    print(f'Wrote {a.output} and {a.output.with_suffix(".csv")}: {len(points)} certified medians')

if __name__=='__main__':
    main()

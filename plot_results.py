#!/usr/bin/env python3
"""Summarize CPU/GPU CSVs; keep failed configurations out of performance claims."""
import argparse
import csv
from collections import Counter, defaultdict
import math
from pathlib import Path
import statistics

def load_results(paths, metric="solve_ms", legacy_solver="unspecified", legacy_rhs="unspecified"):
    groups, seen, settings = defaultdict(list), set(), {}
    required = {"matrix", "n", "nnz", "ordering", "backend", "repeat", "solve_ms",
                "iterations", "relative_residual", "status", "correct", "rtol", "atol", "max_iterations"}
    files = sorted({f.resolve() for p in paths for f in
                    (Path(p).rglob("*.csv") if Path(p).is_dir() else [Path(p)])})
    if not files:
        raise ValueError("No input CSVs found")
    for path in files:
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            if required - set(reader.fieldnames or []) or metric not in reader.fieldnames:
                raise ValueError(f"{path}: missing required columns or {metric}; old CSVs support --metric solve_ms")
            for row in reader:
                if None in row or any(v is None for v in row.values()):
                    raise ValueError(f"{path}: malformed CSV row")
                gpu = row["backend"].startswith("gpu")
                if not gpu and not {"threads", "schedule"}.issubset(row):
                    raise ValueError(f"{path}: CPU CSV needs threads and schedule")
                task = tuple(float(row[n]) for n in ("n", "nnz", "rtol", "atol", "max_iterations"))
                if any(not math.isfinite(v) or v < 0 for v in task):
                    raise ValueError(f"{path}: invalid dimensions or settings")
                base = (row["matrix"], row.get("solver") or legacy_solver, row.get("rhs") or legacy_rhs)
                if base[1] not in ("cg", "jacobi_pcg", "jacobi_pcg_refined", "unspecified") or base[2] not in ("ones", "known", "unspecified"):
                    raise ValueError(f"{path}: invalid solver or RHS label")
                if settings.setdefault(base, task) != task:
                    raise ValueError(f"{path}: mismatched dimensions/tolerances/budget for {base}")
                threads, repeat = int(row.get("threads", "1")), int(row["repeat"])
                key = (*base, row["ordering"], row["backend"], row.get("schedule", "none"), threads)
                identity = (*key, repeat)
                if threads < 1 or repeat < 0 or row["ordering"] not in ("original", "reordered"):
                    raise ValueError(f"{path}: invalid configuration")
                if identity in seen:
                    raise ValueError(f"{path}: duplicate configuration/repeat; keep machines/runs separate")
                seen.add(identity)
                if row["correct"] not in ("0", "1"):
                    raise ValueError(f"{path}: invalid correctness flag")
                for name in {"solve_ms", metric}:
                    value = float(row[name])
                    if not math.isfinite(value) or value < 0:
                        raise ValueError(f"{path}: invalid {name}")
                residual = float(row["relative_residual"])
                valid = (row["correct"] == "1" and row["status"] == "converged"
                         and math.isfinite(residual) and residual >= 0)
                if float(row["atol"]) == 0:
                    valid = valid and residual <= float(row["rtol"])
                row["_valid"], row["_metric"] = valid, float(row[metric])
                groups[key].append(row)
    return dict(groups)

def summarize(groups):
    result = {}
    for key, rows in groups.items():
        valid = [r for r in rows if r["_valid"]]
        certified = len(valid) == len(rows)
        timings = [r["_metric"] for r in valid]
        result[key] = {
            "runs": len(rows), "valid_runs": len(valid), "certified": certified,
            "statuses": "; ".join(f"{s}:{n}" for s, n in sorted(Counter(r["status"] for r in rows).items())),
            "median_ms": statistics.median(timings) if certified else None,
            "min_ms": min(timings) if certified else None,
            "max_ms": max(timings) if certified else None,
            "median_iterations": statistics.median(float(r["iterations"]) for r in valid) if certified else None,
            "max_relative_residual": max((float(r["relative_residual"]) for r in valid), default=None)}
    return result

def reordering_comparison(key, groups, summaries, metric="solve_ms"):
    original = (*key[:3], "original", *key[4:])
    if key[3] != "reordered" or original not in summaries:
        return None, None, "unavailable"
    a, b = summaries[original], summaries[key]
    if not a["certified"] or not b["certified"]:
        return None, None, "failed solve"
    savings = a["median_ms"] - b["median_ms"]
    change = 100 * savings / a["median_ms"] if a["median_ms"] else None
    if metric == "accounted_total_ms":
        # One-time costs cannot also be charged on every repeated solve.
        savings = (statistics.median(float(r["verified_solve_ms"]) for r in groups[original]) -
                   statistics.median(float(r["verified_solve_ms"]) for r in groups[key]))
    costs = []
    for row in groups[key]:
        if not row.get("reordering_ms") or not row.get("rhs_permutation_ms"):
            return change, None, "unknown preprocessing cost"
        value = float(row["reordering_ms"]) + float(row["rhs_permutation_ms"])
        if not math.isfinite(value) or value < 0:
            raise ValueError("Invalid preprocessing time")
        costs.append(value)
    if savings <= 0:
        return change, None, "never: reordered solve is not faster"
    return change, max(1, math.ceil(statistics.median(costs) / savings)), "RCM + RHS preprocessing only"

def write_summary(path, groups, summaries, metric):
    fields = ["matrix", "solver", "rhs", "ordering", "backend", "schedule", "threads", "metric",
              "runs", "valid_runs", "certified", "statuses", "median_ms", "min_ms", "max_ms",
              "median_iterations", "max_relative_residual", "rcm_reduction_percent",
              "rcm_break_even_solves", "break_even_scope"]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for key, summary in sorted(summaries.items()):
            change, count, scope = reordering_comparison(key, groups, summaries, metric)
            record = dict(zip(fields[:7], key))
            record.update(summary)
            record.update(metric=metric, rcm_reduction_percent=change,
                          rcm_break_even_solves=count, break_even_scope=scope)
            writer.writerow(record)

def create_plots(groups, summaries, output, metric, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    for index, (solver, rhs) in enumerate(sorted({k[1:3] for k in groups}), 1):
        matrices = sorted({k[0] for k in groups if k[1:3] == (solver, rhs)})
        suffix = f"-{solver}-{rhs}"
        heading = f"{title} | {solver} | RHS: {rhs}"

        def finish(fig, filename):
            fig.tight_layout()
            fig.savefig(output / f"{filename}{suffix}.png", dpi=160)
            plt.close(fig)

        def matching(matrix, kind, ordering="original"):
            return [k for k, s in summaries.items() if k[:3] == (matrix, solver, rhs)
                    and k[3] == ordering and s["certified"]
                    and (k[4].startswith("gpu") if kind == "gpu" else k[4] == kind)]

        pairs = []
        for matrix in matrices:
            cpu, gpu = matching(matrix, "openmp"), matching(matrix, "gpu")
            if cpu and gpu:
                c = min(cpu, key=lambda k: summaries[k]["median_ms"])
                g = min(gpu, key=lambda k: summaries[k]["median_ms"])
                if summaries[g]["median_ms"] > 0:
                    pairs.append((matrix, summaries[c]["median_ms"] / summaries[g]["median_ms"]))
        if pairs:
            fig, ax = plt.subplots(figsize=(10, max(4, len(pairs) * .34)))
            values = [p[1] for p in pairs]
            bars = ax.barh([p[0] for p in pairs], values,
                           color=["#27856a" if v >= 1 else "#cf7a38" for v in values])
            ax.bar_label(bars, labels=[f"{v:.2f}x" for v in values], padding=3)
            ax.axvline(1, color="gray", linestyle="--")
            ax.set_xlim(0, max(values) * 1.18)
            ax.invert_yaxis()
            ax.set(title=heading + f"\nOriginal matrices; median {metric}",
                   xlabel=("GPU-assisted" if solver == "jacobi_pcg_refined" else "GPU") +
                   " speedup vs fastest measured OpenMP configuration")
            finish(fig, "01-cpu-gpu-speedup")

        counts = sorted({k[6] for k in groups if k[1:3] == (solver, rhs)
                         and k[4:6] == ("openmp", "static")})
        scaling, labels = [], []
        for matrix in matrices:
            serial = matching(matrix, "serial")
            if not serial or summaries[serial[0]]["median_ms"] <= 0:
                continue
            baseline = summaries[serial[0]]["median_ms"]
            row = []
            for threads in counts:
                s = summaries.get((matrix, solver, rhs, "original", "openmp", "static", threads), {})
                elapsed = s.get("median_ms")
                row.append(baseline / elapsed if s.get("certified") and elapsed else math.nan)
            if any(math.isfinite(v) for v in row):
                labels.append(matrix)
                scaling.append(row)
        if scaling and counts:
            fig, ax = plt.subplots(figsize=(max(7, len(counts) * 1.6), max(4, len(labels) * .36)))
            data = np.array(scaling)
            maximum = float(np.nanmax(data))
            image = ax.imshow(np.ma.masked_invalid(data), aspect="auto", cmap="YlGnBu", vmin=0)
            ax.set_xticks(range(len(counts)))
            ax.set_xticklabels([str(t) for t in counts])
            ax.set_yticks(range(len(labels)))
            ax.set_yticklabels(labels)
            for i, row in enumerate(scaling):
                for j, value in enumerate(row):
                    ax.text(j, i, f"{value:.2f}x" if math.isfinite(value) else "-", ha="center", va="center",
                            color="white" if math.isfinite(value) and value > maximum * .6 else "black")
            ax.set(title=heading + f"\nStatic OpenMP speedup vs serial ({metric})", xlabel="Threads")
            fig.colorbar(image, ax=ax, label="Speedup; above 1 is faster")
            finish(fig, "02-cpu-thread-scaling")

        changes = []
        for matrix in matrices:
            for kind in ("openmp", "gpu"):
                originals = matching(matrix, kind)
                if not originals:
                    continue
                chosen = min(originals, key=lambda k: summaries[k]["median_ms"])
                reordered = (*chosen[:3], "reordered", *chosen[4:])
                if reordered not in summaries:
                    continue
                change, count, scope = reordering_comparison(reordered, groups, summaries, metric)
                if change is not None:
                    changes.append((matrix + (" / GPU" if kind == "gpu" else " / CPU"), change, count, scope))
        if changes:
            fig, ax = plt.subplots(figsize=(10, max(4, len(changes) * .29)))
            values = [r[1] for r in changes]
            bars = ax.barh([r[0] for r in changes], values,
                           color=["#27856a" if v >= 0 else "#cf7a38" for v in values])
            ax.bar_label(bars, labels=[f"{v:+.1f}%" for v in values], padding=3, fontsize=8)
            limit = max(1, max(abs(v) for v in values)) * 1.25
            ax.set_xlim(-limit, limit)
            ax.axvline(0, color="gray")
            ax.invert_yaxis()
            ax.set(title=heading + f"\nRCM effect; matching backend/settings ({metric})",
                   xlabel="Time reduction (%); positive is faster; " +
                   ("reported setup included" if metric == "accounted_total_ms" else "preprocessing excluded"))
            finish(fig, "03-rcm-effect")
            fig, ax = plt.subplots(figsize=(10, max(4, len(changes) * .32)))
            ax.axis("off")
            table = ax.table(cellText=[[r[0], str(r[2]) if r[2] is not None else
                                       ("Never" if r[3].startswith("never") else "Unknown")] for r in changes],
                             colLabels=["Matrix / backend", "Break-even solves"], loc="center",
                             cellLoc="left", colWidths=[.72, .28])
            table.auto_set_font_size(False)
            table.set_fontsize(9)
            table.scale(1, 1.25)
            ax.set_title(heading + "\nRCM + RHS cost / solve savings; other setup differences excluded", pad=16)
            finish(fig, "04-rcm-break-even")

    comparisons = []
    for key, result in summaries.items():
        if key[1] != "cg" or key[3] != "original" or not result["certified"]:
            continue
        other = (key[0], "jacobi_pcg", *key[2:])
        if key[4].startswith("gpu") and key[4].endswith("_cg"):
            other = (*other[:4], key[4][:-3] + "_jacobi_pcg", *other[5:])
        pcg = summaries.get(other)
        if pcg and pcg["certified"] and pcg["median_ms"] > 0:
            a, b = groups[key][0], groups[other][0]
            if any(float(a[n]) != float(b[n]) for n in ("n", "nnz", "rtol", "atol", "max_iterations")):
                continue
            comparisons.append((f"{key[0]} / {key[4]} {key[5]} {key[6]} / {key[2]}",
                                result["median_ms"] / pcg["median_ms"]))
    if comparisons:
        fig, ax = plt.subplots(figsize=(11, max(4, len(comparisons) * .3)))
        bars = ax.barh([p[0] for p in comparisons], [p[1] for p in comparisons])
        ax.bar_label(bars, labels=[f"{p[1]:.2f}x" for p in comparisons], padding=3)
        ax.axvline(1, color="gray", linestyle="--")
        ax.set_xlim(0, max(p[1] for p in comparisons) * 1.18)
        ax.invert_yaxis()
        ax.set(title=title + f"\nJacobi-PCG vs plain CG ({metric})",
               xlabel="CG time / PCG time; above 1 is faster")
        fig.tight_layout()
        fig.savefig(output / "05-cg-vs-pcg.png", dpi=160)
        plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="+", help="CSV files/directories from ONE CPU/GPU experiment")
    parser.add_argument("--output-dir", default="plots")
    parser.add_argument("--title", default="FEM benchmark")
    parser.add_argument("--metric", choices=("solve_ms", "verified_solve_ms", "accounted_total_ms"), default="solve_ms")
    parser.add_argument("--legacy-solver", choices=("cg", "jacobi_pcg"), default="unspecified")
    parser.add_argument("--legacy-rhs", choices=("ones", "known"), default="unspecified")
    args = parser.parse_args()
    try:
        groups = load_results(args.csv, args.metric, args.legacy_solver, args.legacy_rhs)
        summaries = summarize(groups)
        output = Path(args.output_dir)
        destination = (output / "summary.csv").resolve()
        if any(Path(p).is_dir() and destination.is_relative_to(Path(p).resolve()) for p in args.csv):
            raise ValueError("Choose an output directory outside the input directories")
        output.mkdir(parents=True, exist_ok=True)
        write_summary(output / "summary.csv", groups, summaries, args.metric)
        create_plots(groups, summaries, output, args.metric, args.title)
    except (OSError, ValueError, ImportError, OverflowError) as error:
        parser.exit(1, f"Error: {error}\n")
    total = sum(s["runs"] for s in summaries.values())
    valid = sum(s["valid_runs"] for s in summaries.values())
    failed = sorted({k[0] for k, s in summaries.items() if not s["certified"]})
    print(f"Valid measured solves: {valid}/{total}; matrices with failures: {', '.join(failed) or 'none'}")
    print(f"Wrote summary and plots to {output}; failed configurations are excluded from performance plots")

if __name__ == "__main__":
    main()

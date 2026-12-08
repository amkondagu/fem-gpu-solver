# FEM GPU solver — final campaign

The active implementation uses **only Nitin's optimized RCM** (`src/reordering/rcm_optimized.cpp`). The old source remains for historical reference but is not linked. Standard Jacobi-PCG and the existing CPU/GPU convergence criteria are unchanged. GPU timeline annotations are enabled only in a separate diagnostic executable.

## Three files to look at

- `config/final.env`: common run settings and the small validation/profile subsets.
- `config/final_cases.tsv`: input paths and one selected single-thread/parallel/GPU configuration per matrix.
- `scripts/benchmark/run_final.sh`: the one entry point, run directly on the allocated GPU node.

The existing 16 unique inputs have explicit selections seeded from Emma's previous sweep. `bcsstk12` is deliberately excluded because it duplicated `bcsstk11`; add it only after correcting and hashing its actual input. Five `NEW_MATRIX_*` rows are explicit placeholders. Replace their IDs and paths with the node filenames before running. IDs must match `.mtx` basenames. Relative paths are resolved against `MATRIX_ROOT` (default `matrices`); absolute paths also work. Paths may contain spaces, but the manifest is TAB-separated. New rows with `auto` receive a short tuning pass; fixed rows are not retuned.

## Run on the allocated A100 node

Use the team's working modules (Emma previously used GCC 11.2.0 and CUDA 11.4):

```bash
module load gcc/11.2.0 cuda/11.4
# Inspect/edit only the config and matrix list, then commit them.
bash scripts/benchmark/run_final.sh config/final.env --dry-run
bash scripts/benchmark/run_final.sh config/final.env
```

Run in a persistent terminal/tmux session if you may disconnect. No Python, SLURM submission, or package installation is needed for the run. `run_overnight.sh` is a compatibility entry point to this same campaign; the historical maximal sweep was moved to `scripts/archive/run_overnight.sh`. The optional SLURM wrapper also calls the new entry point, but is not needed on an allocated node.

The dry run checks all paths, duplicate hashes, configuration values and allocated CPU limits, and prints build commands. It never ignores missing placeholder rows. The real run requires a clean committed source/configuration tree and creates a new result directory. Do not change source while it runs. No input files are changed or removed.

## What runs

1. Release CPU/GPU builds, existing correctness tests, and new RCM tests covering stored zeros, empty input and a **100,003-row parallel preprocessing case**.
2. CPU ASAN/UBSAN and one TSAN suite attempt. Only XALT's `libxalt_init.so` is excluded from sanitizer child processes. Both TSAN test programs are attempted and all reports remain recorded. Known runtime startup failures are labeled unavailable; actual reports remain failures.
3. CPU/GPU known-solution checks on one small odd-sized matrix. GPU memcheck/racecheck on warp/subgroup for **one representative real matrix**, bounded to 100 iterations (two CUDA Graph intervals). Reaching that bound is expected, not convergence evidence; sanitizer errors and unexpected solver failures remain failures. Diagnostic commands have explicit time limits.
4. For **auto cases only**: original-order CPU search at available 1/2/4/8/16/32/64 threads plus legacy serial, and warp plus subgroup 2/4/8/16/32, one warmup/three measurements. The existing GPU driver emits both orderings; selection uses only original-order fully passing groups. The fixed GPU block size is 256, broadcast off, grid cap off. Selected settings are written before confirmation. No automatic refinement fallback occurs.
5. **Confirmation: three backends, each original and new-RCM ordering, one warmup/five measurements.** A single selected backend/configuration is held fixed across the two orderings. That is 30 measured solves plus six warmups per matrix. Every measured solution is certified in the original system.
6. The rubric requires thread curves: five measurements at each available thread count on **only two representative Laplacians**, original ordering. CPU scaling is relative to the parallel solver's own one-thread result. Headline single-thread timing may use the faster legacy serial implementation selected for that matrix.
7. Two ordinary warp-baseline comparisons, without profiling, provide the before/after numbers for Nitin's optimization story. They are separate from the main table.
8. **After all measurements:** perf at one/selected CPU threads and Nsight Compute warp/subgroup on two representative inputs; then Nsight Systems/NVTX timelines for the selected GPU paths. Demangled kernel matching fixes the earlier subgroup filter issue. The NVTX executable is built separately; it never supplies headline timings. Missing/failing profilers become explicit evidence gaps, not invented results.

With 16 existing + five new unique inputs, confirmation is **630 measurements + 126 warmups**. Scaling and the two warp comparisons add 70 and 20 measurements respectively on a 64-core allocation. New auto-case tuning is recorded separately. Sanitizer and profiler timings never enter performance tables.

Set `MODE=tune` to select configurations without confirmation/profiling; `MODE=validate` performs the focused validation only. Environment overrides supported in `final.env` include `CASE_MANIFEST`, `MATRIX_ROOT`, `RCM_THREADS`, `SCALING_THREADS`, `SCALING_MATRICES`, `PROFILE_MATRICES`, `SANITIZER_MATRIX` and diagnostic timeouts. For a confirmation rerun, point `CASE_MANIFEST` at a prior run's `selected_cases.tsv`; selections are explicit and no tuning repeats.

Required builds/configuration errors are fatal. Validation reports and individual benchmark failures are logged and remaining work continues. At the end, `complete-with-failures` returns nonzero after attempting the rest; Slurm would label that failed even though results exist. `complete-with-evidence-gaps` means tools were unavailable or profiling failed. Neither status is a clean validation pass.

## Output and analysis

Each unique `results/final/<UTC timestamp>-<commit>/` contains:

```text
metadata.json, methodology.txt, run.env
requested_cases.tsv, selected_cases.tsv
input_hashes.txt, source_hashes.txt, relevant_environment.txt
measurements/       # only the six selected configurations per matrix
scaling/           # separate CPU thread curves
optimization/      # ordinary unprofiled warp baselines
validation/        # correctness and sanitizer evidence
profiling/         # perf, NCU metrics/reports, NSys report and SQLite
logs/, commands.txt, command_status.tsv, failures.tsv
status.txt, summary.txt
```

Run the offline analysis locally after copying the complete run directory. Python/Matplotlib are needed **only here**, not by the GPU-node runner:

```bash
bash tests/runner/test_contracts.sh  # optional CPU-only runner checks
python3 scripts/analysis/summarize_final.py results/final/RUN --plots
python3 scripts/analysis/plot_timeline.py results/final/RUN/profiling/bcsstk18-timeline.sqlite --output results/final/RUN/analysis/bcsstk18-timeline
```

This produces raw combined `measurements.csv`, per-configuration `summary.csv`, `best.csv`, `rcm.csv`, `scaling.csv`, `optimization.csv`, and `coverage.json` under `analysis/`. A group with any failed/missing/duplicate repetition is invalid; the script does not average surviving successes. Figure 1 includes the ideal scaling line; Figure 2 plots the three versions against unknown count; Figure 3 shows actual NVTX phases, host CUDA/synchronization APIs, kernels and transfers from Nsight Systems. Inclusive lanes overlap and are not added into a fake total. Context initialization, I/O and RCM preceding the original solve are outside the default original-solve timeline range. The ordering range also includes resource cleanup at function exit; its profiled duration is not identical to the reusable-data benchmark timer. Use `--ordering application` to view the whole diagnostic process (both orderings).

`verified_solve_ms` is the headline warm/prepared-data metric: CPU allocation/iteration/internal certification plus benchmark verification; GPU reset/iteration/waits/restarts plus final D2H and host verification. Setup/preconditioner, graph capture and RCM are separate; `accounted_total_ms` adds those recorded costs for a first-use estimate, excluding file I/O. RCM_THREADS is a separate preprocessing thread budget (serial below 100000 rows); the headline CPU thread label describes the solve, not an entirely single-threaded RCM preprocessing pipeline. RCM break-even assumes reuse of the same matrix/RHS; new RHSs need permutation. Profiles are diagnostic, not unbiased runtime measurements. Every caption must identify node/hardware/input/measurement count and the timer scope.

## Matrix preservation and provenance

Matrices remain ignored and locally owned. Never use `git clean -fdx`. Before updating a checkout that still tracks matrices, create and verify an external copy:

```bash
bash scripts/data/preserve_matrices.sh /absolute/path/outside/repository/matrix-backup
```

Historical evidence is under `results/archive/`, Nitin's standalone study under `results/nitin-spmv-study/`, and Emma's earlier frozen integrated campaign under `results/final/20261130T184709Z-5fd2042/`. Do not mix their timings into the new campaign.

Original generators remain in `scripts/data/` (NumPy/SciPy needed). Supply each external matrix's original collection URL/download instructions in the report; hashes identify content but do not replace provenance. Inputs requiring `jacobi_pcg_refined` belong to a separate, explicitly named robustness experiment. The fully parallel CPU inner solver is not currently propagated by that refinement wrapper, so do not claim this campaign validates that combination.

## Report checklist

See `docs/final-evidence.md` for the supplied rubric mapped to outputs and remaining human work. There is no GitHub Actions/PR CI in this project; report that honestly. The automated GPU-node campaign is an explicitly invoked release validation, not PR-triggered CI. A teammate must still reproduce from a fresh clone on the target machine and the submitted commit must be tagged.

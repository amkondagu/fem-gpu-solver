# FEM GPU solver

Sparse CG/Jacobi-PCG with serial CPU, persistent OpenMP CPU, GPU-resident CUDA Graph execution, and optional Reverse Cuthill-McKee ordering.

## Integration status

`final-integration` combines Aashrith and Nitin's subgroup SpMV. CPU correctness and laptop scaling checks pass. GPU compilation, full-solver GPU A/B, compute-sanitizer, supported OpenMP TSAN, and A100 profiling remain required. Local WSL GCC TSAN exits before tests with `unexpected memory mapping`; this is not a pass.

## Layout

- `src/cpu/`: serial/parallel PCG, SpMV, benchmark driver.
- `src/gpu/`: GPU PCG, warp/subgroup kernels, standalone SpMV studies.
- `src/io/`, `src/reordering/`, `include/`: reader/CSR, RCM, shared headers.
- `tests/correctness/`: solver, reader/CSR, serial/OpenMP, refinement, RCM tests.
- `scripts/benchmark/`, `scripts/validation/`, `scripts/data/`: active runners, validation, generators, matrix backup.
- `scripts/archive/`: historical SLURM commands with historical paths/methodology.
- `results/archive/`, `results/nitin-spmv-study/`: preserved historical evidence.
- `matrices/`: local inputs, ignored by Git.

## Preserve matrices before updating an old checkout

Older main revisions still track matrices. Updating to a commit that untracks them can remove those files from disk. Make a verified external copy BEFORE updating the A100 checkout. A stash alone does not protect both tracked and ignored inputs.

```bash
git fetch origin
git show origin/final-integration:scripts/data/preserve_matrices.sh > /tmp/fem-preserve-matrices.sh
bash /tmp/fem-preserve-matrices.sh /absolute/path/outside/repo/matrix-backup
# Only after backup verification succeeds:
git switch final-integration
cp -an /absolute/path/outside/repo/matrix-backup/matrices/. matrices/
```

Never run `git clean -fdx`. Inputs, new results, and build products are ignored. Generators remain tracked:

```bash
# NumPy/SciPy required for the original generators.
python3 scripts/data/generate_symmetric_matrices.py --outdir matrices/generated_symmetric_matrices lap2d 256 256
```

Archived A100 metadata has identical hashes for bcsstk11 and bcsstk12. Repair the incorrect input from the team's matrix source before the final sweep. The runner records duplicate hashes as a failed dataset check and retains the raw sweeps; repair duplicates before treating them as distinct report inputs. NIST inputs are not bundled: retain the team's original download provenance alongside the run's input hashes.

## CPU-only preflight now

```bash
bash scripts/validation/run_cpu_checks.sh
```

CPU sanitizer test processes remove only libxalt_init.so from LD_PRELOAD to avoid the observed TACC XALT/sanitizer loader conflict. Other preloads and the benchmark environment remain unchanged; the original preload value is logged. This does not suppress sanitizer reports.

The preflight and overnight run use Bash plus standard Unix tools (awk, sha256sum, nproc); Python is not required. No CUDA or GPU access is needed for the CPU preflight. This builds/tests the CPU implementation, runs known-solution and serial/OpenMP comparisons, exercises available Laplacian inputs, and runs ASAN/UBSAN plus a TSAN attempt. Metadata JSON, plain-text methodology/environment logs, CSVs, and source fingerprints go under `results/validation/cpu-*/`. A known TSAN startup failure is recorded as unavailable, never passed; race reports and other unexpected failures stop the script. Default thread counts are chosen from 1/2/4/8 within the available CPUs; override with `THREADS` if needed.

## CPU build and correctness

```bash
make -j4 cpu test
export OMP_PLACES=cores OMP_PROC_BIND=close
build/run_cpu_benchmarks INPUT.mtx build/cpu.csv --threads 1,2,4,8,16,32,64 --repeats 5 --warmups 1
bash scripts/validation/check_results.sh build/cpu.csv
```

`serial` retains the original solver. `openmp_pcg` uses a persistent parallel region with static CSR scheduling, parallel vector updates/Jacobi, long-double dot reductions, and a scaled norm protecting against overflow/underflow. Both certify the true residual and restart on drift. The parallel solver uses CSR directly; the callback provides independent serial certification. `--static-only` is accepted for CLI compatibility.

Defaults: Jacobi-PCG, RHS ones, rtol=1e-8, atol=0, max iterations=50000, 1 warmup/5 measurements. Options include `--solver cg|jacobi_pcg|jacobi_pcg_refined`, `--rhs ones|known`, `--threads`, `--serial-only`, `--parallel-only`, `--ordering both|original`, `--repeats`, `--warmups`, and `--rtol`. Refinement retains an authoritative extended-precision solution and is a separate robustness method.

## A100 build and kernel selection

```bash
module load gcc cuda
make gpu
build/gpu_cg INPUT.mtx build/warp.csv --spmv warp
build/gpu_cg INPUT.mtx build/subgroup4.csv --spmv subgroup --lanes 4
bash scripts/validation/check_results.sh --reference build/warp.csv build/subgroup4.csv
```

Warp remains the default. Subgroups support lanes 2/4/8/16/32, `--block-threads 128|256|512`, `--broadcast 0|1`, and `--max-blocks N` (0 uncapped). The selected fused SpMV+dot is used in captured and tail iterations. Existing warp SpMV remains the GPU residual-certification operation. Every CSV row records the selected configuration. No unmeasured selection heuristic or full-solver speedup is assumed. Standalone studies: `make -f Makefile.spmv` and `make -f Makefile.optimized`.

## Frozen overnight runner

No GitHub Actions. Submit from the integration repository root:

```bash
sbatch -A YOUR_TACC_ALLOCATION scripts/slurm/overnight.slurm
```

The wrapper uses the existing gpu-a100-small queue, requests 24 hours, resets modules, loads gcc/cuda, and selects thread counts up to the available allocation. It launches `bash scripts/benchmark/run_overnight.sh`. These module names match the historical job; live site defaults and GPU compilation cannot be confirmed from a CPU-only local machine. Direct runner invocations require modules to be loaded by the caller. Load site GCC/CUDA and compute-sanitizer. Nsight Compute, perf, and a supported OpenMP TSAN toolchain provide additional report evidence when available. No SSH account, scheduler partition or allocation is hard-coded.

```bash
# Source must be committed and clean. The SLURM wrapper loads gcc/cuda; no Python module is needed.
bash scripts/benchmark/run_overnight.sh --dry-run
bash scripts/benchmark/run_overnight.sh --validate-only
# Single unattended run: GPU checks happen first, then the performance sweep.
bash scripts/benchmark/run_overnight.sh
```

Environment settings: `MATRIX_DIR` (defaults to matrices, recursively searched), `OUT` (must not exist), `THREADS`, `REPEATS`, `WARMUPS`, `RTOL`, `MAX_ITERATIONS`, `CUDA_VISIBLE_DEVICES`, `TSAN_CXX`. Defaults encode the planned final methodology. TSAN defaults to g++; set TSAN_CXX for another installed compiler. A missing compiler or the known unexpected-memory-mapping startup failure is recorded as unavailable and the run continues. Other TSAN failures, including race reports, stop the run. Obtain missing race evidence on a supported environment before claiming full validation. Clang/libomp with Archer annotations may be needed; record `OMP_TOOL_LIBRARIES` if used. Do not blanket-suppress races.

The overnight runner records validation failures (including actual TSAN reports), sanitizer findings, duplicate/missing inputs, A/B differences and individual benchmark failures, then continues with the remaining available cases. It runs perf/Nsight only after the sweeps. Required CPU/GPU build failures, invalid configuration, or inability to create output remain fatal. The CPU-only preflight still stops on a sanitizer report so it cannot falsely claim a pass.

Each attempted command has an exit code in command_status.tsv; failures are listed in failures.tsv and summary.txt. A run with unresolved check/case failures ends as complete-with-failures and returns a nonzero exit code only after all remaining sweeps and profiling have been attempted. Thus Slurm may mark the job FAILED even though it collected the sweep data; inspect summary.txt. Optional profiling failures or unavailable TSAN produce complete-with-evidence-gaps if there are no other failures. Failed or duplicate-input results are retained as diagnostic data, not automatically accepted as valid report measurements. No manual GPU smoke-test session is required. The sequence is:

1. Dataset uniqueness/hash checks and machine/compiler/environment recording.
2. CPU unit/correctness tests, CPU/GPU known-solution smoke tests, every subgroup width/block size/broadcast setting with a capped grid-stride loop.
3. GPU memcheck/racecheck and separately built CPU ThreadSanitizer.
4. Full-solver A/B on bcsstk17/18, s1rmq4m1, s2rmt3m1, and lap2d 256/512/768. On allocations below 32 requested threads the historical CPU driver uses its serial-only reference to avoid its hard-coded 4/16/32-thread cases. CPU before-code is reviewed Aashrith merge 6434e9f; GPU reference is the retained warp path. Same machine/settings/repetitions.
5. Serial/OpenMP scaling and warp/all five subgroup widths on the explicit SPD performance set, original and RCM, 1 warmup/5 measurements.
6. Check each output CSV, then run CPU perf thread experiments and Nsight Compute fused warp/subgroup profiles. Perf uses one parallel case, original ordering and ten measured solves; counters still include process setup and verification.
7. Final hash and frozen-source checks, plus the combined failure summary.

Each run writes `results/final/<timestamp>-<sha>/`: metadata, methodology.txt, hashes, exact commands, stdout/stderr, validation status, profiles, sanitizer output and raw CSV. `status.txt=complete` identifies a completed run. Failed and validation-only runs must not be presented as final data. Report medians and retain all repetitions; label machine/input/run count/units.

Difficult SPD cases (nos7, s3rmq4m1, s3rmt3m1, s3rmt3m3, s3dkq4m2, s3dkt3m2) belong to a separate refinement/robustness study. bcsstm27 is outside the SPD performance set. Failed/inapplicable and duplicate-input cases must not enter speedup means.

## Timing definitions and report

CPU solve_ms includes solver allocation, iterations and internal serial certification; preconditioner setup and extra benchmark original-system verification are separate. GPU solve_ms includes reset, GPU iterations, synchronization and GPU residual restarts; allocation/H2D, graph capture, final D2H and host verification are separate. Use verified_solve_ms and accounted_total_ms for verified/end-to-end comparisons, stating setup/RCM reuse assumptions. Existing timing boundaries are retained.

GPU setup still aggregates several phases: do not label it H2D-only or claim measured waiting/overlap without additional profiling. The report's phase breakdown, architecture diagram, proposal success criterion, four-role team evidence, and fresh-clone reproduction remain required. Historical walkthrough/proposal and archived scripts describe earlier versions; use this README and the active runner for integration.

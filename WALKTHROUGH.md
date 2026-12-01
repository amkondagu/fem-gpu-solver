# Walk through your part of the FEM project

Your additions are **solver.cpp**, **benchmark.cpp**, **plot_results.py**, and this
guide. The team supplies the reader, SpMV kernels, RCM implementation and GPU
solver. The current integration also updates the CPU/GPU drivers so they agree
on solver selection, residual verification and timing labels.

## 1. What each file does

| File | Your responsibility |
| --- | --- |
| `solver.cpp` | Solve `A*x=b` with CG or Jacobi-PCG and check convergence |
| `benchmark.cpp` | Run supplied serial/OpenMP operations, time solves, compare original/reordered systems, write CSV |
| `plot_results.py` | Read that CSV and plot runtime, serial speedup and reordering effects |

The flow is:

```text
Team supplies matrix + SpMV operations
                ↓
benchmark.cpp calls solver.cpp
                ↓
CG produces x and a convergence status
                ↓
benchmark checks the original system and writes CSV
                ↓
plot_results.py makes comparison charts
```

Emma supplies the validated matrix/CSR input; Aneesh supplies serial/OpenMP SpMV;
Nitin supplies the reordered matrix and permutation. Those operations are inputs
to your code. This follows the responsibility screenshot, whose assignments
differ from the older proposal.

## 2. Run the tiny teaching example first

From Terminal:

```sh
cd "$HOME/Downloads/FEM Solver Project/fem-gpu-solver"
c++ -std=c++17 -O2 -Iinclude -DFEM_DEMO benchmark.cpp -o /tmp/fem_demo
/tmp/fem_demo /tmp/fem_demo.csv
python3 plot_results.py /tmp/fem_demo.csv --output-dir /tmp/fem_plots
```

Plotting needs Matplotlib in the Python environment you use; if needed, install it
there with `python3 -m pip install matplotlib`. C++ execution does not need Python.
These commands keep the executable, CSV and plots in `/tmp`, outside the project.

The demo solves:

```text
A = [4 1]    b = [1]
    [1 3]        [2]

x = [1/11] ≈ [0.0909091]
    [7/11]   [0.636364 ]
```

You should see convergence in two iterations and a very small relative residual.
The demo's multiply callback is a fixed two-by-two formula under `#ifdef
FEM_DEMO`; it is a teaching fixture, not Aneesh's general CSR SpMV implementation.
It benchmarks only this serial example. Real matrices and OpenMP configurations
enter through the integration function described below.

**Check:** Multiply the reported `x` by `A`. Do you recover `b`?

## 3. Understand the shared matrix and the callback

Open the existing `read_mtx.h`. The shared `CSR` has `numRows`, `numCols`,
`rowIdx`, `colIdx` and `vals`. For the example:

```text
rowIdx = [0, 2, 4]
colIdx = [0, 1, 0, 1]
vals   = [4, 1, 1, 3]
```

The solver does not walk those arrays to implement SpMV. Instead, `Spmv` is a
function taking `(matrix, input_vector, output_vector)` and overwriting the
output with `A*input`. A callback lets the solver use a serial or OpenMP function
without containing either implementation.

The team must supply a structurally valid, symmetric positive-definite (SPD)
matrix. The solver checks dimensions, vectors and options, but does not implement
Emma's CSR validator or prove symmetry/positive definiteness.

**Check:** What changes in CG when the multiply callback changes from serial to
OpenMP? Which mathematical operations should remain the same?

## 4. Read the CG loop in solver.cpp

Start with `CgOptions`, `CgResult`, then `jacobi_pcg`. Ignore the norm
helper on your first pass. `x` is the current guess; `r=b-A*x` is the residual;
`p` is the search direction. With a zero initial guess, `r=p=b`.

Each textbook iteration is:

```text
Ap    = A*p
alpha = (r dot r) / (p dot Ap)
x     = x + alpha*p
r_new = r - alpha*Ap
beta  = (r_new dot r_new) / (r dot r)
p     = r_new + beta*p
```

For the first example step:

```text
r = p = [1, 2]
Ap = [6, 7]
alpha = 5/20 = 1/4
x = [1/4, 1/2]
r_new = [-1/2, 1/4]
beta = 1/16
```

The second step reaches `[1/11,7/11]` in exact arithmetic for plain CG.
`conjugate_gradient` uses the same iteration loop with identity preconditioning.
The default `jacobi_pcg` instead uses `z[i]=r[i]/A[i,i]`, starts with `p=z`,
and replaces each `r dot r` by `r dot z`. Its search direction is
`p=z_new+beta*p`. A positive diagonal is required, but does not prove SPD.
Norms are scaled and dot products accumulate in long double on the CPU.

**Check:** Which callback call computes `Ap`, and which loop updates `x`?

## 5. Understand convergence and failure

Success means `||b-A*x|| <= max(atol, rtol*||b||)`. CG updates a recursive
residual during iteration, but recomputes `b-A*x` before claiming convergence.
For parallel solves, the benchmark supplies the team's serial operation as the
verification callback. If no separate verifier is passed, the solver reuses its
multiply callback.

If recursive and recomputed residuals disagree, CG restarts from the recomputed
residual within the same iteration budget. Status strings distinguish
`converged`, `max_iterations`, `nonpositive_curvature`, and `numerical_failure`.
Invalid dimensions/options throw an exception. Nonpositive curvature can reveal
a matrix unsuitable for CG, but its absence does not prove the matrix is SPD.

**Check:** Why is a small recursively updated residual insufficient by itself?

## 6. Read the benchmark and teammate integration

`benchmark.cpp` includes `solver.cpp` directly so your contribution needs no extra
header. Compile `benchmark.cpp` once; do not also link a separate `solver.cpp`
object. If a team driver includes `benchmark.cpp`, compile that driver rather
than also compiling either included file separately.

`run_benchmark` receives the original CSR matrix, RHS, serial callback, additional
`BackendCase` configurations, output CSV path, and `BenchmarkOptions`. It always
runs a serial baseline. Each additional case contains a name, schedule label,
thread count and multiply callback. The supplied callback must actually configure
the corresponding OpenMP schedule/thread count; the labels do not configure it.

Here is the integration shape inside the team's driver, once `A`, `b`,
`serial_callback` and `omp_static_4_callback` have been supplied by teammates:

```cpp
fem::BenchmarkOptions options;
options.repeats = 5;
options.warmups = 1;
std::vector<fem::BackendCase> cases{
    {"openmp", "static", 4, omp_static_4_callback}
};
bool correct = fem::run_benchmark(
    "matrix_name", A, b, serial_callback, cases, "/tmp/results.csv", options);
```

The names in that example represent supplied inputs; they are not missing
implementations to add to these three files. Add more configured callbacks to
study other schedules or thread counts. The existing reader prototype has its
own demo `main`; use the team's library-ready reader/driver when integrating.

Warmups are excluded, and every timed solve starts from zero. `solve_ms` covers
the CG call, including allocation and residual certification. Restoring a
reordered solution and its extra original-system check happen after the timer.
Only the supplied SpMV may be parallel; CG vector operations are serial.

**Check:** Does setting a case's thread label to 4 actually create four threads?

## 7. Compare a reordered system without implementing RCM

Pass the already reordered matrix as `&B`, the zero-based `new_to_old`
permutation, and the measured external generation-plus-CSR-application cost as
the last arguments to `run_benchmark`. Unknown cost is represented by `-1` and
written as an empty field. The benchmark additionally times RHS permutation.

The convention is `p[new_index]=old_index`:

```text
B = P*A*P^T
b_new[i] = b[p[i]]
x_old[p[i]] = x_new[i]
```

For `p=[1,0]`, `B=[[3,1],[1,4]]` and `b_new=[2,1]`. The reordered answer is
`[7/11,1/11]`; restoring its indices recovers the original answer. Your benchmark
validates permutation indices and checks the restored solution against the
original system. Nitin remains responsible for constructing and validating `B`.

**Check:** Why must the RHS and solution be mapped along with the matrix?

## 8. Read the CSV and plots

The CSV records matrix/configuration identity, repeated `solve_ms`, iterations,
relative residual, status, correctness, supplied reordering cost, measured RHS
permutation cost, and stopping settings. `run_benchmark` returns false if a
warmup or measured solve fails. Failed measured rows remain in the CSV.

`plot_results.py` reads CPU and GPU CSVs together. It writes one summary CSV,
including failures, and focused plots for CPU/GPU speedup, static CPU thread
scaling, RCM effects and RCM break-even. A CG-versus-PCG plot is produced when
matching data for both methods exists. A configuration with any failed measured
repeat is excluded from performance plots. Dimensions, tolerances, iteration
limits, solver and RHS must match; duplicate repeats are rejected. Keep separate
machines and independent experiments in separate input directories.

CPU/GPU speedup uses the fastest passing OpenMP configuration measured for that
matrix. The RCM comparison keeps that CPU configuration fixed between original
and reordered systems. RCM break-even is `ceil((RCM+RHS setup)/per-solve saving)`,
with a minimum of one solve. It is marked Never if reordered execution is not
faster, and Unknown if setup costs are missing. This RCM-only estimate excludes
differences in Jacobi/GPU/graph setup and is not a claim of full application payback.

New CSVs distinguish the following timings:

- `solve_ms`: the solver's existing timer. CPU includes internal residual checks;
  GPU includes its device convergence checks and excludes host download/checking.
- `verification_ms`: restoring the solution and checking the original system.
- `verified_solve_ms`: solver + output download (GPU only) + original-system check.
  Use this for a host-verified CPU/GPU comparison.
- `preconditioner_setup_ms` (CPU), `gpu_setup_ms` and `graph_setup_ms` (GPU):
  separately measured setup. Graph construction is outside the GPU solve timer.
- `accounted_total_ms`: verified solve + reported one-time setup + RCM/RHS costs.
  This is a sum of measured phases, excluding file input, warmups, CSV output,
  deallocation and CUDA-context initialization; it is not complete wall-clock time.

Both drivers return exit code 2 for failed warmups/measured solves and preserve
failed measured rows. GPU reordered solutions are checked against the original
matrix and RHS after restoring their original indices. `--rhs known` forms
`b=A*x_known` using a nonuniform vector, making permutation checks more useful
than an all-ones RHS alone. It certifies the residual, not forward solution error.

## 9. Build and test on LS6

Build CPU code with the same optimization flags used for the measurements:

```bash
module load gcc/11.2.0
mkdir -p build
g++ -O3 -std=c++20 -fopenmp -Iinclude run_cpu_benchmarks.cpp read_mtx.cpp src/spmv.cpp src/rcm.cpp -o build/run_cpu_benchmarks
module load cuda/12.2
make -f Makefile.gpu_cg
```

Run GPU commands inside an allocated GPU job. Both drivers accept `--solver cg`
or `--solver jacobi_pcg`, `--max-iterations N`, `--repeats N`, `--warmups N`,
`--rtol R`, and `--rhs ones|known`. CPU also accepts `--serial-only` for a short
correctness test, and `--static-only` to compare serial with static OpenMP at
4, 16 and 32 threads without the dynamic/guided scheduling cases.
Defaults remain PCG, 50,000 iterations, tolerance 1e-8,
five measured repeats, one warmup, and the all-ones RHS.

```bash
mkdir -p results/validation/cpu results/validation/gpu
./build/run_cpu_benchmarks INPUT.mtx results/validation/cpu/test.csv --rhs known --repeats 1 --warmups 0
./gpu_cg INPUT.mtx results/validation/gpu/test.csv --rhs known --repeats 1 --warmups 0
module load python3/3.9.7
python3 plot_results.py results/validation/cpu results/validation/gpu --metric verified_solve_ms --output-dir plots/validation --title 'LS6 validation'
```

Use separate directories for CG and PCG, and distinct matrix filenames within
each directory. Pass both sets to the plotter for a preconditioning comparison.
Historical CSVs lack the new timing fields: use `--metric solve_ms` and supply
`--legacy-solver jacobi_pcg --legacy-rhs ones` only if their provenance confirms
those settings. Never invent missing verified/setup timings for old CSVs.

Record the commit/diff, build command, `lscpu`, GPU name from `nvidia-smi`, module
versions, and thread placement (`OMP_PLACES`/`OMP_PROC_BIND`) for final runs.
Both drivers print basic hardware/compiler information. NCU/NSys profiling is
separate evidence and does not replace ordinary timings or correctness checks.

## 10. Refinement for ill-conditioned SPD systems

`--solver jacobi_pcg_refined` is a separate numerical method. It keeps the
accumulated solution and computes a compensated residual in host `long double`,
then solves normalized correction equations with ordinary FP64 Jacobi-PCG.
The inner correction target is 1e-2; the final original-system target remains
the requested `rtol`/`atol`. The total inner iterations share one budget rather
than restarting the budget at every correction. Difficult cases may need an
explicit larger budget, for example `--max-iterations 100000`.

The idea is to solve `A*correction = b-A*x`, then add the correction to `x`.
Repeating a moderately accurate correction solve can reach a much tighter final
residual when the residual and accumulated answer retain enough precision.
The final answer still has to pass the original convergence check. Merely
increasing the FP64 iteration limit does not recover digits already lost when
storing the answer. Conversely, extra precision does not remove the need for
enough iterations on a difficult matrix.

The authoritative result is `CgResult::x_extended` in this mode. `x` is a rounded
FP64 approximation retained for compatibility; rounding can lose the requested
accuracy. Verification restores the extended solution to original ordering
before checking the original matrix and RHS. `solution_precision`,
`refinement_steps`, and `residual_precision` record this distinction in the CSV.
This mode requires a platform where `long double` has more precision than
`double`; it rejects platforms where those formats are identical.

On GPU this mode is **host-assisted refinement**: the matrix remains on GPU for
FP64 correction solves, but host extended-precision residuals and accumulation
are part of the algorithm. Correction RHS uploads and host work are included in
`solve_ms`; correction downloads are counted in `solution_download_ms` and in
`verified_solve_ms`. It must be reported separately from the GPU-resident FP64
CG/PCG modes. Its graph setup remains a separately reported one-time cost.

`precision_limit` means the extended outer refinement stopped without meeting
the original target. Nonpositive curvature is still a failure: refinement does
not make a non-SPD input suitable for CG. In particular, the catalogued
non-SPD matrix [`bcsstm27`](https://sparse.tamu.edu/HB/bcsstm27) remains an expected rejection.

Keep new refinement results in a separate folder from the original FP64
benchmarks. The old measurements remain evidence of the original algorithms;
they are not rewritten as successful refined solves.

For a quick correctness check on an allocated LS6 A100 node:

```bash
mkdir -p results/refinement-check
./build/run_cpu_benchmarks matrices/NIST_matrices/nos7.mtx results/refinement-check/cpu.csv --solver jacobi_pcg_refined --max-iterations 100000 --serial-only --repeats 1 --warmups 0
./gpu_cg matrices/NIST_matrices/nos7.mtx results/refinement-check/gpu.csv --solver jacobi_pcg_refined --max-iterations 100000 --repeats 1 --warmups 0
```

These commands check both original and reordered systems. One repeat is a
correctness check; use warmups and repeated measurements for performance claims.

For prior art on the general extra-precision refinement idea, see
[LAPACK's extended refinement routine](https://netlib.org/lapack/explore-html/dc/df6/group__la__gerfsx__extended_ga12f55de49a83bdc9ba9a57a1acfa0203.html).
Our correction equations use the team's PCG operations; this code does not call
LAPACK's LU-based routine or compute its forward-error bounds.

## 11. Validated LS6 results, November 28

The six previously failing SPD cases now pass on both serial CPU and A100 GPU,
before and after RCM, using `jacobi_pcg_refined` at `rtol=1e-8`, `atol=0`,
an all-ones RHS, and a total budget of 100,000 iterations.
The native FP64 GPU control still fails all twelve orderings at the same budget.
The table shows the largest final relative residual across the two orderings:

| Matrix | GPU FP64 PCG, 100k | GPU refined, 100k | CPU refined, 100k |
| --- | ---: | ---: | ---: |
| nos7 | 2.45e-08 | 3.69e-09 | 3.8e-09 |
| s3rmq4m1 | 1.91e-06 | 9.11e-09 | 8.79e-09 |
| s3rmt3m1 | 2.62e-06 | 8.61e-09 | 7.67e-09 |
| s3rmt3m3 | 2.67e-06 | 8.99e-09 | 9.29e-09 |
| s3dkq4m2 | 0.000119 | 9.7e-09 | 9.81e-09 |
| s3dkt3m2 | 0.000327 | 9.85e-09 | 9.77e-09 |

`bcsstk11` also passes as a regression control. Across both backends this gives
28 converged rows and four expected `bcsstm27` nonpositive-curvature rejections.
Repeated-solve/iteration-limit checks and all 12 serial/OpenMP integration
checks passed. The two largest cases need more than the old 50,000-iteration
budget, and the same-budget FP64 controls show that more iterations alone did
not resolve these failures.

The new evidence is in `results/ls6-a100-refinement-2026-11-28/`: `cpu.csv`,
`gpu.csv`, and `metadata.json`. These are single-repeat correctness checks;
their timings are not a performance study. The metadata records builds, source
and input hashes, precision, settings, and the same-budget FP64 control.
The earlier performance CSVs and plots remain unchanged in
`results/ls6-a100-2026-11-28/`.

## 12. Nitin's optimized kernels and the November 30 tests

The new integration connects Nitin's `spmv_optimized.cu/.cuh` to the existing
GPU solver. His kernel implementation is unchanged. `--spmv warp` selects the
original baseline; `--spmv optimized` selects his configurable implementation.
The choice applies to graph-captured iterations, short final iteration batches,
and device residual recomputation. Both paths still use the same convergence
rules and certify the answer against the original system.

The data flow is:

1. Read the matrix and create CSR; construct the RHS and RCM permutation.
2. Choose CPU serial/OpenMP or GPU baseline/optimized SpMV inside CG/PCG.
3. Solve the original and reordered systems, restore the answer's ordering,
   and check the original-system residual.
4. Save times, iterations, residuals, status and kernel configuration to CSV.
5. Aggregate repeated timings and create plots. Correctness-only runs and
   profiler timings are kept separate from repeated performance measurements.

For example, on an allocated A100 node, compare the same matrix and solver:

```bash
make -f Makefile.gpu_cg
mkdir -p results/my-check
./gpu_cg matrices/NIST_matrices/bcsstk13.mtx results/my-check/warp.csv --spmv warp --rhs ones --repeats 5 --warmups 20
./gpu_cg matrices/NIST_matrices/bcsstk13.mtx results/my-check/optimized.csv --spmv optimized --lanes 16 --block-threads 512 --broadcast 0 --max-blocks 0 --rhs ones --repeats 5 --warmups 20
```

Those optimized parameters came from a separate kernel sweep for this input;
they are not a universal best configuration. `benchmark_optimized` tests the
kernel alone; `gpu_cg` measures the complete solver. `benchmark.cpp` produces
the CPU solver CSV through `run_cpu_benchmarks.cpp`.

The new evidence is in `results/ls6-a100-integration-2026-11-30/`:

- Start with `METHODS.md`: what changed, exactly what was tested, results,
  limitations, and reproduction commands.
- `data/performance_summary.csv`: matched native-PCG solve comparisons,
  iterations, repeat ranges and RCM costs. `cpu.csv` and `gpu.csv` retain all
  repeated measurements, including separately labelled refined examples.
- `figures/01-required-cpu-scaling.png`, `02-required-runtime-vs-size.png`, and
  `03-required-gpu-timeline.png`: CPU scaling, problem-size scaling, and traced
  GPU/host phases. Figures 04-06 explain optimization and bottlenecks.
- `raw-evidence.zip` holds the phase records, sanitizer logs, and profiler
  reports for the report appendix. The small test fixtures are generated by
  the validation runner instead of being stored in Git.

To regenerate the saved tables and plots without rerunning the benchmarks:

```bash
python3 scripts/summarize_validation.py results/ls6-a100-integration-2026-11-30
```

The script reads the evidence archive automatically.

Use the final confirmed comparisons in `METHODS.md`: the initial GPU baseline
showed timing drift, so the final native comparisons use longer warmups and
two blocks with reversed backend order. The tiny real matrices show GPU
overhead. In the confirmed November 30 measurements, bcsstk17, bcsstk18 and
s1rmq4m1 improve by about 3-16%; bcsstk13 is approximately neutral/slightly
slower. The four generated Laplacians improve by 1.26-3.36x. CPU
SpMV accelerates with threads, but other solver operations limit overall
scaling. Reordering benefits depend on the matrix and its one-time cost.

To reproduce the complete campaign after allocating an LS6 A100 node:

```bash
module load gcc/11.2.0 cuda/12.2 python3/3.9.7 llvm/18.1.7
python3 scripts/fetch_inputs.py --generated
bash scripts/validate_ls6.sh all results/validation
python3 scripts/summarize_validation.py results/validation
```

The runner also checks the supplied nonsymmetric collection as standalone
SpMV tests; those inputs are excluded from the SPD solver experiments.
The runner checks clean builds, correctness and failure cases, CPU/GPU
sanitizers, repeated timings, and CPU/NCU/NSys profiling. It can also run one
named phase; see `tests/run_validation.py --help`. Use an allocated compute
node, not an LS6 login node. A final committed/tagged fresh-clone check still
belongs in the submission workflow after these changes are committed.

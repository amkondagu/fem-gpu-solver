# Validation and measurement method

LS6 c301-001 | AMD EPYC 7763 + one A100-PCIE-40GB

## Method paragraph for the report
We integrated Nitin's configurable SpMV and fused SpMV-dot kernels into Aashrith's CG/Jacobi-PCG solver, retaining the original warp kernel as the baseline. We checked correctness before performance: standalone kernels against a CPU reference, and complete solves against the original matrix and RHS after undoing RCM. We tested 22 real Matrix Market inputs and four generated Laplacians, both before and after RCM. Native PCG used rtol=1e-8 and a 50000-iteration budget; six difficult SPD cases used explicitly labelled host-assisted refinement with a 150000-iteration budget. We compared serial/OpenMP CPU and baseline/optimized GPU executions on the same LS6 node and reported repeated-run medians. Native GPU comparisons were confirmed with longer warmups and reversed backend order. Setup and reordering were recorded separately. ThreadSanitizer/Archer, AddressSanitizer/UBSan and CUDA Compute Sanitizer checked the tested execution paths; Nsight Compute, Nsight Systems and a targeted CPU timing experiment supplied diagnostic evidence, separate from ordinary benchmark timings.

## What changed
- Nitin supplied configurable SpMV and fused SpMV-dot kernels plus a parameter benchmark.
- Aashrith integrated those kernels into the CUDA-Graph CG/PCG solver behind --spmv optimized.
- The original --spmv warp path remains available as a controlled baseline.
- Added single-kernel checks for profilers, regression/edge tests, sanitizer commands, CPU phase measurements and NVTX trace ranges.
- Existing matrix reader, CPU SpMV and RCM implementations are reused.
- Nitin's kernel implementation files spmv_optimized.cu/.cuh are unchanged from gpu-optimization commit a1f1e3a4165815968f82cec5bd27e142a40ddf53. The benchmark gains a selected-kernel profiler interface.
- Fixed shell wrappers so failed solves produce a failing exit status instead of being hidden by tee or a later successful command.

## Inputs and correctness
- Collection: 22 real NIST Matrix Market cases (the supplied 20 plus bcsstk01/02), and Laplacians of side length 128, 256, 512 and 768 from the teammate-provided generator.
- The collection has 25 SPD solve cases and bcsstm27, which must be rejected for nonpositive curvature.
- Six refined cases: nos7, s3rmq4m1, s3rmt3m1, s3rmt3m3, s3dkq4m2 and s3dkt3m2. Refined and native data are separate methods, not interchangeable speed comparisons.
- Standalone kernels: all 60 parameter combinations on every collection input, plus square, skewed-degree and rectangular fixtures with empty rows. Fused dots require square matrices.
- Additional standalone-only coverage: the ten teammate-provided nonsymmetric matrices. These are not CG solve cases and are not included in the 26-input solver collection.
- Solver regressions: known solutions, CG/PCG/refinement, both kernel paths/orderings, zero RHS, iteration caps 0/1/7/51, invalid parameters, nonfinite inputs and indefinite rejection.
- Separate analytic ill-conditioned 2x2 fixture checks the authoritative extended solution and demonstrates that rounding it to FP64 can lose the requested accuracy.

## Sanitizer evidence
- CPU API test: AddressSanitizer plus UndefinedBehaviorSanitizer.
- OpenMP native and refined solves: Clang ThreadSanitizer with Archer enabled, including serial, static, dynamic and guided paths. A separate intentionally racy positive control must be detected.
- CUDA memcheck and racecheck: baseline and optimized fused kernels, extreme lane/block settings, capped grid-stride processing, and both full-solver kernel paths on small fixtures.
- A passed negative test means the expected error was detected; it does not mean that input was solved.

## Ordinary performance measurements
- CPU: optimized build; serial and static OpenMP at 4, 16 and 32 threads; one warmup and five measured runs.
- OpenMP parallelizes the supplied SpMV; vector operations, reductions and true-residual checks remain serial. GPU speedups are against this tested CPU solver, not a fully parallel CPU CG implementation.
- Initial GPU native measurements used two warmups and five measured runs. Several baseline series drifted downward partway through; these initial rows are retained in the bench/coverage manifests but superseded for final native comparisons.
- Confirmed GPU native: 20 warmups per ordering (1000 for the tiny bcsstk01/02), five measured runs in each of two blocks; warp then optimized in block 0, optimized then warp in block 1. Final summaries use all 10 repeats per backend/ordering.
- Refined examples: one warmup and five measured runs. CPU and GPU share rtol=1e-8, atol=0, RHS=ones and total budget 150000.
- Native PCG budget is 50000. Report medians and retain all repeats and per-block results.
- verified_solve_ms includes solving, GPU result download and the original-system check; one-time setup, input loading and CUDA context initialization are separate.
- Kernel-only sweep: 60 parameter combinations, three warmups and 21 measured CUDA-event runs per configuration; selected fused configuration is retested.
- Kernel-only timings exclude host transfers and initialization. Offline tuning is not part of solve time.
- The fused microbenchmark event region includes the per-launch dot-buffer zeroing. NCU isolates the kernel itself. A configuration selected by this sweep is not guaranteed to minimize complete-solver time.
- Eight core native cases use a separately selected fused-kernel configuration. bcsstk01/02 and refined comparisons use fixed lanes=8, threads=128, broadcast=1, max_blocks=0.
- Performance coverage is 12 inputs (10 native and two refined), both orderings. Other collection cases are correctness checks, not repeated performance claims.
- The two refined timing examples were not counterbalanced and are exploratory; final before/after performance figures use only the confirmed native comparisons.
- OpenMP affinity: OMP_PLACES=cores and OMP_PROC_BIND=close; one GPU selected by CUDA_VISIBLE_DEVICES=0. Clocks were not fixed. Two native GPU blocks reverse backend order; this is counterbalancing, not randomized trials or a guarantee against all drift.
- Sanitizer/profiler timings are diagnostic and are not mixed with ordinary benchmark measurements.

## Accuracy and limitations
- A measured solve passes only after certification against the original matrix and RHS, including restoring the permutation.
- Refined mode retains host long-double x and residuals; FP64 corrections execute on the selected backend. It is host-assisted on GPU.
- bcsstm27 is an expected CG rejection, not a successful solve.
- Failure/zero-budget tests pass when they reject or stop correctly; that does not mean their requested solve converged.
- RCM leaves the mathematical system unchanged, but floating-point accumulation can change iterations. The summary retains reordered iterations. Its reuse break-even estimate assumes the same matrix/RHS and amortizes the measured one-time RCM plus RHS permutation; a new RHS needs a new permutation.

## Profiling method
- CPU phase experiment: one warmup and three runs at 1/4/16/32 threads; measure the supplied SpMV callback and the remaining solver wall time. Other time includes vectors, reductions and serial true-residual checks.
- Amdahl prediction uses the measured serial non-SpMV fraction. The effective fraction inferred from measured 32-thread speedup also includes parallel overhead; it is not a direct measurement of inherently serial instructions.
- perf stat counts cycles, instructions, cache references and misses for a serial bcsstk17 process; its scope includes reading/reordering/warmup/verification. Counters were multiplexed, so do not present them as isolated SpMV counts.
- Nsight Compute: full metric set for baseline/optimized fused SpMV-dot on bcsstk13, bcsstk17 and the largest Laplacian. Keep cache-flushed and warmed/no-flush captures separate. Warm mode skips one correctness launch and three warmups; clocks are unlocked.
- Nsight Systems: baseline/optimized bcsstk13/17, one run and no warmup, tracing CUDA graph nodes and NVTX phase ranges. Figure 3 excludes context initialization and stops after the first original-order solve. The raw trace includes reordered solves too.
- Timeline lanes overlap. Host D2H/sync API durations include waiting and API/profiler overhead; do not add them to GPU kernel time or label them pure idle time.

## Recorded checks
| Phase | Passed / recorded | State |
| --- | ---: | --- |
| bench | 38/38 | complete |
| clean-build | 11/11 | complete |
| confirm | 40/40 | complete |
| contracts | 3/3 | complete |
| coverage | 80/80 | complete |
| cpu-coverage | 26/26 | complete |
| kernel-general | 10/10 | complete |
| profile | 23/23 | complete |
| profile-hot | 12/12 | complete |
| sanitize | 17/17 | complete |
| smoke | 59/59 | complete |

The phase JSON files contain exact commands, inputs and hashes, compiler versions, hardware, environment, exit codes and checked solver rows.
For the saved November 30 campaign, raw-evidence.zip contains those phase JSON files, sanitizer logs and NCU/NSys reports. This summary command reads the archive automatically; newly generated campaigns can also use loose phase files.
A clean sanitizer run is evidence for the tested inputs, not a proof for all possible executions.

## Reproduce on an allocated LS6 A100 node
```bash
module load gcc/11.2.0 cuda/12.2 python3/3.9.7 llvm/18.1.7
python3 scripts/fetch_inputs.py --generated
bash scripts/validate_ls6.sh all results/validation
python3 scripts/summarize_validation.py results/validation
```

If the LLVM module omits compiler-rt, validate_ls6.sh builds the matching official runtime in a caller-owned scratch directory.
The final Git commit/tag must be recorded after the user commits the integration. This run records exact source hashes; no commit or push is performed by the runner.

## Observed results (this run only)
| Real matrix | Warp GPU ms | Optimized GPU ms | Speedup |
| --- | ---: | ---: | ---: |
| bcsstk01 | 0.755 | 0.766 | 0.99x |
| bcsstk02 | 0.755 | 0.815 | 0.93x |
| bcsstk13 | 23.584 | 24.039 | 0.98x |
| bcsstk17 | 58.003 | 54.085 | 1.07x |
| bcsstk18 | 38.250 | 33.080 | 1.16x |
| s1rmq4m1 | 14.064 | 13.705 | 1.03x |

These are original-order native-PCG verified solve medians, not all 22 real matrices. The CSV includes every repeat and iterations; floating-point reduction order can change iteration counts.
The full-solver result is the performance outcome. A single profiled microkernel is diagnostic and may not move in the same direction on a small cached matrix; in particular, bcsstk13's standalone NCU capture does not establish a kernel-only speedup.

### CPU scaling evidence
- bcsstk17: SpMV is 70.7% of serial phase time; measured 32-thread solve speedup 2.56x, versus Amdahl estimate 3.18x. Measured SpMV speedup alone is 14.63x.
- lap2d_128x128: SpMV is 22.0% of serial phase time; measured 32-thread solve speedup 1.01x, versus Amdahl estimate 1.27x. Measured SpMV speedup alone is 2.78x.

### GPU memory evidence
- Largest Laplacian, warmed NCU capture: fused kernel 292.06 -> 52.64 microseconds; DRAM bandwidth 161.3 -> 894.0 GB/s; achieved occupancy 86.3% -> 97.3%.
- Small matrices have very little warmed DRAM traffic and can fit in cache. Do not describe every tested matrix as DRAM-bandwidth limited. Some collected short-kernel L2 hit metrics slightly exceed 100%; retain those raw values as a measurement limitation rather than interpreting them as literal probabilities.

## Evidence map
- data/checks.csv: each recorded command and its pass/fail result.
- data/correctness.csv: complete CPU and both GPU kernel paths on the 26 solver inputs, with statuses/residuals and expected non-SPD rejections.
- data/cpu.csv and gpu.csv: repeated performance rows; performance_summary.csv: matched medians, ranges, iterations and RCM overhead.
- data/gpu_blocks.csv: each five-run confirmation block, so backend-order sensitivity remains visible.
- data/kernel_parameters.csv: full core-case tuning sweeps; cpu_phases.csv and amdahl.csv: CPU scaling evidence.
- data/ncu_metrics.csv and gpu_phases.csv: profiler summaries; raw-evidence.zip: raw phase records and sanitizer/profiler evidence (work/profile*/ inside the archive).
- figures/01, 02 and 03: required CPU scaling, size scaling and GPU timeline figures. Figures 04-06 support optimization and bottleneck analysis.
- Interpret correctness coverage separately from the smaller subset with repeated timings. This is one node/session, not evidence of universal speedups.

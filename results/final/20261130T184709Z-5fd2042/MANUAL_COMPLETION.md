# Final Benchmark Run Completion Note

This directory contains the final benchmark and profiling results associated with source commit:

`5fd20429c1758260655938074d58495af75a27fc`

## Run structure

The original `run_overnight.sh` invocation did not complete as one uninterrupted job. Its original `status.txt`, `summary.txt`, and `failures.tsv` files are included unchanged. The full `stdout/` and `stderr/` command logs remain preserved in the TACC results directory but are not committed to the repository.

The remaining experiments were subsequently completed manually in chunks using the same frozen source revision and benchmark settings, except where noted below.

## Validation notes

### Dataset uniqueness

The automated dataset-uniqueness check reported a duplicate input. `bcsstk11.mtx` and `bcsstk12.mtx` are byte-for-byte identical and have the same SHA-256 hash:

`ee4f06dcfd4efd6319225a142e15f557365077f7cf68e8306053ec2cf6ad9338`

The raw benchmark results are preserved for both filenames. Aggregate analysis should account for the fact that the 17 performance filenames contain 16 unique matrix contents.

### ThreadSanitizer

ThreadSanitizer reported a warning at an OpenMP reduction in the CPU solver. The same warning was reproduced with a minimal standalone OpenMP reduction test under the GCC/libgomp configuration used on Lonestar6, providing evidence that this is a runtime/instrumentation interaction rather than a solver-specific race. The original TSan result is preserved rather than rewritten as a pass.

### GPU Compute Sanitizer

The exhaustive small-fixture subgroup validation was retained as the main exhaustive sanitizer test.

The originally scripted full-convergence real-matrix racecheck was prohibitively expensive under Compute Sanitizer. Following team review, the real-matrix check was changed to a short sanity test using the final subgroup path on `bcsstk17` with five PCG iterations.

Results:

- Real-matrix subgroup memcheck: 0 errors.
- Real-matrix subgroup racecheck: 0 hazards displayed, 0 errors, 0 warnings.
- The solver reports `max_iterations` in these short runs by design because convergence is not expected after only five iterations.

## Final performance sweep

The final CPU/GPU performance sweep was completed for the 17 configured performance filenames.

A small number of GPU rows for `s2rmt3m1` finished with true residuals only slightly above the `1e-8` tolerance. These numerical-limit cases were retained rather than rerun or hidden.

## Historical A/B comparison

The seven-matrix historical/current A/B section was completed for:

- `bcsstk17`
- `bcsstk18`
- `s1rmq4m1`
- `s2rmt3m1`
- `lap2d_256x256`
- `lap2d_512x512`
- `lap2d_768x768`

Final validation result:

`ab_failed_checks=0`

## Profiling

CPU `perf` profiling was completed for 1, 2, 4, 8, 16, 32, and 64 threads.

Warp NCU profiling completed using the original profiling command.

The original subgroup NCU kernel-name filter matched no kernels under the installed NCU version because template arguments were omitted from the default kernel-name representation. A corrected supplemental profile was therefore collected using demangled kernel names. The canonical corrected subgroup files are:

- `profiling/ncu-subgroup-corrected.ncu-rep`
- `profiling/ncu-subgroup-corrected.txt`
- `profiling/gpu-subgroup-corrected.csv`

## Integrity

The current repository commit matches the commit recorded for the benchmark run.

All recorded source-file SHA-256 checks pass.

All 17 recorded input-file SHA-256 checks pass.

The original automated-run bookkeeping files remain unchanged so that the interrupted run and its subsequent manual completion are both traceable.

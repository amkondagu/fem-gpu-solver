# Supplemental Final Experiments

Additional Lonestar6 experiments supporting the final
ECE 379K presentation and project report.

These results supplement the existing benchmark campaigns
under results/final rather than replace them.

## Directory Guide

| Directory | Contents |
|---|---|
| cpu-scaling | Supplemental OpenMP thread-count sweeps |
| solver-performance | Larger generated Laplacians and Queen_4147 |
| gpu-development | Standalone SpMV implementation benchmarks |
| rcm-development | RCM preprocessing comparisons and visualization source |
| numerical-validation | Standard and refined PCG convergence experiments |

## CPU Scaling

The lap2d and small-real directories contain supplemental
1-64 thread sweeps conducted on December 2, 2026.

The suitesparse directory contains earlier tuning measurements
for Bump_2911, Flan_1565, G3_circuit, and thermal2.

Normalize thread-scaling measurements against the single-thread
OpenMP measurement from the same campaign.

## Solver Performance

The generated directory contains tuning and final measurements
for the 1024x1024 and 1536x1536 Laplacians.

Queen_4147 contains 64-thread OpenMP and GPU measurements
for original and reordered matrices, with five repetitions
per ordering. The CPU thread count was selected based on
earlier large-matrix tuning rather than an independent sweep.

## GPU Development

Standalone FP64 SpMV comparisons include naive, warp-per-row,
tuned subgroup, and cuSPARSE implementations.

These kernel measurements should not be confused with full
PCG solver timings.

## RCM Development

The benchmark directory contains the consolidated old and
optimized RCM measurements and benchmark source code.

Preprocessing time is measured separately from solve time.
The Bump_2911 comparison uses the completed multi-repeat
old-implementation benchmark.

The visualization directory contains source code for generating
binned sparsity patterns. Generated intermediate data is omitted.

## Numerical Validation

The standard-pcg directory records earlier tuning experiments
on difficult matrices.

The cpu and gpu directories contain supplemental refined-PCG
experiments with a 50,000-iteration budget and one measured
repetition per configuration.

Unsuccessful solves are retained for transparency and should
not be included in successful-solve performance comparisons.

## Measurement Conventions

- Standard solver comparisons use Jacobi-PCG and RHS ones.
- Relative residual tolerance: 1e-8.
- Use median verified solve times from successful repetitions.
- Keep tuning and final performance measurements distinct.
- Account for RCM and setup overhead separately.
- Consult the CSV configuration fields and accompanying scripts
  for experiment-specific settings.

Downloaded matrices, compiled executables, temporary build
directories, and routine job logs are intentionally excluded.

# Final report evidence map

This maps the supplied ECE 379K template and rubric to the final campaign. It does not claim a run has succeeded before its logs exist.

| Requirement | Evidence/command | Remaining interpretation/work |
| --- | --- | --- |
| Machine, build, CUDA, flags, placement, input identity, runs | metadata/methodology, environment log, exact commands, source/input hashes, selected cases | Name these in every caption; no mixing campaigns |
| Reasonable one-thread CPU, multithread CPU, GPU baselines | measurements; analysis/best.csv and summary.csv | Use the frozen selected one-thread backend; specify ordering and timing scope |
| Figure 1: CPU scaling + ideal | scaling; summarize_final.py --plots → figure1-cpu-scaling.png | Same parallel backend at one thread is the scaling denominator |
| Figure 2: runtime vs size, all three versions, losses included | analysis/best.csv → figure2-runtime-vs-size.png | Plot unknowns; also report nnz/row structure and small-input GPU losses |
| Figure 3: CPU work/H2D/kernels/D2H/wait/overlap | NVTX + Nsight Systems SQLite; plot_timeline.py → figure3-timeline.png and phase_intervals.csv | Inclusive host/API lanes overlap GPU activity. Do not sum them or label API wall time pure idle time. Default is a profiled original-order first-use solve, excluding earlier file I/O/context/RCM |
| CPU bottleneck explanation, Amdahl estimate | perf logs; analysis/scaling.csv effective_serial_fraction | Estimate includes synchronization/parallel overhead, not directly measured inherent serial instructions; perf scope includes process setup and verification |
| GPU occupancy, bandwidth vs peak, coalescing/divergence | profiling/*-metrics.csv and .ncu-rep | Interpret measured metrics and name hardware peak; low bandwidth alone does not prove compute bound |
| One optimization: symptom → measurement → change → before/after → new profile | optimization warp baseline vs selected GPU, analysis/optimization.csv, NCU before/after | Nitin subgroup optimization. Do not use profiled timings as the ordinary before/after numbers |
| RCM first-use/reuse payback | preprocessing, first-use, analysis/rcm.csv | Separate setup from warm solve. Count RHS mapping and avoid overclaiming tiny/noisy solve differences |
| Reference/tolerance | known-solution tests, serial and original-system residual checks; rtol=1e-8 | Explain floating-point reduction differences; retain failed groups |
| Automated tests | make test; final runner correctness logs | New RCM tests include 100003 rows, disconnected/empty/stored-zero cases |
| ThreadSanitizer | validation/tsan: separate build, both test logs, status | New parallel RCM warrants one updated attempt. GCC/libgomp warnings remain unresolved unless independently justified; no blanket suppression |
| GPU memcheck/racecheck | validation real matrix, warp/subgroup, bounded 100-iteration logs | This covers two graph intervals, not full convergence/all inputs. Target max_iterations is expected; sanitizer findings are failures |
| Known limitations | failures.tsv, summary, coverage.json, prior campaigns | State duplicates, numerical failures, tool gaps, untested/refined combinations |
| Architecture and shared-data safety | source files + an authored diagram/table | Explain CPU launching thread, immutable CSR, disjoint row writes, reductions/barriers, GPU atomics/shared memory, explicit copies and graph synchronization |
| Proposal criterion quoted verbatim | docs/proposal.md | Target: GPU >=2x multicore on largest practical cases; at least 25 problems; RCM payback. Sixteen unique existing plus five new is 21, so 25 is not automatically met. Add genuinely useful distinct cases only by agreement, or report partly met |
| Team roles/process | Git commits/PR history and team records | Each member needs concrete evidence for all four roles. Do not fabricate reviews, PR CI, milestones or attendance-based ownership |
| Ten-page report | supplied ordered section template | Keep raw CSVs/profiles in appendices linked from the report |
| Reproduction | README commands, final config/manifest, tagged commit, input-source instructions | Teammate performs a fresh clone/build/run on target machine; record any corrections and tag final submission |

## Sanitizer evidence policy

A previous run covers its exact source and inputs. Because optimized RCM adds OpenMP code, reattempt the CPU sanitizer suite once for the submitted revision. There is no reason to repeat TSAN five times for each matrix or to run compute-sanitizer over every configuration. Record each result, and treat startup failure as unavailable rather than passed. The runner continues after findings to preserve data collection, but the report must still disclose and investigate them.

## What the campaign does not write for you

The architecture diagram, concurrency-safety argument, bottleneck explanation, proposal assessment, team role/process evidence, final prose, real input source URLs, and fresh-clone sign-off need author judgment. Raw profiling files provide evidence; they do not automatically prove the explanation. There are no PR-triggered CI workflows by user choice.

NVIDIA profiler references: https://docs.nvidia.com/nsight-compute/NsightComputeCli/ and https://docs.nvidia.com/nsight-systems/UserGuide/ . The command options use demangled kernel matching and CUDA Graph node tracing; inspect the installed tool versions recorded by your site if a profile fails.

## Proposal wording to quote verbatim

> For our largest practical test cases, our goal is for the GPU-accelerated version to run at least **2× faster than our multithreaded CPU baseline**. We will test at least **25 problems** and report how many repeated solves are needed, if any, before the one-time cost of reorganizing the data pays for itself.

Source: docs/proposal.md. Assess the speed target with an explicitly stated end-to-end scope, and assess the problem-count target separately. Older correctness/refinement cases can be described with their own versions/settings; they must not be relabeled as measurements from the new performance campaign.

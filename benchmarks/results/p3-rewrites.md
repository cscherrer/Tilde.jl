# P3 Measure IR & Query Extraction Benchmarks

- Julia: 1.14.0-rc2
- Date: 2026-12-29
- CPU: AMD Ryzen 9 9950X 16-Core Processor
- Threads: 16

## 1. P3 Symbolic & Staged Rewrite Benchmarks

| benchmark | median time | memory (bytes) | allocations |
|---|---:|---:|---:|
| `pow_for_dual_tilde` | 180.468 ns | 0 | 0 |
| `pow_for_dual_raw_mt` | 766.328 ns | 240 | 5 |
| `gaussian_rand_collapsed` | 2.254 ns | 0 | 0 |
| `gaussian_rand_full_trace` | 6.202 ns | 0 | 0 |
| `betabinom_exact_post_rand` | 20.741 ns | 0 | 0 |
| `logdensity_rel_staged_cancelled` | 9.798 ns | 0 | 0 |
| `logdensity_rel_naive_diff` | 81.073 ns | 0 | 0 |

## 2. P2 Baseline Regression Suite (`lr.data`, `d = 25, n = 1000`)

| entry | median time | memory (bytes) | allocations |
|---|---:|---:|---:|
| `logdensity_tilde` | 17.734 μs | 0 | 0 |
| `logdensity_mt` | 16.872 μs | 0 | 0 |
| `logdensity_hand` | 17.373 μs | 0 | 0 |
| `gradient_tilde` | 76.514 μs | 0 | 0 |
| `gradient_tilde_raw` | 76.695 μs | 0 | 0 |
| `gradient_mt` | 73.459 μs | 0 | 0 |
| `gradient_hand` | 65.253 μs | 0 | 0 |
| `partial_tilde` | 18.334 μs | 0 | 0 |
| `partial_tilde_raw` | 18.354 μs | 0 | 0 |
| `partial_mt` | 18.084 μs | 0 | 0 |
| `partial_hand` | 16.752 μs | 0 | 0 |
| `submodel_partial_tilde` | 18.696 μs | 0 | 0 |
| `ss_gradient` | 1.340 ms | 2939536 | 896 |

Against hand-written MeasureTheory (`_mt`), Tilde's generated raw ratios are 1.05× for `logdensityof`, 1.04× for the ForwardDiff gradient, and 1.01× for a coordinate partial derivative, all with 0 bytes allocated. Concrete submodel inlining (`submodel_partial_tilde`) allocates 0 bytes (18.696 μs vs 18.334 μs flat). Against raw `LogExpFunctions.log1pexp` (`_hand`, bypassing MeasureTheory), the ratios are 1.02× (`logdensity`), 1.18× (`gradient_tilde_raw`), and 1.1× (`partial_tilde_raw`).

P3 summary: `pow_for_dual_tilde` allocates 0 bytes (vs 240 bytes / 5 allocations in raw `MeasureBase._sum_leading_logd`). Compile-time Radon–Nikodym prior cancellation (`logdensity_rel_staged_cancelled`) runs 8.27× faster than `logdensityof(target) - logdensityof(proposal)` at 0 bytes, and collapsed Gaussian `return_measure` sampling runs 2.75× faster than full-trace sampling.

# P2 baseline benchmarks

- Julia: 1.14.0-rc2
- Date: 2026-12-29
- CPU: AMD Ryzen 9 9950X 16-Core Processor
- Threads: 16

| entry | median time | memory (bytes) | allocations |
|---|---:|---:|---:|
| `logdensity_tilde` | 17.393 μs | 0 | 0 |
| `logdensity_mt` | 16.571 μs | 0 | 0 |
| `logdensity_hand` | 17.083 μs | 0 | 0 |
| `gradient_tilde` | 79.511 μs | 0 | 0 |
| `gradient_tilde_raw` | 72.107 μs | 0 | 0 |
| `gradient_mt` | 73.349 μs | 0 | 0 |
| `gradient_hand` | 64.562 μs | 0 | 0 |
| `partial_tilde` | 17.774 μs | 0 | 0 |
| `partial_tilde_raw` | 17.814 μs | 0 | 0 |
| `partial_mt` | 17.533 μs | 0 | 0 |
| `partial_hand` | 16.211 μs | 0 | 0 |
| `submodel_partial_tilde` | 17.754 μs | 0 | 0 |
| `ss_gradient` | 1.198 ms | 2939536 | 896 |

`gap_logdensity_mt` (`logdensity_tilde / logdensity_mt`): 1.05

`gap_logdensity` (`logdensity_tilde / logdensity_hand`): 1.02

Against hand-written MeasureTheory (`_mt`), Tilde's generated raw ratios are 1.05× for `logdensityof`, 0.98× for the ForwardDiff gradient, and 1.02× for a coordinate partial derivative, all with 0 bytes allocated. Concrete submodel inlining (`submodel_partial_tilde`) allocates 0 bytes (17.754 μs vs 17.774 μs flat). Against raw `LogExpFunctions.log1pexp` (`_hand`, bypassing MeasureTheory), the ratios are 1.02× (`logdensity`), 1.12× (`gradient_tilde_raw`), and 1.1× (`partial_tilde_raw`).

# P1 baseline benchmarks

- Julia: 1.14.0-rc2
- Date: 2026-12-28
- CPU: AMD Ryzen 9 9950X 16-Core Processor
- Threads: 16

| entry | median time | memory (bytes) | allocations |
|---|---:|---:|---:|
| `logdensity_tilde` | 17.673 μs | 0 | 0 |
| `logdensity_hand` | 16.872 μs | 0 | 0 |
| `gradient_tilde` | 78.298 μs | 0 | 0 |
| `gradient_tilde_raw` | 76.365 μs | 0 | 0 |
| `gradient_hand` | 64.071 μs | 0 | 0 |
| `partial_tilde` | 18.616 μs | 0 | 0 |
| `partial_tilde_raw` | 18.626 μs | 0 | 0 |
| `partial_hand` | 16.091 μs | 0 | 0 |
| `ss_gradient` | 1.137 ms | 2939536 | 896 |

`gap_logdensity` (`logdensity_tilde / logdensity_hand`): 1.05

The biggest Tilde vs hand-written gap is the gradient (78.298 μs vs 64.071 μs, 1.22×). `gradient_tilde` and `partial_tilde` include `TV.transform_and_logjac`, which the hand-written and `logdensity` entries don't. Without it (the `_raw` entries) the ratios to hand-written are 1.19× for the gradient and 1.16× for the partial. Hypothesis (not measured): most of the rest is in how ForwardDiff duals pass through the generated model body and the MeasureTheory densities. `ss_gradient` has no hand-written pair.

# P1 baseline benchmarks

- Julia: 1.14.0-rc2
- Date: 2026-12-28
- CPU: AMD Ryzen 9 9950X 16-Core Processor
- Threads: 16

| entry | median time | memory (bytes) | allocations |
|---|---:|---:|---:|
| `logdensity_tilde` | 17.614 μs | 0 | 0 |
| `logdensity_hand` | 16.832 μs | 0 | 0 |
| `gradient_tilde` | 77.186 μs | 0 | 0 |
| `gradient_hand` | 63.109 μs | 0 | 0 |
| `partial_tilde` | 18.605 μs | 0 | 0 |
| `partial_hand` | 16.110 μs | 0 | 0 |
| `ss_gradient` | 1.118 ms | 2939536 | 896 |

`gap_logdensity` (`logdensity_tilde / logdensity_hand`): 1.05

The biggest Tilde vs hand-written gap is the gradient (77.186 μs vs 63.109 μs, 1.22×). Hypothesis (not measured): the cost is in how ForwardDiff duals pass through the generated model body and the MeasureTheory densities. In a one-off A/B on 2026-12-28 with the per-site `-Inf` branch removed, the branch cost about 0.9 μs of `logdensity_tilde` (essentially the whole logdensity gap then) and nothing on the gradient. `ss_gradient` has no hand-written pair. `gradient_tilde` varies between Julia processes (76 to 87 μs over the runs of 2026-12-28, `gradient_hand` 63 to 64 μs), so compare several.

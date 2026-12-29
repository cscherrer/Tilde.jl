```@meta
CurrentModule = Tilde
```

# API

## Sampling and support

A model closure is a measure, so MeasureBase's `rand(rng, T, mc)` and
`testvalue(mc)` work on it.

A batch of `N` draws is `rand(mc^N)`, and `rand(mc, N)` throws, as for any
measure. The batch is a `NamedTuple` of batches: a scalar variable gives a
`Vector` of length `N`, and an array variable of size `s` an array of size
`(s..., N)`. An array variable whose size differs between draws gives a
`Vector` of arrays.

`insupportof(mc, pars)` (formerly `insupport`) is `false` if any variable is
outside the support of its measure. `logdensityof(mc, pars)` is `-Inf` there.

```@index
```

```@autodocs
Modules = [Tilde]
```

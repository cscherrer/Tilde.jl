```@meta
CurrentModule = Tilde
```

# API reference

Tilde also exports everything from
[MeasureTheory.jl](https://github.com/JuliaMath/MeasureTheory.jl), including distributions like `Normal`
and `Beta`, and `logdensityof`.

## Models

```@docs
@model
predict
sample
```

## Asking questions

```@docs
marginal
predictive
return_measure
log_evidence
expectation
prob_of
quantile_of
```

## Changing a model

```@docs
prior
intervene
collapse
parameterize
compose_models
subsample
```

## One step at a time

```@docs
bayesian_update
push_kernel
chain_kernels
invert
MeasureTheory.markov_chain
MeasureTheory.autoregressive
MeasureTheory.interpolate_kernels
```

## Changing a distribution

```@docs
add_noise
round_to
quantize
mapped_measure
observe
errors_in_variables
MeasureTheory.contaminate
MeasureTheory.zero_inflate
MeasureTheory.censor
MeasureTheory.truncated
MeasureTheory.missing_at_random
```

## Mixtures and products

```@docs
MeasureTheory.mixture
independent
simplify_circuit
exchangeable
```

## Random functions

```@docs
add_functions
multiply_functions
compose_functions
shift_functions
scale_functions
differentiate_functions
```

## Fast log densities

```@docs
compile_logdensity
is_staged
fallback_reason
recondition
explain_logdensity
symbolic_logdensity_rel
pdmp_functions
```

## Infinite sequences

```@docs
MeasureTheory.InfiniteIID
MeasureTheory.InfiniteGaussianProcess
MeasureTheory.project_finite
MeasureTheory.StickBreaking
MeasureTheory.StickBreakingDiscrete
MeasureTheory.StickSequence
MeasureTheory.StickCCDF
```

## The whole posterior

```@docs
normalize(::ModelPosterior)
trace_measure
normalize_and_mass
```

## Closures in models

```@docs
@allow_boxed_captures
BoxedCaptureError
```

## Types

These are types that you may see when a result prints.

```@docs
CompiledLogDensity
MappedMeasure
MeasureTheory.Categorical
MeasureTheory.CompoundNormal
MeasureTheory.CensoredMeasure
MeasureTheory.MissingAtRandom
MeasureTheory.MarkovChain
MeasureTheory.Autoregressive
MeasureTheory.MemoizedSequence
MeasureTheory.MemoizedGPRealization
```

## Internals

These are for working on Tilde itself, and they can change at any time.

```@autodocs
Modules = [Tilde]
Filter = t -> t in (ModelSemantics, model_semantics, trace_measure_sym, return_measure_sym, query_plan, ExecutionContext)
```

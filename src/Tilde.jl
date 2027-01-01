module Tilde

import Base.rand
using Random
using Reexport: @reexport

@reexport using MeasureTheory
using MeasureTheory: insert, delete # Accessors exports these names too
import MeasureTheory:
    Categorical, contaminate, zero_inflate, censor, truncated, missing_at_random, mixture, markov_chain, normalize_and_mass
using MeasureTheory: MeasureBase
using MeasureTheory.MeasureBase: productmeasure
using LinearAlgebra: normalize
export normalize

import DensityInterface: logdensityof
import DensityInterface: densityof
import DensityInterface: DensityKind
using DensityInterface

# using SymbolicCodegen

# using SymbolicUtils: Symbolic
# const MaybeSym{T} = Union{T, Symbolic{T}}

# MeasureTheory.For(f, dims::MaybeSym{<: Integer}...) = ProductMeasure(mappedarray(i -> f(Tuple(i)...), CartesianIndices(dims))) 
# MeasureTheory.For(f, dims::MaybeSym{<: AbstractUnitRange}...) = ProductMeasure(mappedarray(i -> f(Tuple(i)...), CartesianIndices(dims))) 

import MacroTools: prewalk, postwalk, @q, striplines, replace, @capture
import MacroTools
import MLStyle
import RuntimeGeneratedFunctions
# import MonteCarloMeasurements
# using MonteCarloMeasurements: Particles, StaticParticles, AbstractParticles

using Static

using TransformVariables: asℝ, as𝕀, asℝ₊, transform
export transform
import TransformVariables as TV

# using SimplePosets: SimplePoset
# import SimplePosets

import MeasureTheory: as

"""
we use this to avoid introduce static type parameters
for generated functions
"""
_unwrap_type(a::Type{<:Type}) = a.parameters[1]

export model, Model, tilde, @model
export @allow_boxed_captures, BoxedCaptureError

"""
    pdmp_functions(post::AbstractConditionalModel)

The functions a piecewise-deterministic Markov process sampler needs for `post`.
Available when ZigZagBoomerang and ForwardDiff are loaded. Returns a
`NamedTuple` with

- `transform`: `as(post)`, from unconstrained space to parameters;
- `dim`: the dimension of the unconstrained space;
- `ℓ(x)`: the log density on the unconstrained space, including the
  log-Jacobian;
- `dneglogp(t, x, v)`: the first and second derivatives of `-ℓ` at position `x`
  in the direction `v`, as `ZigZagBoomerang.NotFactSampler` expects. The time
  `t` is unused: `x` is already the position at time `t`;
- `∇neglogp!(y, t, x)`: writes the gradient of `-ℓ` at `x` into `y`;
- `∂neglogp(x, i)`: the `i`th partial derivative of `-ℓ` at `x`.

Further arguments to `dneglogp` and `∇neglogp!` are ignored. The functions share
preallocated buffers, so use a separate `pdmp_functions(post)` for each thread.
`∂neglogp` and `dneglogp` don't allocate after the first call, provided the
model's density doesn't and its array parameters are unconstrained. Unconstrained
array parameters are passed to `post` as `SubArray` views of the input vector,
so the model body must not retain references to them beyond the density call.
"""
function pdmp_functions end
export pdmp_functions

# Methods are added by `TildeSampleChainsDynamicHMCExt`
function sample end
export sample

using MLStyle
include("callify.jl")

include("utils/nested.jl")
include("fixedrng.jl")
include("config.jl")
include("lensvars.jl")
include("optics.jl")
include("maybe.jl")
include("codegen/storage.jl")
include("core/models/abstractmodel.jl")
include("core/models/model.jl")
include("frontend/lowering.jl")
include("frontend/patterns.jl")
include("core/dependencies.jl")
include("core/utils.jl")
include("codegen/closures.jl")
include("codegen/captures.jl")
include("ir/level1.jl")
include("core/models/closure.jl")
include("maybeobserved.jl")
include("core/models/posterior.jl")

include("primitives/rand.jl")
include("primitives/logdensity.jl")
include("primitives/insupport.jl")

# include("primitives/testparams.jl")
# include("primitives/weightedsampling.jl")
include("primitives/measures.jl")
include("primitives/basemeasure.jl")
include("primitives/predict.jl")
# include("primitives/dag.jl")
include("ir/inline.jl")
include("ir/level2.jl")
include("ir/level3.jl")
include("primitives/runmodel.jl")

include("lowering/mathematical_variables.jl")
include("lowering/maps.jl")
include("lowering/measures.jl")
include("lowering/loops.jl")
include("lowering/observations.jl")
include("lowering/integrate.jl")
include("lowering/staged_logdensity.jl")
include("primitives/logdensity_rel.jl")

include("transforms/utils.jl")

include("composability/pushforward.jl")
include("composability/decorators.jl")
include("composability/combinators.jl")
include("composability/transforms.jl")
include("composability/subsample.jl")

Base.copy(m::AbstractModel) = m
Base.copy(cl::ModelClosure) = model(cl)(rmap(_copy_arg, argvals(cl)))

Base.copy(post::ModelPosterior) = copy(post.closure) | rmap(_copy_arg, observations(post))

end # module

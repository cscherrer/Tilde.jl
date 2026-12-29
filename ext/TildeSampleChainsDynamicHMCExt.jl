module TildeSampleChainsDynamicHMCExt

using Tilde
using Tilde: AbstractConditionalModel, as
using MeasureBase: unsafe_logdensityof
using Random
using SampleChainsDynamicHMC
using SampleChainsDynamicHMC: DynamicHMCConfig

function Tilde.sample(
    rng::AbstractRNG,
    m::AbstractConditionalModel,
    config::DynamicHMCConfig,
    nsamples::Int = 1000,
    nchains::Int = 4,
)
    ℓ(x) = unsafe_logdensityof(m, x)
    tr = as(m)

    chains = newchain(rng, nchains, config, ℓ, tr)
    sample!(chains, nsamples - 1)
    return chains
end

function Tilde.sample(
    m::AbstractConditionalModel,
    config::DynamicHMCConfig,
    nsamples::Int = 1000,
    nchains::Int = 4,
)
    Tilde.sample(Random.GLOBAL_RNG, m, config, nsamples, nchains)
end

end # module

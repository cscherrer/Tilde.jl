module TildeSampleChainsDynamicHMCExt

using Tilde
using Tilde: AbstractConditionalModel, AbstractCompiledLogDensity, compile_logdensity, as
using Random
using SampleChainsDynamicHMC
using SampleChainsDynamicHMC: DynamicHMCConfig

function Tilde.sample(
    rng::AbstractRNG,
    cld::AbstractCompiledLogDensity,
    config::DynamicHMCConfig,
    nsamples::Int = 1000,
    nchains::Int = 4,
)
    tr = as(cld)
    chains = newchain(rng, nchains, config, cld, tr)
    sample!(chains, nsamples - 1)
    return chains
end

function Tilde.sample(
    cld::AbstractCompiledLogDensity,
    config::DynamicHMCConfig,
    nsamples::Int = 1000,
    nchains::Int = 4,
)
    return Tilde.sample(Random.GLOBAL_RNG, cld, config, nsamples, nchains)
end

function Tilde.sample(
    rng::AbstractRNG,
    m::AbstractConditionalModel,
    config::DynamicHMCConfig,
    nsamples::Int = 1000,
    nchains::Int = 4,
)
    cld = compile_logdensity(m)
    return Tilde.sample(rng, cld, config, nsamples, nchains)
end

function Tilde.sample(
    m::AbstractConditionalModel,
    config::DynamicHMCConfig,
    nsamples::Int = 1000,
    nchains::Int = 4,
)
    return Tilde.sample(Random.GLOBAL_RNG, m, config, nsamples, nchains)
end

end # module

module TildeZigZagBoomerangExt

using Tilde
using Tilde: AbstractConditionalModel, AbstractCompiledLogDensity, compile_logdensity, TV, as
using ForwardDiff
using ForwardDiff: Dual
using ZigZagBoomerang

struct PartialTag end
struct DirectionTag end
struct CurvatureTag end

# Like `t`, but identity-transformed arrays are views of the input instead of
# copies, so evaluating the density doesn't allocate. The results alias the
# input, so this is only for use inside the density.
_viewing(t) = t
_viewing(t::TV.ArrayTransformation{TV.Identity}) = TV.as(view, t.dims)
function _viewing(t::TV.TransformTuple)
    names = propertynames(t)
    inner = map(k -> _viewing(getproperty(t, k)), names)
    TV.as(names isa Tuple{Vararg{Symbol}} ? NamedTuple{names}(inner) : inner)
end

Tilde.pdmp_functions(post::AbstractConditionalModel) = Tilde.pdmp_functions(compile_logdensity(post))

function Tilde.pdmp_functions(cld::AbstractCompiledLogDensity)
    transform = as(cld)
    dim = TV.dimension(transform)
    viewing = _viewing(transform)

    function ℓ(θ)
        pars, logjac = TV.transform_and_logjac(viewing, θ)
        cld(pars) + logjac
    end
    neglogp(θ) = -ℓ(θ)

    config = ForwardDiff.GradientConfig(neglogp, zeros(dim))
    function ∇neglogp!(y, t, x, args...)
        ForwardDiff.gradient!(y, neglogp, x, config)
    end

    partial_buffer = Vector{Dual{PartialTag,Float64,1}}(undef, dim)
    function ∂neglogp(x, i)
        checkbounds(x, i)
        for j in eachindex(partial_buffer, x)
            partial_buffer[j] = Dual{PartialTag}(x[j], Float64(i == j))
        end
        ForwardDiff.partials(neglogp(partial_buffer), 1)
    end

    # Nested duals give both directional derivatives in one pass
    Inner = Dual{DirectionTag,Float64,1}
    direction_buffer = Vector{Dual{CurvatureTag,Inner,1}}(undef, dim)
    function dneglogp(t, x, v, args...)
        for j in eachindex(direction_buffer, x, v)
            direction_buffer[j] = Dual{CurvatureTag}(
                Dual{DirectionTag}(x[j], v[j]),
                Dual{DirectionTag}(v[j], 0.0),
            )
        end
        d = ForwardDiff.partials(neglogp(direction_buffer), 1)
        (ForwardDiff.value(d), ForwardDiff.partials(d, 1))
    end

    (; transform, dim, ℓ, dneglogp, ∇neglogp!, ∂neglogp)
end

end # module

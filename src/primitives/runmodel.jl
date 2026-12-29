export runmodel

@inline function inkeys(::StaticSymbol{s}, ::Type{NamedTuple{N,T}}) where {s,N,T}
    return s ∈ N
end

@inline function inkeys(::StaticSymbol{s}, ::NamedTuple{N,T}) where {s,N,T}
    return s ∈ N
end

function make_body(M, f, m::AbstractModel)
    make_body(M, body(m))
end

call(f, g, args...; kwargs...) = g(args...; kwargs...)

function make_body(M, ast::Expr, argsT, obsT, parsT)
    knownvars = union(keys.(schema.((argsT, obsT, parsT)))...)
    function go(ex, scope = (bounds = Var[], freevars = Var[], bound_inits = Symbol[]))
        @match ex begin
            :(($x, $l) ~ $rhs) => begin
                # varnames = Tuple(locals(l)) # ∪ locals(rhs))
                # varvals = Expr(:tuple, varnames...)

                x = unsolve(x)
                l = unsolve(l, M)
                # q = quote
                #     _vars = NamedTuple{$varnames}($varvals)
                #     # @show _vars
                # end

                # unsolved_lhs = unsolve(lhs)
                # x == unsolved_lhs && delete!(varnames, x)
                qx = QuoteNode(x)
                sx = static(x)
                # X = to_type(unsolved_lhs)
                # M = to_type(unsolve(rhs))

                rhs = unsolve(rhs, M)

                z_obs = if inkeys(sx, obsT)
                    # TODO: Even if `x` is observed, we may have `lens(x) == missing`
                    :($Observed{$qx}(_obs.$x))
                elseif inkeys(sx, parsT)
                    :($Unobserved{$qx}(_pars.$x))
                elseif inkeys(sx, argsT)
                    :($Unobserved{$qx}($x))
                else
                    :($Unobserved{$qx}(missing))
                end

                @gensym xj

                q = quote
                    ($xj, _ctx) = $tilde(_cfg, $z_obs, $l, AbstractMeasure($rhs), _ctx)
                    # _ctx isa Tilde.ReturnNow && return _ctx.value
                end

                # If we have e.g.`x ~ ...`, the lens is `identity`, but that's
                # only after it's evaluated. Syntactically it starts as `(opticcompose)()`.
                if l == Expr(:call, Accessors.opticcompose)
                    # An identity lens means we've never seen this variable before
                    push!(q.args, :($x = $xj))
                else
                    # For other lenses, we need to refer to the parent object
                    push!(q.args, :($x = $set($x, $Lens!!($l), $xj)))
                end

                q
            end

            :(return $r) => quote
                return Tilde.retfun(_cfg, $r, _ctx)
                # return Tilde.retfun(_cfg, NamedTuple{$paramnames}($paramvals) => $r, _ctx)
            end

            Expr(:scoped, new_scope, ex) => begin
                go(ex, new_scope)
            end

            Expr(head, args...) => Expr(head, map(Base.Fix2(go, scope), args)...)

            x => x
        end
    end

    solved = solve_body(opticize(ast), RUNMODEL_LOCALS)
    body = unsolve(go(solved), M) |> MacroTools.flatten

    body
end

# The names that `runmodel`'s generated code binds before the model body.
const RUNMODEL_LOCALS = (:_mc, :_cfg, :_ctx, :_pars, :_args, :_obs)

@inline _copy_site_arg(::Union{LogdensityConfig,InsupportConfig}, x) = x
@inline _copy_site_arg(_, x) = rmap(_copy_arg, x)

function load_argvals(argsT, obsT, parsT, paramnames)
    argnames = keys(schema_shallow(argsT))
    obsnames = keys(schema_shallow(obsT))
    parnames = keys(schema_shallow(parsT))

    loader = @q begin end
    for k in argnames
        rhs = if k in paramnames
            if k in obsnames
                :(_obs.$k)
            elseif k in parnames
                :(_pars.$k)
            else
                :($_copy_site_arg(_cfg, _args.$k))
            end
        else
            :(_args.$k)
        end
        push!(loader.args, :(local $k = $rhs))
    end

    src -> (@q begin
        $loader
        $src
    end) |> MacroTools.flatten
end

struct KnownVars{A,O,P}
    args::A
    obs::O
    pars::P
end

# The type parameters share a scope with the model body, so they are named with a
# leading underscore, like the other names bound here
@generated function runmodel(
    _cfg,
    _mc::_MC,
    _pars::NamedTuple{_N,_T},
    _ctx,
) where {_MC,_N,_T}
    _m = type2model(_MC)
    M = getmodule(_m)

    argsT = argvalstype(_MC)
    obsT = obstype(_MC)

    # A closure passed as an argument may keep a variable in a `Core.Box`
    # (spec §5.4). This depends only on the types, so it costs nothing at run time.
    boxed = boxed_argument_error(argsT)
    boxed === nothing || return :(throw($boxed))

    parsT = NamedTuple{_N,_T}

    paramnames = tuple(parameters(_m)...)
    paramvals = Expr(:tuple, paramnames...)
    body = _m.body |> load_argvals(argsT, obsT, parsT, paramnames)
    argsT = schema(argsT)
    obsT = schema(obsT)
    parsT = schema(parsT)
    body = make_body(M, body, argsT, obsT, parsT)

    # Lambdas were lifted by `@model` and free globals qualified with `M` by
    # `make_body`, so the body can be returned as it is.
    q = MacroTools.flatten(@q begin
        _args = $argvals(_mc)
        _obs = $observations(_mc)
        $body
        # If body doesn't have a return, default to `return ctx`
        _params = NamedTuple{$paramnames}($paramvals)
        return Tilde.retfun(_cfg, _params, _ctx)
    end)

    pushfirst!(q.args, Expr(:meta, :inline))

    q
end

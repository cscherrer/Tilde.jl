# Julia 1.14: can JuliaLowering's passes, stopped after scope resolution,
# serve as Tilde's scope resolver? (Run with `julia +rc`.)
const JL = Base.JuliaLowering

# A model-like body: shadowing, a loop that updates an outer local, a `~`
# (as a plain call here), and a closure.
const MODEL_BODY = quote
    function model_body(y, n)
        σ = 1.0
        x = 0.0
        let x = 2.0
            z = x
        end
        for t in 1:n
            x = tilde(:x, Normal(x, σ))
            local w = t
        end
        f = v -> v + σ
        return f(x)
    end
end

function scope_probe()
    st0 = JL.expr_to_est(MODEL_BODY, LineNumberNode(1, :probe))
    st1 = JL.rebase_layers(st0, Main)
    world = Base.get_world_counter()
    st2 = JL.expand_forms_1(st1, world, true)
    ctx3, st3 = JL.expand_forms_2(st2, world)
    ctx4, st4 = JL.resolve_scopes(ctx3, st3, false, false)
    return (ctx = ctx4, tree = st4)
end

function show_scope_probe()
    r = scope_probe()
    txt = sprint(show, MIME"text/plain"(), r.tree)
    println(first(txt, 20000))
    return nothing
end

show_scope_probe()

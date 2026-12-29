# Julia 1.14: can we flag "captured and reassigned" bindings (the ones that
# become Core.Box) from JuliaLowering's binding info, before codegen?
# Run with `julia +rc`.
const JL = Base.JuliaLowering

const BODY = quote
    function model_body(n)
        s = 0.0                      # captured AND reassigned -> would be boxed
        σ = 1.0                      # captured, assigned once -> fine
        bump = () -> (s += σ)
        for t in 1:n
            bump()
        end
        return s
    end
end

function capture_flags()
    st0 = JL.expr_to_est(BODY, LineNumberNode(1, :probe))
    st1 = JL.rebase_layers(st0, Main)
    world = Base.get_world_counter()
    st2 = JL.expand_forms_1(st1, world, true)
    ctx3, st3 = JL.expand_forms_2(st2, world)
    ctx4, st4 = JL.resolve_scopes(ctx3, st3, false, false)
    infos = ctx4.bindings.info
    rows = [(b.name, captured = b.is_captured, assigned_once = b.is_assigned_once,
             unboxed = b.unboxed) for b in infos if b.kind === :local && !b.is_internal]
    return (fields_of_bindings = fieldnames(typeof(ctx4.bindings)), rows = rows)
end

capture_flags()

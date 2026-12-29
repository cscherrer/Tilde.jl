globals(s::Symbol) = [s]
globals(_) = Symbol[]

function globals(ex::Expr)
    ls = lower_model_syntax(Main, Symbol[], Expr(:block, ex))
    entry_name = ls.bindings[ls.entry_fn_id].name
    out = Symbol[]
    for bm in values(ls.bindings)
        if bm.kind === :global && bm.name !== entry_name && !(bm.name in out)
            push!(out, bm.name)
        end
    end
    return out
end

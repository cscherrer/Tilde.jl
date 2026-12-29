# Isolated adapter around `Base.JuliaLowering` and `Base.JuliaSyntax` (Julia ≥ 1.14).
# No other file in Tilde imports or inspects `Base.JuliaLowering` / `Base.Syntax`
# directly; all downstream passes operate on `LoweredSyntax`, `JNode`, `BindingId`,
# `BindingMeta`, and `SourceRef`.

const _JL = Base.JuliaLowering
const _JS = Base.JuliaSyntax

struct BindingId
    id::Int
end

Base.show(io::IO, b::BindingId) = print(io, "#", b.id)

struct SourceRef
    file::Symbol
    line::Int
end

function Base.show(io::IO, s::SourceRef)
    if s.line > 0 && s.file !== :none && s.file !== :unknown
        print(io, s.file, ":", s.line)
    elseif s.line > 0
        print(io, "line ", s.line)
    else
        print(io, s.file)
    end
end

struct BindingMeta
    id::BindingId
    name::Symbol
    kind::Symbol            # :argument | :local | :global | :static_parameter
    mod::Union{Module,Nothing}
    has_type_decl::Bool
    lambda_id::Int
    is_ssa::Bool
    is_internal::Bool
    is_captured::Bool
    is_assigned::Bool
    is_assigned_once::Bool
end

struct JLambdaInfo
    self_id::BindingId
    scope_id::Int
    captures::Vector{BindingId}
end

struct JNode
    head::Symbol
    val::Any
    children::Vector{JNode}
    src::SourceRef
end

struct LoweredSyntax
    mod::Module
    entry_fn_id::BindingId
    arg_ids::Vector{BindingId}
    root_lambda::JNode
    bindings::Dict{BindingId,BindingMeta}
    property_destruct_targets::Set{BindingId}
    src::SourceRef
end

# Internal marker values placed in `st2` for `~` statements. Using `Val`
# singletons avoids introducing synthetic global bindings in the user's module.
const _SITE_MARKER = Val(:_tilde_site_)
const _OPTIC_SITE_MARKER = Val(:_tilde_optic_site_)
const _DYNAMIC_SITE_MARKER = Val(:_tilde_dynamic_site_)
const _PROP_DESTRUCT_MARKER = Val(:_tilde_prop_destruct_)

###############################################################################
# `Base.Syntax` helpers (strictly private to this file)

function _source_ref(st::Base.Syntax, fallback::SourceRef = SourceRef(:unknown, 0))
    file_str = try
        String(_JS.filename(st))
    catch
        ""
    end
    loc = try
        _JL.source_location(st)
    catch
        (0, 0)
    end
    file = isempty(file_str) ? fallback.file : Symbol(file_str)
    line = loc[1] > 0 ? Int(loc[1]) : fallback.line
    return SourceRef(file, line)
end

@inline _st_head(st::Base.Syntax)::Symbol = getfield(st, :head)
@inline _st_val(st::Base.Syntax) = getfield(st, :value)
@inline function _st_children(st::Base.Syntax)::Vector{Base.Syntax}
    cs = getfield(st, :children)
    return cs === nothing ? Base.Syntax[] : cs
end

function _mknode(prov::Base.Syntax, head::Symbol, children::Vector{Base.Syntax})
    return Base.Syntax(head, children, nothing, prov, getfield(prov, :context))
end

function _mkleaf(prov::Base.Syntax, head::Symbol, @nospecialize(val))
    return _JL.newleaf(prov, head, val)
end

function _is_ident(st::Base.Syntax, name::Union{Nothing,String} = nothing)
    h = _st_head(st)
    (h === :identifier || h === :placeholder) || return false
    name === nothing && return true
    return _st_val(st) == name
end

_ident_symbol(st::Base.Syntax)::Symbol = Symbol(_st_val(st)::String)

function _st_to_expr_str(st::Base.Syntax)
    return try
        string(_JL.est_to_expr(st))
    catch
        sprint(show, st)
    end
end

function _loc_suffix(src::SourceRef)
    (src.line > 0 && src.file !== :unknown && src.file !== :none) && return " (at $src)"
    return ""
end

###############################################################################
# Pre-checking & `~` tagging on `st2` (after `expand_forms_1`, before desugaring)

function _is_bad_method_lhs(lhs::Base.Syntax)
    h = _st_head(lhs)
    if h === :where
        return true
    elseif h === :(::)
        cs = _st_children(lhs)
        !isempty(cs) && (_st_head(cs[1]) === :call || _st_head(cs[1]) === :where) && return true
    elseif h === :call
        cs = _st_children(lhs)
        !isempty(cs) && !_is_ident(cs[1]) && return true
    end
    return false
end

function _check_lambda_param_st2(p::Base.Syntax, fallback_src::SourceRef)
    h = _st_head(p)
    if _is_ident(p)
        return nothing
    elseif h === :(::)
        cs = _st_children(p)
        if length(cs) == 2 && _is_ident(cs[1])
            return nothing
        end
    elseif h === :tuple
        for c in _st_children(p)
            _check_lambda_param_st2(c, fallback_src)
        end
        return nothing
    end
    src = _source_ref(p, fallback_src)
    throw(
        ArgumentError(
            "lambdas in a model body take only plain, typed or destructured arguments, not `$(_st_to_expr_str(p))`$(_loc_suffix(src))",
        ),
    )
end

function _check_lambda_header_st2(hdr::Base.Syntax, fallback_src::SourceRef)
    h = _st_head(hdr)
    src = _source_ref(hdr, fallback_src)
    if _is_bad_method_lhs(hdr)
        throw(
            ArgumentError(
                "a local function in a model body takes only a name and arguments, not a return type, `where` clause or qualified name: `$(_st_to_expr_str(hdr))`$(_loc_suffix(src))",
            ),
        )
    elseif h === :call
        cs = _st_children(hdr)
        for p in @view cs[2:end]
            _check_lambda_param_st2(p, src)
        end
    elseif h === :tuple
        for p in _st_children(hdr)
            _check_lambda_param_st2(p, src)
        end
    elseif _is_ident(hdr)
        return nothing
    else
        _check_lambda_param_st2(hdr, src)
    end
    return nothing
end

# Collect target identifiers inside `:parameters` of an assignment LHS, e.g. `(; a, b) = rhs`.
function _collect_prop_destruct_idents!(out::Vector{Base.Syntax}, lhs::Base.Syntax, in_params::Bool = false)
    h = _st_head(lhs)
    if h === :parameters
        for c in _st_children(lhs)
            _collect_prop_destruct_idents!(out, c, true)
        end
    elseif in_params
        if _is_ident(lhs)
            push!(out, lhs)
        elseif h in (:(=), :kw) && length(_st_children(lhs)) == 2
            # `(; a = target_var) = rhs` or `(; target_var) = rhs`
            _collect_prop_destruct_idents!(out, _st_children(lhs)[2], true)
        elseif h === :(::) && !isempty(_st_children(lhs))
            _collect_prop_destruct_idents!(out, _st_children(lhs)[1], true)
        end
    elseif h === :tuple
        for c in _st_children(lhs)
            _collect_prop_destruct_idents!(out, c, false)
        end
    end
    return out
end

# Extract base identifier `x` if `lhs` is an indexing/property chain `x[i]`, `x.a[j]`, etc.
function _optic_chain_base(lhs::Base.Syntax)
    cur = lhs
    while _st_head(cur) in (:ref, :(.))
        cs = _st_children(cur)
        isempty(cs) && return nothing
        cur = cs[1]
    end
    return _is_ident(cur) ? cur : nothing
end

function _rewrite_tilde_st2(node::Base.Syntax, lhs::Base.Syntax, rhs::Base.Syntax, fallback_src::SourceRef)
    src = _source_ref(node, fallback_src)
    if _is_ident(lhs)
        sym = _ident_symbol(lhs)
        call = _mknode(
            node,
            :call,
            Base.Syntax[
                _mkleaf(node, :value, _SITE_MARKER),
                _mkleaf(node, :value, Val(sym)),
                rhs,
            ],
        )
        return _mknode(node, :(=), Base.Syntax[lhs, call])
    elseif _st_head(lhs) === :tuple && length(_st_children(lhs)) == 2
        tcs = _st_children(lhs)
        base = tcs[1]
        _is_ident(base) || throw(
            ArgumentError(
                "invalid `~` left-hand side `$(_st_to_expr_str(lhs))`$(_loc_suffix(src))",
            ),
        )
        sym = _ident_symbol(base)
        lens_st = _precheck_and_tag_st2(tcs[2], false, src)
        call = _mknode(
            node,
            :call,
            Base.Syntax[
                _mkleaf(node, :value, _DYNAMIC_SITE_MARKER),
                _mkleaf(node, :value, Val(sym)),
                base,
                lens_st,
                rhs,
            ],
        )
        return _mknode(node, :(=), Base.Syntax[base, call])
    else
        base = _optic_chain_base(lhs)
        base === nothing && throw(
            ArgumentError(
                "invalid `~` left-hand side `$(_st_to_expr_str(lhs))`$(_loc_suffix(src))",
            ),
        )
        sym = _ident_symbol(base)
        lhs_clean = _precheck_and_tag_st2(lhs, false, src)
        call = _mknode(
            node,
            :call,
            Base.Syntax[
                _mkleaf(node, :value, _OPTIC_SITE_MARKER),
                _mkleaf(node, :value, Val(sym)),
                base,
                lhs_clean,
                rhs,
            ],
        )
        return _mknode(node, :(=), Base.Syntax[base, call])
    end
end

function _precheck_and_tag_st2(node::Base.Syntax, in_lambda::Bool, fallback_src::SourceRef)
    src = _source_ref(node, fallback_src)
    h = _st_head(node)
    cs = _st_children(node)

    if h === :outer
        name = !isempty(cs) && _is_ident(cs[1]) ? _ident_symbol(cs[1]) : :v
        throw(
            ArgumentError(
                "`for outer $name in …` is not supported in a model body$(_loc_suffix(src)), because the capture check cannot see that the loop assigns the outer `$name`. Use a plain `for` loop instead: give `last_$name` a value before the loop, and assign `last_$name = $name` in the loop body.",
            ),
        )
    elseif h === :symbolicgoto || h === :symboliclabel
        throw(
            ArgumentError(
                "`@goto` / `@label` is not supported in a model body$(_loc_suffix(src)). Write the loop with `for` or `while` instead.",
            ),
        )
    elseif h === :function
        if length(cs) == 1
            name = _is_ident(cs[1]) ? _ident_symbol(cs[1]) : _st_to_expr_str(cs[1])
            throw(
                ArgumentError(
                    "`function $name end` (a function without methods) is not supported in a model body$(_loc_suffix(src)). Define the method of `$name` directly, for example `$name(x) = …`.",
                ),
            )
        elseif length(cs) == 2
            _check_lambda_header_st2(cs[1], src)
            new_hdr = _precheck_and_tag_st2(cs[1], in_lambda, src)
            new_body = _precheck_and_tag_st2(cs[2], true, src)
            return _mknode(node, :function, Base.Syntax[new_hdr, new_body])
        else
            throw(
                ArgumentError(
                    "unsupported `function` form `$(_st_to_expr_str(node))`$(_loc_suffix(src))",
                ),
            )
        end
    elseif h === :(->) && length(cs) == 2
        _check_lambda_header_st2(cs[1], src)
        new_hdr = _precheck_and_tag_st2(cs[1], in_lambda, src)
        new_body = _precheck_and_tag_st2(cs[2], true, src)
        return _mknode(node, :(->), Base.Syntax[new_hdr, new_body])
    elseif h === :(=) && length(cs) == 2
        lhs, rhs = cs[1], cs[2]
        if _is_bad_method_lhs(lhs)
            throw(
                ArgumentError(
                    "a local function in a model body takes only a name and arguments, not a return type, `where` clause or qualified name: `$(_st_to_expr_str(lhs))`$(_loc_suffix(src))",
                ),
            )
        elseif _st_head(lhs) === :call
            _check_lambda_header_st2(lhs, src)
            new_lhs = _precheck_and_tag_st2(lhs, in_lambda, src)
            new_rhs = _precheck_and_tag_st2(rhs, true, src)
            return _mknode(node, :(=), Base.Syntax[new_lhs, new_rhs])
        else
            pvars = _collect_prop_destruct_idents!(Base.Syntax[], lhs)
            if !isempty(pvars)
                new_lhs = _precheck_and_tag_st2(lhs, in_lambda, src)
                new_rhs = _precheck_and_tag_st2(rhs, in_lambda, src)
                assign_node = _mknode(node, :(=), Base.Syntax[new_lhs, new_rhs])
                marker_args = Base.Syntax[_mkleaf(node, :value, _PROP_DESTRUCT_MARKER)]
                append!(marker_args, pvars)
                marker_call = _mknode(node, :call, marker_args)
                return _mknode(node, :block, Base.Syntax[assign_node, marker_call, _mkleaf(node, :value, nothing)])
            end
        end
    elseif h === :do && length(cs) == 2
        new_call = _precheck_and_tag_st2(cs[1], in_lambda, src)
        new_lam = _precheck_and_tag_st2(cs[2], true, src)
        return _mknode(node, :do, Base.Syntax[new_call, new_lam])
    elseif h in (:comprehension, :typed_comprehension, :generator)
        isempty(cs) && return node
        return _mknode(
            node,
            h,
            Base.Syntax[_precheck_and_tag_st2(c, true, src) for c in cs],
        )
    elseif h === :call && length(cs) == 3 && _is_ident(cs[1], "~")
        if in_lambda
            throw(
                ArgumentError(
                    "`~` inside a lambda or comprehension is not supported yet (P1/P2)$(_loc_suffix(src)); write the loop explicitly",
                ),
            )
        end
        new_rhs = _precheck_and_tag_st2(cs[3], false, src)
        return _rewrite_tilde_st2(node, cs[2], new_rhs, src)
    end

    getfield(node, :children) === nothing && return node
    return _mknode(
        node,
        h,
        Base.Syntax[_precheck_and_tag_st2(c, in_lambda, src) for c in cs],
    )
end

###############################################################################
# Provenance inspection & conversion of `st4` -> `JNode`

function _convert_st4(
    st::Base.Syntax,
    bindings::Dict{BindingId,BindingMeta},
    prop_destruct::Set{BindingId},
    fallback_src::SourceRef,
)::JNode
    src = _source_ref(st, fallback_src)
    h = _st_head(st)
    raw_cs = getfield(st, :children)

    if h === :call && raw_cs !== nothing && !isempty(raw_cs)
        callee = raw_cs[1]
        if _st_head(callee) === :value && _st_val(callee) === _PROP_DESTRUCT_MARKER
            for arg in @view raw_cs[2:end]
                _st_head(arg) === :bindingid && push!(prop_destruct, BindingId(_st_val(arg)::Int))
            end
            return JNode(:nothing, nothing, JNode[], src)
        end
    end

    val = if h === :bindingid
        BindingId(_st_val(st)::Int)
    elseif h === :lambdabindings
        lb = _st_val(st)::_JL.LambdaBindings
        caps = BindingId[]
        for (raw_id, is_cap) in lb.locals_capt
            is_cap || continue
            bid = BindingId(raw_id)
            bm = get(bindings, bid, nothing)
            (bm !== nothing && bm.kind !== :global) && push!(caps, bid)
        end
        sort!(caps; by = b -> b.id)
        JLambdaInfo(BindingId(lb.self), Int(lb.scope_id), caps)
    elseif h in (:core, :top, :symbol, :symboliclabel, :symbolicgoto, :identifier, :placeholder)
        v = _st_val(st)
        v isa String ? Symbol(v) : v
    elseif h === :value
        _st_val(st)
    else
        _st_val(st)
    end

    children = if raw_cs === nothing
        JNode[]
    else
        JNode[_convert_st4(c, bindings, prop_destruct, src) for c in raw_cs]
    end
    return JNode(h, val, children, src)
end

function _find_entry_method(node::JNode, entry_fn_id::BindingId)
    if node.head === :method && length(node.children) >= 3
        fn_node = node.children[1]
        if fn_node.head === :bindingid && fn_node.val == entry_fn_id
            lam = node.children[3]
            lam.head === :lambda && return lam
        end
    end
    for c in node.children
        found = _find_entry_method(c, entry_fn_id)
        found !== nothing && return found
    end
    return nothing
end

function _extract_first_line(ex, default::LineNumberNode)
    ex isa LineNumberNode && return ex
    if ex isa Expr
        for a in ex.args
            ln = _extract_first_line(a, default)
            ln !== default && return ln
        end
    end
    return default
end

"""
    lower_model_syntax(mod::Module, args::Vector{Symbol}, body::Expr; source::LineNumberNode) -> LoweredSyntax

Run `Base.JuliaLowering` up to scope resolution (`expand_forms_1` → `~` site
tagging & surface validation → `expand_forms_2` → `resolve_scopes`) on a model
with argument names `args` and body `body` in `mod`.
"""
function lower_model_syntax(
    mod::Module,
    args::Vector{Symbol},
    body::Expr;
    source::LineNumberNode = LineNumberNode(0, :unknown),
)::LoweredSyntax
    for a in args
        a in RUNMODEL_RESERVED && throw(
            ArgumentError("`$a` is reserved for Tilde's code generator; choose another variable name"),
        )
    end
    length(unique(args)) == length(args) || throw(
        ArgumentError("duplicate model argument name in `($(join(args, ", ")))`"),
    )

    ln = source.line > 0 ? source : _extract_first_line(body, source)
    init_src = SourceRef(ln.file === nothing ? :unknown : ln.file, Int(ln.line))
    entry_sym = gensym(:_tilde_model_entry_)
    fn_ex = Expr(:function, Expr(:call, entry_sym, args...), body)

    world = Base.get_world_counter()
    ctx4, st4 = try
        st0 = _JL.expr_to_est(fn_ex, ln)
        st1 = _JL.rebase_layers(st0, mod)
        st2 = _JL.expand_forms_1(st1, world, true)
        # Validate and tag only the model body (`st2[2]`), leaving the outer wrapper header intact.
        st2_hdr = _st_children(st2)[1]
        st2_body = _precheck_and_tag_st2(_st_children(st2)[2], false, init_src)
        st2_tagged = _mknode(st2, :function, Base.Syntax[st2_hdr, st2_body])
        ctx3, st3 = _JL.expand_forms_2(st2_tagged, world)
        _JL.resolve_scopes(ctx3, st3, false, false)
    catch err
        if err isa _JL.LoweringError || err isa _JL.MacroExpansionError
            msg = sprint(showerror, err)
            if occursin("cannot add method to a function argument", msg)
                throw(
                    ArgumentError(
                        "a local function in a model body has the name of an argument of the model or of a lambda, and Julia rejects a method on a function argument (\"cannot add method to a function argument\")$(_loc_suffix(init_src)). Give the function another name.",
                    ),
                )
            end
            throw(ArgumentError(msg))
        end
        rethrow()
    end

    bindings = Dict{BindingId,BindingMeta}()
    entry_fn_id = BindingId(0)
    for b in ctx4.bindings.info
        bid = BindingId(Int(b.id))
        bname = Symbol(b.name)
        if b.kind === :global && bname === entry_sym
            entry_fn_id = bid
        end
        if b.kind in (:local, :argument) && !b.is_internal && bname in RUNMODEL_RESERVED
            throw(
                ArgumentError(
                    "`$bname` is reserved for Tilde's code generator; choose another variable name",
                ),
            )
        end
        bindings[bid] = BindingMeta(
            bid,
            bname,
            b.kind,
            b.mod,
            b.type !== nothing,
            Int(b.lambda_id),
            Bool(b.is_ssa),
            Bool(b.is_internal),
            Bool(b.is_captured),
            Bool(b.is_assigned),
            Bool(b.is_assigned_once),
        )
    end

    prop_destruct = Set{BindingId}()
    top_jnode = _convert_st4(st4, bindings, prop_destruct, init_src)
    root_lambda = _find_entry_method(top_jnode, entry_fn_id)
    root_lambda === nothing && error("Tilde internal error: could not locate lowered entry lambda")

    # `root_lambda.children[2]` is `[block #self#, arg1, arg2, ...]`
    raw_args = root_lambda.children[2].children
    arg_ids = BindingId[]
    for c in @view raw_args[2:end]
        c.head === :bindingid || throw(
            ArgumentError("`_` (placeholder) cannot be used as a `@model` argument name$(_loc_suffix(init_src))"),
        )
        push!(arg_ids, c.val::BindingId)
    end

    return LoweredSyntax(
        mod,
        entry_fn_id,
        arg_ids,
        root_lambda,
        bindings,
        prop_destruct,
        init_src,
    )
end

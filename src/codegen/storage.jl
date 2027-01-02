# A model's body is stored in a cache inside the module that defines the model,
# keyed by a hash that the model's type carries. This is the pattern of
# `RuntimeGeneratedFunctions.init`: because the cache is a constant of the user's
# module, its contents are saved when that module is precompiled.

const BODIES_NAME = Symbol("#_TILDE_BODIES")
const IRS_NAME = Symbol("#_TILDE_IRS")
const MODTAG_NAME = Symbol("#_TILDE_ModTag")

# Bodies are read from inside `@generated` generators (`runmodel`, `hasreturn`),
# while the reading thread holds Julia's compiler lock. A reader must not block
# then: a writer can itself be waiting for that lock, because inserting into a
# `Dict` may compile a specialization. So reads are lock-free, as in
# RuntimeGeneratedFunctions: a writer never mutates a published `Dict`, but
# publishes a modified copy, and a reader takes the current one with one atomic
# load.
mutable struct Snapshot{D<:AbstractDict}
    @atomic dict::D
end

snapshot(s::Snapshot) = @atomic :acquire s.dict

# The caller must hold `BODIES_LOCK`.
function publish!(s::Snapshot, key, value)
    dict = copy(@atomic :monotonic s.dict)
    dict[key] = value
    @atomic :release s.dict = dict
    return value
end

const BodyCache = Snapshot{Dict{UInt64,Expr}}
const IRCache = Snapshot{Dict{UInt64,Any}}

# An `@generated` generator sees only the bindings that existed when its method
# was defined, and `invokelatest` does not change that. So Tilde's generators
# cannot read the constant of a module that was set up later in the same session;
# they find its cache here. A module loaded from a precompiled image is not listed
# here, but generators can read its constant.
const SESSION_CACHES = Snapshot(IdDict{Module,BodyCache}())
const SESSION_IR_CACHES = Snapshot(IdDict{Module,IRCache}())
const SESSION_MODTAGS = Snapshot(IdDict{Module,DataType}())

# Serializes writers. Readers never take it.
const BODIES_LOCK = ReentrantLock()

# Keeps two tasks from setting up one module at once. It is separate from
# `BODIES_LOCK` so that no lock needed for publishing is held across `eval`.
const INIT_LOCK = ReentrantLock()

"""
    init_module!(mod::Module)

Set up `mod` to hold model bodies. Calling it again does nothing. `@model` does
this automatically.
"""
function init_module!(mod::Module)
    haskey(snapshot(SESSION_MODTAGS), mod) && return nothing
    lock(INIT_LOCK) do
        haskey(snapshot(SESSION_MODTAGS), mod) && return
        bc, ic, mt = if isdefined(mod, BODIES_NAME) && isdefined(mod, IRS_NAME) && isdefined(mod, MODTAG_NAME)
            (
                getfield(mod, BODIES_NAME)::BodyCache,
                getfield(mod, IRS_NAME)::IRCache,
                getfield(mod, MODTAG_NAME)::DataType,
            )
        else
            Core.eval(
                mod,
                quote
                    const $BODIES_NAME = $BodyCache($(Dict{UInt64,Expr})())
                    const $IRS_NAME = $IRCache($(Dict{UInt64,Any})())
                    struct $MODTAG_NAME end
                    ($BODIES_NAME, $IRS_NAME, $MODTAG_NAME)
                end,
            )::Tuple{BodyCache,IRCache,DataType}
        end
        lock(BODIES_LOCK) do
            haskey(snapshot(SESSION_CACHES), mod) || publish!(SESSION_CACHES, mod, bc)
            haskey(snapshot(SESSION_IR_CACHES), mod) || publish!(SESSION_IR_CACHES, mod, ic)
            haskey(snapshot(SESSION_MODTAGS), mod) || publish!(SESSION_MODTAGS, mod, mt)
        end
    end
    RuntimeGeneratedFunctions.init(mod)
    return nothing
end

function body_cache(mod::Module)::BodyCache
    c = get(snapshot(SESSION_CACHES), mod, nothing)
    return c === nothing ? getfield(mod, BODIES_NAME)::BodyCache : c
end

function ir_cache(mod::Module)::IRCache
    c = get(snapshot(SESSION_IR_CACHES), mod, nothing)
    return c === nothing ? getfield(mod, IRS_NAME)::IRCache : c
end

function modtag(mod::Module)::DataType
    t = get(snapshot(SESSION_MODTAGS), mod, nothing)
    return t === nothing ? getfield(mod, MODTAG_NAME)::DataType : t
end

strip_lines(ex::Expr) = Base.remove_linenums!(deepcopy(ex))

# Hash the printed form, because the hash of a `Symbol` varies between sessions.
# The arguments count too, because a submodel's program gets them by position.
body_id(ex::Expr, args = ())::UInt64 = hash(string(join(args, ", "), '\n', canonical(strip_lines(ex))))

# A body holds the functions of its lifted closures (see `lift_closures`).
# Expanding the same model twice makes a second function object for each, which
# need not be `===` to the first. So for ids and comparisons a function stands for
# what identifies it: its modules, its argument names and the hash of its
# expression, all held in its type.
canonical(x) = x
canonical(ex::Expr) = Expr(ex.head, map(canonical, ex.args)...)
canonical(q::QuoteNode) = q.value isa Symbol ? q : (QuoteNode, canonical(q.value))
canonical(t::Tuple) = (Tuple, map(canonical, t))
canonical(nt::NamedTuple{K}) where {K} = (NamedTuple, K, map(canonical, values(nt)))
canonical(a::AbstractArray) = (typeof(a), size(a), Tuple(canonical(e) for e in a))
canonical(mc::AbstractMeasure) =
    (typeof(mc), Tuple(canonical(getfield(mc, f)) for f in fieldnames(typeof(mc))))
function canonical(f::Function)
    nf = nfields(f)
    nf == 0 && return f
    return (typeof(f), ntuple(i -> canonical(getfield(f, i)), nf))
end

function canonical(
    ::RuntimeGeneratedFunctions.RuntimeGeneratedFunction{argnames,cache_tag,context_tag,id},
) where {argnames,cache_tag,context_tag,id}
    return (
        :RuntimeGeneratedFunction,
        fullname(parentmodule(cache_tag)),
        fullname(parentmodule(context_tag)),
        argnames,
        id,
    )
end

# `==` on `Expr`s compares any other values they contain with `===`, which fails
# for the `Model` object that a nested `@model` leaves in its parent's body.
same_body(a, b) = typeof(a) === typeof(b) && isequal(a, b)
function same_body(a::Tuple, b::Tuple)
    length(a) == length(b) && all(i -> same_body(a[i], b[i]), eachindex(a))
end
function same_body(a::NamedTuple{KA}, b::NamedTuple{KB}) where {KA,KB}
    KA === KB && same_body(values(a), values(b))
end
function same_body(a::AbstractArray, b::AbstractArray)
    typeof(a) === typeof(b) && size(a) == size(b) &&
        all(i -> same_body(a[i], b[i]), eachindex(a, b))
end
function same_body(a::AbstractMeasure, b::AbstractMeasure)
    typeof(a) === typeof(b) || return false
    return all(f -> same_body(getfield(a, f), getfield(b, f)), fieldnames(typeof(a)))
end
function same_body(a::Function, b::Function)
    typeof(a) === typeof(b) || return false
    nf = nfields(a)
    return all(i -> same_body(getfield(a, i), getfield(b, i)), 1:nf)
end

function same_body(
    a::RuntimeGeneratedFunctions.RuntimeGeneratedFunction,
    b::RuntimeGeneratedFunctions.RuntimeGeneratedFunction,
)
    return canonical(a) == canonical(b)
end

same_body(a::QuoteNode, b::QuoteNode) = same_body(a.value, b.value)

function same_body(a::Expr, b::Expr)
    a.head === b.head &&
        length(a.args) == length(b.args) &&
        all(splat(same_body), zip(a.args, b.args))
end

# While a package is precompiled, only the modules being compiled are saved. This
# asks Julia's own test for "Evaluation into the closed module".
function is_closed_module(mod::Module)
    Base.generating_output() || return false
    try
        ccall(:jl_check_top_level_effect, Cvoid, (Any, Cstring), mod, "@model")
    catch err
        (err isa ErrorException && occursin("closed module", err.msg)) || rethrow()
        return true
    end
    return false
end

"""
    register_body!(mod::Module, ex::Expr, args = ()) -> UInt64

Store `ex`, the body of a model with the arguments `args`, in the body cache of `mod`
and return its key. `mod` must already have been set up by [`init_module!`](@ref).
Models that differ only in line numbers share a key, and the first body registered is
kept.

It is an error to add a new body to a module that is closed because another
package is being precompiled, since the body would be lost.
"""
function register_body!(mod::Module, ex::Expr, args = ())
    id = body_id(ex, args)
    cache = body_cache(mod)
    stored = lock(BODIES_LOCK) do
        sessions = snapshot(SESSION_CACHES)
        haskey(sessions, mod) || publish!(SESSION_CACHES, mod, cache)
        old = get(snapshot(cache), id, nothing)
        old === nothing || return old
        is_closed_module(mod) && error(
            """
            Tilde: cannot add a model body to module $mod while precompiling \
            another module, because the body would not be saved. This happens when \
            a model is derived from another package's model (for example with \
            `dropreturn` or `setreturn`) at top level. Derive it inside a function \
            that runs after loading, or define it with `@model` in your own module.""",
        )
        publish!(cache, id, ex)
    end
    same_body(strip_lines(stored), strip_lines(ex)) || error(
        """
        Tilde: hash collision between two model bodies in module $mod.
        Already stored:
        $stored
        New:
        $ex""",
    )
    return id
end

# Takes no lock: see `Snapshot`.
function lookup_body(mod::Module, id::UInt64)
    cache = get(snapshot(SESSION_CACHES), mod, nothing)
    cache === nothing && (cache = body_cache(mod))
    ex = get(snapshot(cache), id, nothing)
    ex === nothing && error(
        """
        Tilde: no model body with id $(repr(id)) in module $mod. The likely cause \
        is that the model was created while a package was being precompiled, and \
        its body was not saved with module $mod. Create the model inside a function \
        that runs after loading, or define it with `@model` in your own module.""",
    )
    return ex
end

function register_ir!(mod::Module, id::UInt64, ir)
    cache = ir_cache(mod)
    lock(BODIES_LOCK) do
        sessions = snapshot(SESSION_IR_CACHES)
        haskey(sessions, mod) || publish!(SESSION_IR_CACHES, mod, cache)
        old = get(snapshot(cache), id, nothing)
        old === nothing || return old
        is_closed_module(mod) && error(
            """
            Tilde: cannot add a model IR to module $mod while precompiling \
            another module, because the IR would not be saved. Derive the model \
            inside a function that runs after loading, or define it with `@model` \
            in your own module.""",
        )
        publish!(cache, id, ir)
    end
    return id
end

function try_lookup_ir(mod::Module, id::UInt64)
    cache = get(snapshot(SESSION_IR_CACHES), mod, nothing)
    cache === nothing && (cache = ir_cache(mod))
    return get(snapshot(cache), id, nothing)
end

function lookup_ir(mod::Module, id::UInt64)
    ir = try_lookup_ir(mod, id)
    ir === nothing && error(
        """
        Tilde: no model IR with id $(repr(id)) in module $mod. The likely cause \
        is that the model was created while a package was being precompiled, and \
        its IR was not saved with module $mod. Create the model inside a function \
        that runs after loading, or define it with `@model` in your own module.""",
    )
    return ir
end

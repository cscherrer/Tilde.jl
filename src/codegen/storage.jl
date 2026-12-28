# A model's body is stored in a cache inside the module that defines the model,
# keyed by a hash that the model's type carries. This is the pattern of
# `RuntimeGeneratedFunctions.init`: because the cache is a constant of the user's
# module, its contents are saved when that module is precompiled.

const BODIES_NAME = Symbol("#_TILDE_BODIES")
const MODTAG_NAME = Symbol("#_TILDE_ModTag")

# An `@generated` generator sees only the bindings that existed when its method
# was defined, and `invokelatest` does not change that. So Tilde's generators
# cannot read the constant of a module that was set up later in the same session;
# they find its cache here. A module loaded from a precompiled image is not listed
# here, but generators can read its constant.
const SESSION_CACHES = IdDict{Module,Dict{UInt64,Expr}}()

# A spin lock, as in RuntimeGeneratedFunctions: bodies are looked up from inside
# `@generated` generators, where a task switch can deadlock.
const BODIES_LOCK = Threads.SpinLock()

"""
    init_module!(mod::Module)

Set up `mod` to hold model bodies. Calling it again does nothing. `@model` does
this automatically.
"""
function init_module!(mod::Module)
    lock(BODIES_LOCK) do
        isdefined(mod, BODIES_NAME) && return
        Core.eval(
            mod,
            quote
                const $BODIES_NAME = $(Dict{UInt64,Expr})()
                struct $MODTAG_NAME end
            end,
        )
    end
    RuntimeGeneratedFunctions.init(mod)
    return nothing
end

body_cache(mod::Module) =
    Base.invokelatest(getglobal, mod, BODIES_NAME)::Dict{UInt64,Expr}

modtag(mod::Module) = Base.invokelatest(getglobal, mod, MODTAG_NAME)::DataType

strip_lines(ex::Expr) = Base.remove_linenums!(deepcopy(ex))

# Hash the printed form, because the hash of a `Symbol` varies between sessions.
body_id(ex::Expr)::UInt64 = hash(string(strip_lines(ex)))

# `==` on `Expr`s compares any other values they contain with `===`, which fails
# for the `Model` object that a nested `@model` leaves in its parent's body.
same_body(a, b) = typeof(a) === typeof(b) && isequal(a, b)

function same_body(a::Expr, b::Expr)
    a.head === b.head &&
        length(a.args) == length(b.args) &&
        all(splat(same_body), zip(a.args, b.args))
end

"""
    register_body!(mod::Module, ex::Expr) -> UInt64

Store `ex` in the body cache of `mod` and return its key. `mod` must already have
been set up by [`init_module!`](@ref). Bodies that differ only in line numbers
share a key, and the first one registered is kept.
"""
function register_body!(mod::Module, ex::Expr)
    id = body_id(ex)
    cache = body_cache(mod)
    stored = lock(BODIES_LOCK) do
        SESSION_CACHES[mod] = cache
        get!(cache, id, ex)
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

function lookup_body(mod::Module, id::UInt64)
    lock(BODIES_LOCK) do
        cache = get(() -> body_cache(mod), SESSION_CACHES, mod)
        cache[id]
    end
end

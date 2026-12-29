# A lifted closure captures by value when it is created (spec §5.4), so
# `@model` rejects a captured variable that can be assigned after that, unless
# the closure is wrapped in `@allow_boxed_captures`. Closures passed in as
# model arguments are checked for `Core.Box` fields when the model runs.

# Expands `ex`, throwing the exception a macro threw instead of the `LoadError`
# that wraps it.
function expand_unwrapped(ex)
    try
        return macroexpand(@__MODULE__, ex)
    catch err
        throw(err isa LoadError ? err.error : err)
    end
end

# A Julia closure over a variable it reassigns, which Julia keeps in a `Core.Box`.
make_boxed_counter() = (s = 0; inc = () -> (s += 1); inc)

# Returns its positional argument; `k` is evaluated after it.
pass_through_kw(f; k = 0) = f

@testset "Captured variables" begin
    @testset "reassigned after creation is rejected" begin
        ex = :(@model begin
            s = 0.0
            f = () -> s + 1
            s = 2.0
            y ~ Normal(μ = f())
        end)
        err = (@test_throws BoxedCaptureError expand_unwrapped(ex)).value
        @test err.vars == [:s]
        @test occursin("`s`", sprint(showerror, err))
    end

    @testset "write inside a closure is rejected" begin
        # Julia gives 6; capturing `c` by value would silently give 0.
        ex = :(@model begin
            c = 0
            foreach(v -> (c += v), 1:3)
            return c
        end)
        err = (@test_throws BoxedCaptureError expand_unwrapped(ex)).value
        @test err.vars == [:c]
        @test occursin("inside the closure", sprint(showerror, err))
    end

    @testset "fill then capture is accepted" begin
        fm = @model x begin
            for i in 1:3
                x[i] ~ Normal()
            end
            mu = sum(map(j -> x[j], 1:3))
            y ~ Normal(μ = mu)
        end
        @test logdensityof(fm(x = zeros(3)) | (y = 0.0,), NamedTuple()) isa Float64
    end

    @testset "reassigned inside an enclosing loop is rejected" begin
        later = :(@model begin
            s = 0.0
            for i in 1:3
                f = () -> s + i
                s = s + 1.0
            end
            y ~ Normal(μ = s)
        end)
        @test (@test_throws BoxedCaptureError expand_unwrapped(later)).value.vars == [:s]

        # Assigned before the closure in the loop body, so only the next
        # iteration assigns it after the closure is created: Julia's closures
        # would all return 3.0, but by value they would return 1.0, 2.0, 3.0.
        back_edge = :(@model begin
            s = 0.0
            fs = []
            for i in 1:3
                s = s + 1.0
                push!(fs, () -> s)
            end
            return map(f -> f(), fs)
        end)
        err = (@test_throws BoxedCaptureError expand_unwrapped(back_edge)).value
        @test err.vars == [:s]
        @test occursin("later iteration", sprint(showerror, err))
    end

    @testset "let-shadowed is accepted" begin
        m = @model begin
            s = 0.0
            let s = 1.0
                f = () -> s
            end
            s = 2.0
            return s
        end
        @test predict(m(), NamedTuple()) == 2.0
    end

    @testset "loop-variable capture is correct" begin
        m = @model begin
            acc = 0.0
            for i in 1:3
                g = t -> t + i
                acc += g(0.0)
            end
            return acc
        end
        @test predict(m(), NamedTuple()) == 6.0

        # Closures called after the loop tell capture by value from a `Core.Box`.
        stored = @model begin
            fs = []
            for i in 1:3
                push!(fs, () -> i)
            end
            return map(f -> f(), fs)
        end
        @test predict(stored(), NamedTuple()) == [1, 2, 3]
    end

    @testset "reassignment in another branch is accepted" begin
        m = @model c begin
            s = 1
            if c
                f = () -> s
                r = f()
            else
                s = 2
                r = s
            end
            return r
        end
        @test predict(m(true), NamedTuple()) == 1
        @test predict(m(false), NamedTuple()) == 2
    end

    @testset "evaluation order within a statement is respected" begin
        # Julia evaluates keyword arguments after positional ones (a `do` block
        # is positional), and the array of an indexed assignment after the
        # value, so each closure would see `s == 2` in Julia.
        keyword = :(@model begin
            s = 1
            h = pass_through_kw(() -> s; k = (s = 2))
            return h()
        end)
        do_block = :(@model begin
            s = 1
            h = pass_through_kw(; k = (s = 2)) do
                s
            end
            return h()
        end)
        indexed = :(@model begin
            s = 1
            arr = [0]
            (s = 2; arr)[1] = (f = () -> s; 0)
            return f()
        end)
        for ex in (keyword, do_block, indexed)
            @test (@test_throws BoxedCaptureError expand_unwrapped(ex)).value.vars == [:s]
        end
    end

    @testset "destructuring assignments count" begin
        # Julia gives `(2, 3)`: the splat assigns the `s` that `f` captured.
        splat = :(@model begin
            s = (0,)
            f = () -> s
            (a, s...) = (1, 2, 3)
            return f()
        end)
        @test (@test_throws BoxedCaptureError expand_unwrapped(splat)).value.vars == [:s]

        nested = :(@model begin
            s = 0
            f = () -> s
            ((a, s), c) = ((1, 2), 3)
            return f()
        end)
        @test (@test_throws BoxedCaptureError expand_unwrapped(nested)).value.vars == [:s]

        property = :(@model begin
            s = 0
            f = () -> s
            (; s) = (s = 2,)
            return f()
        end)
        @test (@test_throws BoxedCaptureError expand_unwrapped(property)).value.vars == [:s]

        typed = :(@model begin
            s = 0.0
            f = () -> s
            s::Float64 = 2.0
            return f()
        end)
        @test (@test_throws BoxedCaptureError expand_unwrapped(typed)).value.vars == [:s]
    end

    @testset "a local function defined twice is rejected" begin
        # Julia adds every method of a local function before the body runs, so
        # the last definition wins for every call: Julia gives `(2, 2)`.
        redefined = :(@model begin
            g() = 1
            a = g()
            g() = 2
            b = g()
            return (a, b)
        end)
        err = (@test_throws ArgumentError expand_unwrapped(redefined)).value
        @test occursin("`g`", sprint(showerror, err))
        @test occursin("distinct names", sprint(showerror, err))

        methods = :(@model begin
            g(x) = 1
            g(x, y) = 2
            return g(0) + g(0, 0)
        end)
        @test (@test_throws ArgumentError expand_unwrapped(methods)).value isa ArgumentError

        # Julia gives 2 here even though the `else` branch never runs.
        branches = :(@model c begin
            if c
                g() = 1
            else
                g() = 2
            end
            return g()
        end)
        @test (@test_throws ArgumentError expand_unwrapped(branches)).value isa ArgumentError

        # Julia: "cannot add method to a function argument".
        argument = :(@model g begin
            g() = 1
            return g()
        end)
        err = (@test_throws ArgumentError expand_unwrapped(argument)).value
        @test occursin("argument", sprint(showerror, err))
    end

    @testset "local functions that Julia also runs in order are accepted" begin
        # One definition, then a plain assignment: Julia gives `(1, 5)` too.
        reassigned = @model begin
            g() = 1
            a = g()
            g = () -> 5
            return (a, g())
        end
        @test predict(reassigned(), NamedTuple()) == (1, 5)

        # The same name in two scopes names two functions.
        scoped = @model begin
            a = let
                h() = 1
                h()
            end
            b = let
                h() = 2
                h()
            end
            return (a, b)
        end
        @test predict(scoped(), NamedTuple()) == (1, 2)
    end

    @testset "local functions on let and loop variables run in order" begin
        # Julia rebinds a `let` or loop variable with a local function where the
        # definition is, as lifting does: `(1, 2)` and `[1, 10, 2, 10]`.
        let_bound = expand_unwrapped(:(@model begin
            return let g = 1
                a = g
                g() = 2
                (a, g())
            end
        end))
        @test predict(let_bound(), NamedTuple()) == (1, 2)

        loop_variable = expand_unwrapped(:(@model begin
            out = []
            for g in 1:2
                push!(out, g)
                g() = 10
                push!(out, g())
            end
            return out
        end))
        @test predict(loop_variable(), NamedTuple()) == [1, 10, 2, 10]

        # Julia: "cannot add method to a function argument".
        lambda_argument = :(@model begin
            h = g -> (g() = 1; g())
            return h(3)
        end)
        err = (@test_throws ArgumentError expand_unwrapped(lambda_argument)).value
        @test occursin("argument", sprint(showerror, err))
    end

    @testset "a bare function declaration is rejected" begin
        ex = :(@model begin
            function g end
            g() = 1
            return g()
        end)
        err = (@test_throws ArgumentError expand_unwrapped(ex)).value
        @test occursin("function g end", sprint(showerror, err))
    end

    @testset "for outer is rejected" begin
        # Julia gives 3: the loop assigns the `i` that `f` captured.
        ex = :(@model begin
            i = 0
            f = () -> i
            for outer i in 1:3
            end
            return f()
        end)
        err = (@test_throws ArgumentError expand_unwrapped(ex)).value
        @test occursin("for outer i", sprint(showerror, err))
        @test occursin("last_i = i", sprint(showerror, err))
    end

    @testset "goto with closures is rejected" begin
        # A back edge that no loop shows: Julia gives [3, 3, 3].
        ex = :(@model begin
            s = 0
            fs = []
            @label top
            s = s + 1
            push!(fs, () -> s)
            s < 3 && @goto top
            return map(f -> f(), fs)
        end)
        err = (@test_throws ArgumentError expand_unwrapped(ex)).value
        @test occursin("@goto", sprint(showerror, err))
    end

    @testset "the message describes the assignment at fault" begin
        # The closure comes after the last `~`; the later plain assignment is
        # what it would miss.
        ex = :(@model begin
            x = zeros(2)
            x[1] ~ Normal()
            f = () -> x[1]
            x = ones(2)
            return f()
        end)
        err = (@test_throws BoxedCaptureError expand_unwrapped(ex)).value
        msg = sprint(showerror, err)
        @test err.vars == [:x]
        @test occursin("give a later value a new name", msg)
        @test !occursin("assigned by `~` after", msg)
        @test !occursin("after the last `~`", msg)
        @test occursin("`@allow_boxed_captures` cannot be used for `x`", msg)
    end

    @testset "site array reassigned in later iteration gives a helpful error" begin
        # An autoregressive model. Capturing by value would happen to give the
        # right answer here, but the rule is deliberately conservative.
        ex = :(@model x begin
            for t in 2:3
                x[t] ~ Normal(μ = sum(j -> x[j], 1:t-1))
            end
        end)
        err = (@test_throws BoxedCaptureError expand_unwrapped(ex)).value
        msg = sprint(showerror, err)
        @test err.vars == [:x]
        @test occursin("`x`", msg)
        @test occursin("out of the loop", msg)
        @test occursin("allow_boxed_captures", msg)
        @test occursin("cannot be used for variables assigned by `~`", msg)
    end

    @testset "opt-out gives Julia's answer" begin
        m = @model begin
            s = 0
            inc = @allow_boxed_captures(() -> (s += 1))
            inc()
            inc()
            return s
        end
        @test predict(m(), NamedTuple()) == 2

        # Other closures that capture the variable see the changes too.
        m2 = @model begin
            c = 0
            get = () -> c
            foreach(@allow_boxed_captures(v -> (c += v)), 1:3)
            return (c, get())
        end
        @test predict(m2(), NamedTuple()) == (6, 6)

        # A `do` block can be marked too.
        m3 = @model begin
            c = 0
            @allow_boxed_captures foreach(1:3) do v
                c += v
            end
            return c
        end
        @test predict(m3(), NamedTuple()) == 6

        # The variable may change type, as in Julia's `Core.Box`.
        untyped = @model begin
            s = 0
            inc = @allow_boxed_captures(() -> (s += 1.0))
            inc()
            return s
        end
        @test predict(untyped(), NamedTuple()) === 1.0

        # A named-tuple shorthand reads the variable too.
        shorthand = @model begin
            s = 0
            inc = @allow_boxed_captures(() -> (s += 1))
            inc()
            return (; s)
        end
        @test predict(shorthand(), NamedTuple()) == (s = 1,)
    end

    @testset "opt-out needs a plain first assignment" begin
        argument = :(@model n begin
            inc = @allow_boxed_captures(() -> (n += 1))
            inc()
            return n
        end)
        err = (@test_throws ArgumentError expand_unwrapped(argument)).value
        @test occursin("`n`", sprint(showerror, err))
        @test occursin("copied to a new local variable", sprint(showerror, err))

        in_loop = :(@model begin
            for i in 1:2
                s = i
            end
            s = 0
            inc = @allow_boxed_captures(() -> (s += 1))
            inc()
            return s
        end)
        err = (@test_throws ArgumentError expand_unwrapped(in_loop)).value
        @test occursin("`s = value`", sprint(showerror, err))
    end

    @testset "opt-out rejects typed and property assignments" begin
        # Julia converts to the declared type, giving `(2, 2)`; an untyped `Ref`
        # would not.
        typed = :(@model begin
            s = 0
            f = @allow_boxed_captures(() -> s)
            s::Int = 2.0
            return (f(), s)
        end)
        err = (@test_throws ArgumentError expand_unwrapped(typed)).value
        @test occursin("`s`", sprint(showerror, err))
        @test occursin("convert", sprint(showerror, err))

        declared = :(@model begin
            local s::Int
            s = 0
            f = @allow_boxed_captures(() -> s)
            s = 2.0
            return (f(), s)
        end)
        err = (@test_throws ArgumentError expand_unwrapped(declared)).value
        @test occursin("convert", sprint(showerror, err))

        property = :(@model begin
            s = 0
            f = @allow_boxed_captures(() -> s)
            (; s) = (s = 2,)
            return f()
        end)
        err = (@test_throws ArgumentError expand_unwrapped(property)).value
        @test occursin("`s`", sprint(showerror, err))
    end

    @testset "opt-out of a variable assigned by ~ is an ArgumentError" begin
        ex = :(@model x begin
            for t in 2:3
                x[t] ~ Normal(μ = sum(@allow_boxed_captures(j -> x[j]), 1:t-1))
            end
        end)
        err = (@test_throws ArgumentError expand_unwrapped(ex)).value
        @test occursin("`x`", sprint(showerror, err))
        @test occursin("~", sprint(showerror, err))
    end

    @testset "allow_boxed_captures outside a model is the closure itself" begin
        @test (@allow_boxed_captures(x -> 2x))(3) == 6
    end

    @testset "nested model capturing outer local is rejected" begin
        ex = :(@model begin
            p = 0.5
            inner = @model begin
                x ~ Bernoulli(p)
            end
            z ~ inner()
        end)
        err = (@test_throws BoxedCaptureError expand_unwrapped(ex)).value
        msg = sprint(showerror, err)
        @test err.vars == [:p]
        @test occursin("`p`", msg)
        @test occursin("argument", msg)
    end

    @testset "boxed closure argument is caught" begin
        @test Tilde.boxed_argument_fields(typeof(make_boxed_counter())) == [:s]
        @test Tilde.boxed_argument_fields(typeof(x -> x + 1)) == Symbol[]
        # A closure that captures a boxed closure.
        @test Tilde.boxed_argument_fields(typeof(Base.Fix1(map, make_boxed_counter()))) == [:s]

        m = @model f begin
            x ~ Normal(μ = f())
        end
        err = (@test_throws BoxedCaptureError rand(m(f = make_boxed_counter()))).value
        @test err.vars == [:s]
        @test occursin("`f`", sprint(showerror, err))
        @test rand(m(f = () -> 1.0)).x isa Float64
        @test as(m(f = () -> 1.0)) isa TV.TransformTuple
    end

    @testset "reassigned local type in typed lambda argument is caught" begin
        ex = :(@model begin
            T = Float64
            f = (x::T) -> x
            T = Int
            return f(1)
        end)
        err = (@test_throws BoxedCaptureError expand_unwrapped(ex)).value
        @test err.vars == [:T]

        opted = @model begin
            T = Float64
            f = @allow_boxed_captures((x::T) -> x + 1)
            T = Int
            return f(2)
        end
        @test predict(opted(), NamedTuple()) == 3
    end
end

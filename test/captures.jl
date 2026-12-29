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
    end
end

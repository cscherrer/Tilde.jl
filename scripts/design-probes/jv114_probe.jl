# Do Tilde's current front-end deps (JuliaVariables, MLStyle, MacroTools,
# Accessors) load and work on Julia 1.14? Run with `julia +rc --project=env114`.
using JuliaVariables, MLStyle, MacroTools, Accessors, RuntimeGeneratedFunctions

function jv_probe()
    ex = :(function f(a)
        x = 1
        let x = 2
            y = x + a
        end
        g = t -> t + x
        x
    end)
    solved = JuliaVariables.solve_from_local!(JuliaVariables.simplify_ex(ex))
    m = MLStyle.@match (1, 2) begin
        (a, b) => a + b
    end
    o = @optic _[2]
    (version = VERSION, jv = solved isa Expr, mlstyle = m, accessors = o([10, 20]))
end

jv_probe()

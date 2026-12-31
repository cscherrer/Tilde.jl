# How Tilde works

You don't need any of this to use Tilde. It's here if you're curious, or if you'd like to work on it.

Take this model:

```@example how
using Tilde

m = @model x begin
    β ~ Normal(0, 1)
    y ~ For(x) do xi
        Normal(β * xi, 1)
    end
end

x = [1.0, 2.0, 3.0]
post = m(x) | (y = [1.1, 1.9, 3.2],)
nothing # hide
```

## 1. Read the program

`@model` uses Julia's own lowering, so scope and closures mean what they mean everywhere else in Julia.
The result is a small tree with one node for each statement. A model keeps this tree, which is how
functions like [`prior`](@ref) and [`intervene`](@ref) can take a model apart and give you a new one:

```@example how
prior(m, :β)
```

## 2. Inline the models

When you call a model, Tilde knows the types of its arguments. If some of them are models, their
statements are copied into the tree. By the next step there's only one model left.

## 3. Turn it into math

Next, the tree becomes an expression that says which distribution the model describes. These
expressions belong to
[MeasureTheory.jl](https://github.com/JuliaMath/MeasureTheory.jl), which knows how to simplify them. It
puts all the equivalent forms it can find into an *e-graph*, using
[Metatheory.jl](https://github.com/JuliaSymbolics/Metatheory.jl), and then picks the best one. This is
where exact answers come from:

```@example how
marginal(post, :β)
```

## 4. Separate the data from the parameters

For a log density, Tilde sorts every part of the expression by what it depends on. Anything that
depends only on the data is computed once. The rest becomes a function of the parameters:

```@example how
compile_logdensity(post)
```

`loops = 0` means that evaluating it doesn't loop over the data at all.

## When there's no math to do

Some programs can't become an expression, for example if they have a `while` loop or change an array in
place. Those still work. Tilde generates code that runs the program and adds up the log density as it
goes:

```@example how
growth = @model n begin
    r ~ Beta(2, 2)
    size = 1.0
    steps = 0
    while steps < n
        size *= 1 + r
        steps += 1
    end
    y ~ Normal(size, 1)
end

logdensityof(growth(5) | (y = 6.0,), (r = 0.4,))
```

## Where to find things

| Folder | What it does |
|:--|:--|
| `src/frontend`, `src/codegen` | Reads `@model`, checks closures, prints models |
| `src/ir` | The tree, inlining, and generated code |
| `src/lowering` | Turns the tree into math, and finds exact answers |
| `src/composability` | Functions that take models and return models |
| `src/primitives` | Sampling, prediction, and log densities |

MeasureTheory doesn't know about Tilde, so its rules work for any distribution you can write down,
whether or not it came from a model.

using Tilde
using MeasureTheory
using Documenter
import Literate
# Load these here so that precompiling them doesn't print anything into a page
import CairoMakie, ForwardDiff, ZigZagBoomerang

const LITERATE_DIR = joinpath(@__DIR__, "literate")
const TUTORIALS_OUT = joinpath(@__DIR__, "src", "tutorials")

const EXAMPLES = [
    "Robust regression" => "robust-regression",
    "Logistic regression" => "logistic-regression",
    "Eight schools" => "eight-schools",
    "Change points" => "change-points",
]

const COMPOSING = [
    "Models inside models" => "models-inside-models",
    "Measurement models" => "measurement-models",
    "Random functions" => "random-functions",
    "Changing a model" => "changing-a-model",
    "Sequences and time" => "sequences-and-time",
]

const EXACT_AND_FAST = [
    "Exact answers" => "exact-answers",
    "Fast log densities" => "fast-log-densities",
    "Importance sampling" => "importance-sampling",
    "Finding the variables that matter" => "sparse-regression",
    "Sampling without all the data" => "subsampling",
]

const START = ["Getting started" => "getting-started", "Writing models" => "writing-models"]

rm(TUTORIALS_OUT; recursive = true, force = true)
mkpath(TUTORIALS_OUT)
for (_, slug) in [START; EXAMPLES; COMPOSING; EXACT_AND_FAST]
    input = joinpath(LITERATE_DIR, "$slug.jl")
    Literate.markdown(input, TUTORIALS_OUT; execute = true, documenter = true, credit = false)
end

tutorials(list) = [title => "tutorials/$slug.md" for (title, slug) in list]

DocMeta.setdocmeta!(
    Tilde,
    :DocTestSetup,
    quote
        using Tilde
        using MeasureTheory
        import Random
        Random.seed!(3)
    end;
    recursive = true,
)

# The API reference includes docstrings from MeasureTheory, and some have doctests.
DocMeta.setdocmeta!(MeasureTheory, :DocTestSetup, :(using MeasureTheory); recursive = true)

makedocs(;
    modules = [Tilde, MeasureTheory],
    # The last digits of a result can differ between Julia versions. Compare 12 after the point.
    doctestfilters = [r"(\.\d{12})\d+" => s"\1"],
    remotes = Dict(pkgdir(MeasureTheory) => (Remotes.GitHub("JuliaMath", "MeasureTheory.jl"), "cas")),
    format = Documenter.HTML(; prettyurls = get(ENV, "CI", nothing) == "true"),
    pages = [
        "Home" => "index.md",
        tutorials(START)...,
        "Examples" => tutorials(EXAMPLES),
        "Composing models" => ["Overview" => "composing.md", tutorials(COMPOSING)...],
        "Exact and fast" => tutorials(EXACT_AND_FAST),
        "How Tilde works" => "how-it-works.md",
        "API reference" => "api.md",
    ],
    repo = Remotes.GitHub("cscherrer", "Tilde.jl"),
    sitename = "Tilde.jl",
    authors = "Chad Scherrer and contributors",
    checkdocs = :none,
    # MeasureTheory's docstrings link to MeasureBase functions, such as `smf`, that this manual
    # doesn't include. Report those links without failing the build.
    warnonly = [:cross_references],
)

deploydocs(; repo = "github.com/cscherrer/Tilde.jl", devbranch = "main", push_preview = true)

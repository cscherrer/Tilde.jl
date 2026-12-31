using Tilde
using MeasureTheory
using Documenter
import Literate

const DOCS_DIR = @__DIR__
const LITERATE_DIR = joinpath(DOCS_DIR, "literate")
const TUTORIALS_OUT = joinpath(DOCS_DIR, "src", "tutorials")

rm(TUTORIALS_OUT; recursive = true, force = true)
mkpath(TUTORIALS_OUT)

const STANDARD_WALKTHROUGHS = [
    "Linear & Robust Regression" => "walkthrough-01-linear-and-robust-regression",
    "Bayesian Logistic Regression" => "walkthrough-02-logistic-regression",
    "Eight Schools Partial Pooling" => "walkthrough-03-eight-schools",
    "Discrete Change-Point Detection" => "walkthrough-04-changepoint-detection",
]

const COMPOSABILITY_TUTORIALS = [
    "Models as Building Blocks" => "06-models-as-building-blocks",
    "Models Returning Functions & Measures" => "07-random-functions-and-measures",
    "Model Transformations as Functions" => "08-model-transformations",
    "Zero-Cost CAS Abstractions" => "09-zero-cost-cas-composability",
]

const TUTORIALS = [
    "Programs as Measure Algebra" => "01-programs-as-measures",
    "Exact Conditioning & Collapse" => "02-exact-conditioning-and-collapse",
    "Importance Sampling via Radon–Nikodym" => "03-importance-sampling-logd",
    "Sticky & Sparse Graphical PDMPs" => "04-sticky-and-sparse-pdmp",
    "Plain Julia Without Compromise" => "05-zero-overhead-julia",
]

for (_, slug) in vcat(STANDARD_WALKTHROUGHS, COMPOSABILITY_TUTORIALS, TUTORIALS)
    input = joinpath(LITERATE_DIR, "$slug.jl")
    Literate.markdown(input, TUTORIALS_OUT; execute = true, documenter = true, credit = false)
end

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
    format = Documenter.HTML(;
        prettyurls = get(ENV, "CI", nothing) == "true",
        assets = ["assets/mermaid.js"],
    ),
    pages = [
        "Home" => "index.md",
        "Getting Started" => "getting-started.md",
        "Standard Walkthroughs" => [
            title => "tutorials/$slug.md" for (title, slug) in STANDARD_WALKTHROUGHS
        ],
        "Closure Under Composition" => [
            "Conceptual Overview" => "composability.md",
            [title => "tutorials/$slug.md" for (title, slug) in COMPOSABILITY_TUTORIALS]...,
        ],
        "Showcase Tutorials" => [title => "tutorials/$slug.md" for (title, slug) in TUTORIALS],
        "Compiler & Measure IR" => "compiler-ir.md",
        "API Reference" => "api.md",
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

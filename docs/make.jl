using Tilde
using Documenter
import Literate

const DOCS_DIR = @__DIR__
const LITERATE_DIR = joinpath(DOCS_DIR, "literate")
const TUTORIALS_OUT = joinpath(DOCS_DIR, "src", "tutorials")

rm(TUTORIALS_OUT; recursive = true, force = true)
mkpath(TUTORIALS_OUT)

const TUTORIALS = [
    "Programs as Measure Algebra" => "01-programs-as-measures",
    "Exact Conditioning & Collapse" => "02-exact-conditioning-and-collapse",
    "Importance Sampling via Radon–Nikodym" => "03-importance-sampling-logd",
    "Sticky & Sparse Graphical PDMPs" => "04-sticky-and-sparse-pdmp",
    "Plain Julia Without Compromise" => "05-zero-overhead-julia",
]

for (_, slug) in TUTORIALS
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

makedocs(;
    modules = [Tilde],
    format = Documenter.HTML(; prettyurls = get(ENV, "CI", nothing) == "true"),
    pages = [
        "Home" => "index.md",
        "Getting Started" => "getting-started.md",
        "Showcase Tutorials" => [title => "tutorials/$slug.md" for (title, slug) in TUTORIALS],
        "Compiler & Measure IR" => "compiler-ir.md",
        "API Reference" => "api.md",
    ],
    repo = Remotes.GitHub("cscherrer", "Tilde.jl"),
    sitename = "Tilde.jl",
    authors = "Chad Scherrer and contributors",
    checkdocs = :none,
)

deploydocs(; repo = "github.com/cscherrer/Tilde.jl", devbranch = "main", push_preview = true)

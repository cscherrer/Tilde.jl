# The look shared by every figure in the docs. Pages include this file in a hidden line.
#
# Colors mean the same thing on every page: blue is the answer the page is about, orange is what
# it is compared with, gray is a prior or a known truth, and black dots are data.

# Makie exports names that clash with Tilde's, such as `Categorical`, so list what the pages use
using CairoMakie: CairoMakie, Auto, Axis, Fixed, Figure, Label, Legend, Relative, Theme, axislegend,
    band!, barplot!, colgap!, colsize!, contour!, errorbars!, heatmap!, hidedecorations!,
    hidespines!, hidexdecorations!, hideydecorations!, hist!, hlines!, lines!, linesegments!,
    linkxaxes!, linkyaxes!, rangebars!, rowgap!, rowsize!, scatter!, set_theme!, stairs!, stem!,
    text!, vlines!, xlims!, ylims!
using Statistics: quantile

CairoMakie.activate!(type = "svg")

const BLUE = "#257de0"
const ORANGE = "#f47230"
const AQUA = "#00b894"
const GRAY = "#8a8a8a"
const INK = "#191919"

set_theme!(
    Theme(
        fontsize = 14,
        figure_padding = 12,
        textcolor = INK,
        Axis = (
            titlefont = :regular,
            titlesize = 15,
            titlealign = :left,
            xgridcolor = "#ececec",
            ygridcolor = "#ececec",
            topspinevisible = false,
            rightspinevisible = false,
            leftspinecolor = "#b5b5b5",
            bottomspinecolor = "#b5b5b5",
            xtickcolor = "#b5b5b5",
            ytickcolor = "#b5b5b5",
        ),
        Lines = (linewidth = 2.2, linecap = :round, joinstyle = :round),
        Scatter = (markersize = 10, strokewidth = 1.5, strokecolor = :white),
        Hist = (strokewidth = 1, strokecolor = :white),
        BarPlot = (strokewidth = 1, strokecolor = :white),
        Legend = (framevisible = false, labelsize = 14, patchsize = (22, 14)),
    ),
)

density(μ, xs) = exp.(logdensityof.(Ref(μ), xs))

# Median and 90% band of `curves`, a vector of curves over `xs`
function band_and_median!(ax, xs, curves; color, label, kwargs...)
    q(p) = [quantile([c[i] for c in curves], p) for i in eachindex(xs)]
    band!(ax, xs, q(0.05), q(0.95); color = (color, 0.18))
    lines!(ax, xs, q(0.5); color, label, kwargs...)
end

legend_below!(fig, ax; row = 2, col = 1, kwargs...) =
    Legend(fig[row, col], ax; orientation = :horizontal, tellwidth = false, tellheight = true, kwargs...)

nothing # so that including this file shows no output

using Documenter
using Random
using Tilde
using StableRNGs

DocMeta.setdocmeta!(Tilde, :DocTestSetup, quote
    using Random
    using Tilde
    using StableRNGs
    using MeasureTheory
    Random.seed!(3)
end; recursive = true)

@testset "Doctests" begin
    doctest(Tilde)
end

@testset "README" begin
    readme = read(joinpath(pkgdir(Tilde), "README.md"), String)
    blocks = [m[1] for m in eachmatch(r"```julia\n(.*?)```"s, readme) if !occursin("Pkg.add", m[1])]
    @test length(blocks) > 1
    sandbox = Module(:README)
    for block in blocks
        @test (include_string(sandbox, block, "README.md"); true)
    end
end

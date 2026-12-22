using LowThrustCertify
using Test
using LinearAlgebra
using Random
using StaticArrays
import ForwardDiff

include("free_space_exact.jl")

@testset "LowThrustCertify" verbose = true begin
    include("test_aqua.jl")
    include("test_extremals.jl")
    include("test_shooting.jl")
    include("test_convex.jl")
end

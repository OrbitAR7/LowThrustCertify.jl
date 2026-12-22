# Shared setup for the scripts: paths, the published solutions, CSV output and
# the provenance line.

using LowThrustCertify
using StaticArrays, LinearAlgebra, Printf, Random, Dates, Pkg

# The scripts use Julia threads. An OpenMP build of OpenBLAS ignores
# `BLAS.set_num_threads` inside them, so set OMP_NUM_THREADS=1 as well when
# running one directly; reproduce_all.jl does.
BLAS.set_num_threads(1)

const ROOT = dirname(@__DIR__)
const RESULTS = joinpath(ROOT, "results")
const FIGURES = joinpath(RESULTS, "figures")
mkpath(FIGURES)

# Hecht & Botta (2023), arXiv:2302.04128. Tables 5 and 3: initial costates and fuel [kg].
const PUBLISHED_HALO = (
    (fuel = 35.34, λ0 = SVector(0.12603, -0.07665, -0.05635, 0.03999, -0.00518, -0.06410, 0.02236)),
    (fuel = 61.27, λ0 = SVector(-0.02195, 0.00659, 0.07490, -0.04314, 0.03615, 0.03842, 0.03489)),
    (fuel = 81.28, λ0 = SVector(-0.01486, 0.01215, -0.07936, 0.01015, 0.04457, 0.01256, 0.07632)),
)
const PUBLISHED_GTO = (
    (fuel = 140.0, revs = 4, λ0 = SVector(23.2524, 50.6272, -0.08489, -0.1546, 0.0706, -0.0002, 0.1385)),
    (fuel = 134.4, revs = 5, λ0 = SVector(15.6850, 33.0313, -0.0938, -0.1020, 0.0450, -0.0002, 0.1334)),
    (fuel = 139.1, revs = 6, λ0 = SVector(7.7397, 14.5669, -0.1239, -0.0466, 0.0180, -0.0001, 0.1535)),
    (fuel = 153.5, revs = 7, λ0 = SVector(1.1404, -0.6176, -0.1535, -0.0006, -0.0042, -0.0002, 0.1935)),
    (fuel = 178.5, revs = 8, λ0 = SVector(-9.4937, -25.2095, -0.2092, 0.0738, -0.0401, -0.0002, 0.2916)),
    (fuel = 219.7, revs = 9, λ0 = SVector(-24.3124, -60.4677, -0.2883, 0.1801, -0.0928, -0.0002, 0.5613)),
)

"Indirect solutions of the halo transfer, one per published solution, with dense output."
function halo_extremals(p)
    return map(PUBLISHED_HALO) do ref
        r = shoot(p, ref.λ0, 0.0)
        r.converged || error("the published $(ref.fuel) kg solution was not reproduced")
        propagate_extremal(p, r.λ0, 0.0; dense = true)
    end
end

"Write a vector of named tuples as CSV."
function write_csv(path, rows)
    open(path, "w") do io
        println(io, join(keys(rows[1]), ","))
        for r in rows
            cells = [x isa AbstractFloat ? @sprintf("%.8g", x) : string(x) for x in values(r)]
            any(contains(","), cells) && error("a value contains a comma: $cells")
            println(io, join(cells, ","))
        end
    end
    println("wrote ", relpath(path, ROOT))
end

"Read a CSV written by `write_csv` as a vector of Dict{String,String}."
function read_csv(path)
    lines = readlines(path)
    names = split(lines[1], ",")
    return [Dict(zip(names, split(l, ","))) for l in lines[2:end]]
end
num(row, name) = parse(Float64, row[name])

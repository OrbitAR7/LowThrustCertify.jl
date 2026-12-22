# Reproduce the published minimum-fuel solutions with indirect shooting.
# Writes results/benchmarks.csv.
#
# The halo transfer starts from the published costates, which are printed to five
# decimals. The published costates of the five-revolution transfer from GTO are
# too coarsely rounded for that, so it starts from random costates: the
# energy-optimal problem is solved first and followed to minimum fuel.
#
#   julia -t4 --project=scripts scripts/benchmarks.jl [seconds of random search]

include("common.jl")

# Random costates for a start deep in the Earth's gravity well. There the
# costates are close to a multiple k of the gradient of the orbital energy,
# λr = k ∇(energy)_r and λv = k v. Without that, almost every random start
# leaves the Earth-Moon region.
function energy_gradient_costates(rng, p)
    μ = p.field.μ
    r = p.x0[SVector(1, 2, 3)] + SVector(μ, 0, 0)
    v = p.x0[SVector(4, 5, 6)] + SVector(-p.x0[2], p.x0[1] + μ, 0)      # inertial velocity
    g = (1 - μ) * r / norm(r)^3
    k = 0.03 * (2rand(rng) - 1)
    s = 10.0^(-3.5 + 3rand(rng)) * max(abs(k), 1e-3)
    flat = SVector(1, 1, 0.02)                                          # the transfer is nearly planar
    return vcat(k * g + s * norm(g) * flat .* randn(rng, SVector{3}),
                k * v + s * norm(v) * flat .* randn(rng, SVector{3}), SVector(0.6rand(rng)))
end

# The Earth departure amplifies round-off: with costates near 60 and sensitivities
# near 1e7, a miss of 1e-9 is the floor in Float64. 1e-8 is 4 m and 0.01 mm/s.
const GTO_TOL = 1e-8

function gto_search(p, seconds)
    started = time()
    tries = Threads.Atomic{Int}(0)
    found, guard = SVector{7,Float64}[], ReentrantLock()
    Threads.@threads for w in 1:Threads.nthreads()
        rng = Xoshiro(100 + w)
        while time() - started < seconds
            # keep the best of 60 cheap propagations, then solve from it
            best, start = Inf, nothing
            for _ in 1:60
                λ = energy_gradient_costates(rng, p)
                e = propagate_extremal(p, λ, 1.0; reltol = 1e-7, abstol = 1e-7)
                e === nothing && continue
                miss = norm(shooting_residual(p, e))
                miss < best && ((best, start) = (miss, λ))
            end
            start === nothing && continue
            r = shoot(p, start, 1.0; maxiter = 40, tol = GTO_TOL)
            Threads.atomic_add!(tries, 1)
            r.converged && lock(() -> push!(found, r.λ0), guard)
        end
    end
    distinct = SVector{7,Float64}[]
    for λ in found
        any(q -> norm(q - λ) < 1e-3 * norm(λ), distinct) || push!(distinct, λ)
    end
    return distinct, length(found), tries[]
end

function main(seconds)
    rows = []
    p = l2_to_l1_halo()
    for ref in PUBLISHED_HALO
        r = shoot(p, ref.λ0, 0.0)
        push!(rows, (case = "L2 to L1 halo", published_kg = ref.fuel,
                     found_kg = r.converged ? fuel_kg(p, final_mass(r.extremal)) : NaN, miss = r.miss,
                     costate_difference = norm(r.λ0 - ref.λ0, Inf), start = "published costates"))
    end
    p = gto_to_l1_halo()
    energy, hits, tries = gto_search(p, seconds)
    println("energy-optimal GTO transfer: $hits of $tries random starts converged, $(length(energy)) distinct")
    fuel = Vector{Any}(undef, length(energy))
    Threads.@threads :dynamic for i in eachindex(energy)
        fuel[i] = energy_to_fuel(p, energy[i]; tol = GTO_TOL)
    end
    done = filter(r -> r.converged && r.extremal.ε == 0, fuel)
    println("$(length(done)) of $(length(energy)) followed to minimum fuel")
    for ref in PUBLISHED_GTO
        # matched on the costates, so that agreement in fuel is a result
        k = findfirst(r -> norm(r.λ0 - ref.λ0) < 1e-2 * norm(ref.λ0), done)
        r = k === nothing ? nothing : done[k]
        push!(rows, (case = "GTO to L1 halo ($(ref.revs) rev)", published_kg = ref.fuel,
                     found_kg = r === nothing ? NaN : fuel_kg(p, final_mass(r.extremal)),
                     miss = r === nothing ? NaN : r.miss,
                     costate_difference = r === nothing ? NaN : norm(r.λ0 - ref.λ0, Inf), start = "random"))
    end
    foreach(println, rows)
    write_csv(joinpath(RESULTS, "benchmarks.csv"), rows)
    write_csv(joinpath(RESULTS, "random_starts.csv"),
              [(case = "GTO to L1 halo, energy-optimal", converged = hits, tries = tries, distinct = length(energy),
                followed_to_minimum_fuel = length(done))])
end

main(isempty(ARGS) ? 240.0 : parse(Float64, ARGS[1]))

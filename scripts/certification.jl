# Check convex solutions of the L2 to L1 halo transfer against Pontryagin's
# conditions.
#
#   julia -t4 --project=scripts scripts/certification.jl mesh
#   julia -t4 --project=scripts scripts/certification.jl cold
#
# mesh: one run per published solution and mesh size, started from the sampled
#       indirect solution, so that only the mesh changes. Writes
#       results/mesh_sweep.csv.
# cold: random starting guesses that know nothing of the optimum (coast forward,
#       coast backward, blend at a random time with a random displacement).
#       Writes results/cold_starts.csv.

include("common.jl")

const P = l2_to_l1_halo()
const KNOWN = halo_extremals(P)
const MESHES = (10, 15, 20, 30, 40, 50, 60, 80, 100, 120, 160)
const COLD_MESHES = (30, 60)
const COLD_STARTS = 40
const MAXITER = 1000              # the 81.28 kg solution needs about 300 iterations or more
const SAME_WITHIN = 0.05         # same solution if within this of it everywhere [Earth-Moon distances]

path_distance(s, e) = maximum(norm(e.solution(s.times[k])[SVector(1, 2, 3)] - s.states[1:3, k])
                              for k in eachindex(s.times))

"Index of the published solution that `s` follows, or 0."
function which_known(s)
    d = [path_distance(s, e) for e in KNOWN]
    return minimum(d) < SAME_WITHIN ? argmin(d) : 0
end

function describe(s, c)
    r = c.shooting
    return (converged = s.converged, iterations = s.iterations, max_gap = s.defect, pull = s.pull,
            fuel_kg = fuel_kg(P, final_mass(s)), sign_agreement = c.sign_agreement,
            angle_rms_deg = c.angle_rms_deg, angle_max_deg = c.angle_max_deg,
            hamiltonian_spread = c.hamiltonian_spread, shooting_converged = r.converged,
            shooting_iterations = r.iterations,
            shooting_fuel_kg = r.converged ? fuel_kg(P, final_mass(r.extremal)) : NaN,
            distance = c.distance, certified = s.converged && c.certified, reason = s.reason)
end

function mesh_sweep()
    jobs = [(i, N) for N in reverse(MESHES) for i in eachindex(KNOWN)]
    rows = Vector{Any}(undef, length(jobs))
    Threads.@threads :greedy for j in eachindex(jobs)
        i, N = jobs[j]
        e = KNOWN[i]
        times = collect(range(0, P.tf, length = N + 1))
        s = solve_convex(P, times, sample_extremal(P, e, times)...; maxiter = MAXITER)
        c = certify(P, s)
        truth = reduce(hcat, [e.solution(t)[SVector{7}(8:14)] for t in times])
        rows[j] = (solution_kg = PUBLISHED_HALO[i].fuel, intervals = N, follows = which_known(s) == i,
                   extra_fuel_kg = fuel_kg(P, final_mass(s)) - fuel_kg(P, final_mass(e)),
                   costate_error = norm(c.costates[:, 1] - truth[:, 1]) / norm(truth[:, 1]),
                   describe(s, c)...)
        println(rows[j]); flush(stdout)
    end
    write_csv(joinpath(RESULTS, "mesh_sweep.csv"), sort(rows, by = r -> (r.solution_kg, r.intervals)))
end

function cold_starts()
    jobs = [(k, N) for N in COLD_MESHES for k in 1:COLD_STARTS]
    rows = Vector{Any}(undef, length(jobs))
    Threads.@threads :greedy for j in eachindex(jobs)
        k, N = jobs[j]
        rng = Xoshiro(k)                             # the same guesses on both meshes
        times = collect(range(0, P.tf, length = N + 1))
        guess = coast_blend(P, times; middle = 0.2 + 0.6rand(rng), width = 0.05 + 0.15rand(rng),
                            offset = 0.1 * randn(rng, SVector{3}))
        s = solve_convex(P, times, guess...; maxiter = MAXITER)
        w = which_known(s)
        rows[j] = (intervals = N, start = k, solution_kg = w == 0 ? NaN : PUBLISHED_HALO[w].fuel,
                   describe(s, certify(P, s))...)
        println(rows[j]); flush(stdout)
    end
    write_csv(joinpath(RESULTS, "cold_starts.csv"), rows)
end

"mesh" in ARGS && mesh_sweep()
"cold" in ARGS && cold_starts()

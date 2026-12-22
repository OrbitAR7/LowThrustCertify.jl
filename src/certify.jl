# Checking a convex solution against Pontryagin's necessary conditions.
#
# Units: nondimensional, as in `Transfer`; angles in degrees; fuel in kg.
#
# With exact integration inside each interval, stationarity of the discretized
# problem in the states gives μ_{k−1} = Φ_kᵀ μ_k for the multipliers of the
# dynamics, which is the costate equation itself. So the multipliers are the
# costates at the mesh points, with no scaling by the step. The two methods use
# costs that differ by a constant, 1 − m(tf) against −m(tf) with the mass flow
# charged directly, which shifts λm by one. docs/derivations.md has the details.

"""
    recover_costates(s)

Costates `[λr; λv; λm]` at all N+1 mesh points of a convex solution, in the
convention of `extremal_rate` (final λm = 0).
"""
function recover_costates(s::ConvexSolution)
    shift = SVector(0.0, 0, 0, 0, 0, 0, 1.0)
    first = s.initial_transition' * _z(s.multipliers, 1) + shift
    return hcat(first, s.multipliers .+ shift)
end

"""
    Certificate

How well a convex solution satisfies the necessary conditions.

- `costates`: recovered costates, 7×(N+1)
- `switching`: switching function at the middle of each interval
- `sign_agreement`: fraction of the intervals that are fully on or fully off
  where the switching function has the matching sign
- `angle_rms_deg`, `angle_max_deg`: angle between the thrust and −λv at the
  middle of the intervals with thrust
- `hamiltonian_spread`: standard deviation of the Hamiltonian over the
  intervals, divided by the standard deviation of its gravity part
- `shooting`: indirect solution started from the recovered initial costates
- `distance`: largest position difference between the two trajectories at the
  mesh points, or `Inf` if shooting failed
- `extra_fuel_kg`: fuel of the convex solution minus that of the indirect one
- `certified`: shooting converged and stayed on the same trajectory
"""
struct Certificate
    costates::Matrix{Float64}
    switching::Vector{Float64}
    sign_agreement::Float64
    angle_rms_deg::Float64
    angle_max_deg::Float64
    hamiltonian_spread::Float64
    shooting::ShootingResult
    distance::Float64
    extra_fuel_kg::Float64
    certified::Bool
end

"""
    certify(p, s; same_within=0.05, tol=1e-10)

Check the convex solution `s` against the necessary conditions, then start
indirect shooting at ε = 0 from its recovered costates. The two trajectories
count as the same solution when they stay within `same_within` (in units of the
Earth-Moon distance) of each other at every mesh point. That test is needed:
shooting can converge to a different extremal than the one it was started from.
"""
function certify(p::Transfer, s::ConvexSolution; same_within::Real = 0.05, tol::Real = 1e-10)
    λ = recover_costates(s)
    N = length(s.level)
    S, angle, H, gravity = zeros(N), Float64[], zeros(N), zeros(N)
    agree = counted = 0
    for k in 1:N
        w, σ = _w(s.thrust, k), s.level[k]
        q = propagate_interval(p, _z(s.states, k), w, σ, (s.times[k+1] - s.times[k]) / 2)
        q === nothing && error("interval $k of the convex solution could not be integrated")
        z, Φ, _ = q
        # half an interval of the adjoint equation, in the shifted convention
        l = Φ' \ (_z(λ, k) - SVector(0.0, 0, 0, 0, 0, 0, 1.0))
        λx, λv, λm = l[SVector{6}(1:6)], l[SVector(4, 5, 6)], l[7] + 1
        x, m = z[SVector{6}(1:6)], z[7]
        S[k] = 1 - p.c * norm(λv) / m - λm
        gravity[k] = dot(λx, drift(p.field, x))
        H[k] = gravity[k] + dot(λv, w) / m + (1 - λm) * σ / p.c
        u = σ / p.tmax
        if u > 0.99 || u < 0.01
            counted += 1
            agree += (u > 0.99) == (S[k] < 0)
        end
        if u > 0.01
            push!(angle, acosd(clamp(-dot(w, λv) / (norm(w) * norm(λv)), -1, 1)))
        end
    end
    spread(v) = sqrt(sum(abs2, v .- sum(v) / N) / N)
    r = shoot(p, _z(λ, 1), 0.0; tol)
    distance, extra = Inf, NaN
    if r.converged
        e = propagate_extremal(p, r.λ0, 0.0; dense = true)
        distance = maximum(norm(_r(_state(e.solution(s.times[k]))) - _r(_z(s.states, k))) for k in 1:N+1)
        extra = fuel_kg(p, final_mass(s)) - fuel_kg(p, final_mass(e))
    end
    return Certificate(λ, S, counted == 0 ? NaN : agree / counted,
                       isempty(angle) ? NaN : sqrt(sum(abs2, angle) / length(angle)),
                       isempty(angle) ? NaN : maximum(angle), spread(H) / spread(gravity), r, distance, extra,
                       r.converged && distance < same_within)
end

# Direct solution by sequential convex programming.
#
# Units: nondimensional, as in `Transfer`. The state is z = [r; v; m]. The
# control on each interval is a constant thrust vector w and a bound σ on its
# size, so that
#   v̇ = g(r) + h(v) + w/m,   ṁ = −σ/c,   ‖w‖ ≤ σ ≤ T
# The thrust limit is then a second-order cone and the only nonconvexity left is
# the dynamics. Intervals are joined by multiple shooting with integrated
# transition matrices, so a solution with zero defects obeys the equations of
# motion to integration accuracy and is flyable as it stands, whatever the mesh.

"""
    ConvexSolution

Result of `solve_convex`.

- `times`: the N+1 mesh points
- `states`: 7×(N+1), position, velocity and mass at the mesh points
- `thrust`: 3×N thrust vectors; `level`: their N bounds σ
- `multipliers`: 7×N multipliers of the dynamics constraints
- `initial_transition`: 7×7 transition matrix of the first interval
- `defect`: largest gap between intervals
- `pull`: largest gradient the step penalty still exerts, zero at an exact
  stationary point
- `converged`, `iterations`, `reason`
"""
struct ConvexSolution
    times::Vector{Float64}
    states::Matrix{Float64}
    thrust::Matrix{Float64}
    level::Vector{Float64}
    multipliers::Matrix{Float64}
    initial_transition::SMatrix{7,7,Float64,49}
    defect::Float64
    pull::Float64
    converged::Bool
    iterations::Int
    reason::String
end

final_mass(s::ConvexSolution) = s.states[7, end]

# z, ∂z/∂z(start) and ∂z/∂(w, σ) side by side, 7×12
function _interval_rate(Z::SMatrix{7,12}, p::Transfer, w, σ)
    x, m = Z[SVector(1, 2, 3, 4, 5, 6), 1], Z[7, 1]
    f = drift(p.field, x) + vcat(zero(w), w / m)
    A = drift_jacobian(p.field, x)
    Mx = Z[SVector(1, 2, 3, 4, 5, 6), SVector{11}(2:12)]
    Mm = Z[SVector(7), SVector{11}(2:12)]
    dx = A * Mx - vcat(zero(w), w / m^2) * Mm
    B = SMatrix{6,11}(ntuple(k -> ((j, i) = divrem(k - 1, 6); i >= 3 && j == i + 4 ? 1 / m : 0.0), Val(66)))
    dm = SMatrix{1,11}(ntuple(j -> j == 11 ? -1 / p.c : 0.0, Val(11)))
    return hcat(vcat(f, SVector(-σ / p.c)), vcat(dx + B, dm))
end

const _INTERVAL_START = hcat(zero(SVector{7,Float64}), SMatrix{7,7}(1.0I), zero(SMatrix{7,4,Float64}))

"""
    propagate_interval(p, z, w, σ, h)

End state, transition matrix (7×7) and control sensitivity (7×4, for `[w; σ]`)
after a time `h` with constant thrust `w` and mass flow `σ/c`. Returns `nothing`
if the integration fails.
"""
function propagate_interval(p::Transfer, z::SVector{7}, w::SVector{3}, σ::Real, h::Real; tol::Real = 1e-12)
    Z0 = hcat(z, _INTERVAL_START[:, SVector{11}(2:12)])
    prob = ODEProblem((Z, _, t) -> _interval_rate(Z, p, w, σ), Z0, (0.0, Float64(h)))
    sol = with_logger(NullLogger()) do
        solve(prob, Vern9(); reltol = tol, abstol = tol, maxiters = 2000, save_everystep = false, dense = false)
    end
    (sol.retcode == ReturnCode.Success && all(isfinite, sol.u[end])) || return nothing
    Z = sol.u[end]
    return Z[:, 1], Z[:, SVector{7}(2:8)], Z[:, SVector{4}(9:12)]
end

_z(X, k) = SVector{7}(ntuple(i -> X[i, k], Val(7)))
_w(W, k) = SVector{3}(ntuple(i -> W[i, k], Val(3)))

function _linearize(p, times, X, W, σ)
    N = length(σ)
    out = Vector{Tuple{SVector{7,Float64},SMatrix{7,7,Float64,49},SMatrix{7,4,Float64,28}}}(undef, N)
    for k in 1:N
        q = propagate_interval(p, _z(X, k), _w(W, k), σ[k], times[k+1] - times[k])
        q === nothing && return nothing
        out[k] = q
    end
    return out
end

_defects(lin, X) = reduce(hcat, [lin[k][1] - _z(X, k + 1) for k in eachindex(lin)])

# Hessian (11×11, in z, w and σ) of μ·F over one interval, from central
# differences of its exact gradient [Φᵀμ; Bᵀμ].
function _interval_hessian(p, z, w, σ, h, μ)
    δ = 1e-5
    function gradient(v)
        q = propagate_interval(p, z + v[SVector{7}(1:7)], w + v[SVector(8, 9, 10)], σ + v[11], h)
        q === nothing && return nothing
        return vcat(q[2]' * μ, q[3]' * μ)
    end
    H = zeros(11, 11)
    for i in 1:11
        v = SVector{11}(ntuple(j -> j == i ? δ : 0.0, Val(11)))
        a, b = gradient(v), gradient(-v)
        (a === nothing || b === nothing) && return nothing
        H[:, i] = (a - b) / 2δ
    end
    return (H + H') / 2
end

# Curvature of the Lagrangian as a function of the 4N controls alone, with the
# states eliminated through the linearized dynamics and negative eigenvalues
# dropped so that the subproblem stays convex. Returned as L with curvature L Lᵀ.
function _control_curvature(p, times, lin, X, W, σ, multipliers)
    N = length(σ)
    R = zeros(4N, 4N)
    S = zeros(7, 4N)
    for k in 1:N
        H = _interval_hessian(p, _z(X, k), _w(W, k), σ[k], times[k+1] - times[k], _z(multipliers, k))
        H === nothing && return nothing
        G = zeros(11, 4N)
        G[1:7, :] = S
        for i in 1:4
            G[7+i, 4(k-1)+i] = 1
        end
        mul!(R, G', H * G, 1.0, 1.0)
        _, Φ, B = lin[k]
        S = Matrix(Φ) * S
        S[:, 4k-3:4k] += Matrix(B)
    end
    E = eigen(Symmetric(R))
    keep = findall(>(1e-7 * max(maximum(E.values), 0.0) + 1e-12), E.values)
    return E.vectors[:, keep] * Diagonal(sqrt.(E.values[keep]))
end

_controls(W, σ) = vec(vcat(W, σ'))

# One convex subproblem about (X̄, W̄, σ̄). The linearized dynamics carry an L1
# penalty; the step carries the curvature L Lᵀ (in the controls) and the
# penalty ρ/2 ‖step‖². `shift` adds a known linearization error to the dynamics.
function _subproblem(p, times, lin, X̄, W̄, σ̄, L, ρ, weight; shift = zeros(7, length(σ̄)))
    N = length(σ̄)
    h = diff(times)
    model = Model(Clarabel.Optimizer)
    set_silent(model)
    for name in ("tol_gap_abs", "tol_gap_rel", "tol_feas")
        set_attribute(model, name, 1e-11)
    end
    @variable(model, X[1:7, 1:N+1])
    @variable(model, W[1:3, 1:N])
    @variable(model, 0 <= σ[1:N] <= p.tmax)
    @variable(model, up[1:7, 1:N] >= 0)
    @variable(model, dn[1:7, 1:N] >= 0)
    @constraint(model, X[:, 1] .== [p.x0; 1.0])
    @constraint(model, X[1:6, N+1] .== p.xf)
    @constraint(model, [k = 1:N], [σ[k]; W[:, k]] in SecondOrderCone())
    dynamics = Matrix{ConstraintRef}(undef, 7, N)
    for k in 1:N
        F, Φ, B = lin[k]
        e = F - Φ * _z(X̄, k) - B * vcat(_w(W̄, k), σ̄[k])
        for i in 1:7
            dynamics[i, k] = @constraint(model,
                X[i, k+1] - sum(Φ[i, j] * X[j, k] for j in 1:7) - sum(B[i, j] * W[j, k] for j in 1:3) -
                B[i, 4] * σ[k] - up[i, k] + dn[i, k] == e[i] + shift[i, k])
        end
    end
    step = @expression(model, sum((X[i, k] - X̄[i, k])^2 for i in 1:6, k in 2:N) / N +
                              sum(h[k] * (W[i, k] - W̄[i, k])^2 for i in 1:3, k in 1:N))
    r = size(L, 2)
    @variable(model, y[1:r])
    Ū = _controls(W̄, σ̄)
    U = [i == 4 ? σ[k] : W[i, k] for i in 1:4, k in 1:N][:]
    @constraint(model, y .== L' * (U .- Ū))
    @objective(model, Min, -X[7, N+1] + weight * (sum(up) + sum(dn)) + ρ / 2 * step + sum(y .^ 2; init = 0.0) / 2)
    optimize!(model)
    termination_status(model) in (OPTIMAL, ALMOST_OPTIMAL) || return nothing
    Xs, Ws, σs = value.(X), value.(W), value.(σ)
    # gradient of the two step terms, in units of the costates
    δU = _controls(Ws, σs) - Ū
    pull_u = reshape(L * (L' * δU), 4, N) ./ h'
    pull_u[1:3, :] += ρ * (Ws - W̄)
    pull_x = ρ / N * (Xs[1:6, 2:N] - X̄[1:6, 2:N])
    # JuMP's sign convention makes these the multipliers μ of μ·(F − x_{k+1})
    return (X = Xs, W = Ws, σ = σs, multipliers = dual.(dynamics),
            model_cost = -Xs[7, N+1] + weight * (sum(value.(up)) + sum(value.(dn))) + sum(abs2, L' * δU) / 2,
            pull = max(maximum(abs, pull_u), maximum(abs, pull_x; init = 0.0)))
end

"""
    solve_convex(p, times, X, W, σ; weight=10, stiffness=1, maxiter=200, defect_tol=1e-9, pull_tol=1e-6)

Sequential convex programming from the guess `X` (7×(N+1) states), `W` (3×N
thrust vectors) and `σ` (N thrust levels) on the mesh `times`.

Each iteration linearizes the dynamics about the current point and solves a
second-order cone program. Gaps between intervals carry the L1 penalty `weight`,
which is lowered to 1.5 times the largest multiplier once the gaps are small
and raised again if the iterates settle with gaps left.
The step carries two quadratic terms: the convex part of the Lagrangian's
curvature, and `ρ/2 ‖step‖²` with ρ starting at `stiffness` and adapted to the
ratio of real to predicted decrease. A step that falls short of its prediction
gets a second-order correction first. Neither quadratic term has a gradient at a fixed point, so
fixed points are exactly the stationary points of the discretized problem.

Converged means the gaps are below `defect_tol` and the gradient of the step
terms is below `pull_tol`. That gradient, in the units of the costates, is what
separates the multipliers from those of the discretized problem itself.
"""
function solve_convex(p::Transfer, times::AbstractVector, X::AbstractMatrix, W::AbstractMatrix, σ::AbstractVector;
                      weight::Real = 10.0, stiffness::Real = 1.0, maxiter::Integer = 200,
                      defect_tol::Real = 1e-9, pull_tol::Real = 1e-6, curvature::Bool = true,
                      verbose::Bool = false)
    # Final mass is worth 1, so below that a gap in mass costs less than it gains
    # and the subproblem has no lower bound.
    weight > 1 || throw(ArgumentError("weight must be above 1, the value of final mass in the cost"))
    times = collect(Float64, times)
    X, W, σ = Matrix{Float64}(X), Matrix{Float64}(W), Vector{Float64}(σ)
    X[:, 1] = [p.x0; 1.0]
    X[1:6, end] = p.xf
    N = length(σ)
    lin = _linearize(p, times, X, W, σ)
    lin === nothing && error("the initial guess could not be integrated")
    gaps(lin, X) = sum(abs, _defects(lin, X))
    cost(lin, X) = -X[7, end] + weight * gaps(lin, X)
    J, ρ = cost(lin, X), Float64(stiffness)
    multipliers, pull = fill(NaN, 7, N), Inf
    flat = zeros(4N, 0)
    L = flat
    finish(ok, k, why) = ConvexSolution(times, X, W, σ, multipliers, lin[1][2], maximum(abs, _defects(lin, X)),
                                        pull, ok, k, why)
    for k in 1:maxiter
        s = _subproblem(p, times, lin, X, W, σ, L, ρ, weight)
        s === nothing && return finish(false, k, "the convex solver failed")
        predicted = J - s.model_cost
        trial = _linearize(p, times, s.X, s.W, s.σ)
        Jt = trial === nothing ? Inf : cost(trial, s.X)
        if trial !== nothing && J - Jt < 0.9 * predicted
            # Second-order correction. The step leaves gaps that are second order
            # in its length, and the penalty charges for them far above their
            # worth. Solving again with those gaps fed back removes most of them.
            left = reduce(hcat, [trial[i][1] - lin[i][1] - lin[i][2] * (_z(s.X, i) - _z(X, i)) -
                                 lin[i][3] * vcat(_w(s.W, i) - _w(W, i), s.σ[i] - σ[i]) for i in 1:N])
            c = _subproblem(p, times, lin, X, W, σ, L, ρ, weight; shift = left)
            corrected = c === nothing ? nothing : _linearize(p, times, c.X, c.W, c.σ)
            if corrected !== nothing && cost(corrected, c.X) < Jt
                s, trial, Jt = c, corrected, cost(corrected, c.X)
            end
        end
        verbose && println((k, weight = weight, J = J, predicted = predicted, actual = J - Jt, ρ = ρ, pull = s.pull,
                            defect = maximum(abs, _defects(lin, X)), rank = size(L, 2)))
        # Close to a solution the change in cost drops below the tolerance of the
        # convex solver, and the size of the step decides instead.
        ratio = predicted < 1e-9 && Jt - J < 1e-9 ? (s.pull < pull ? 1.0 : 0.3) : (J - Jt) / predicted
        if ratio > 0.05
            X, W, σ, lin, J = s.X, s.W, s.σ, trial, Jt
            multipliers, pull = s.multipliers, s.pull
            if pull < pull_tol && maximum(abs, _defects(lin, X)) < defect_tol
                return finish(true, k, "converged")
            end
            # An exact penalty only has to exceed the largest multiplier. Any more
            # than that charges second-order gaps above their worth and slows the
            # last iterations, so the weight comes down once the gaps are small.
            if maximum(abs, _defects(lin, X)) < 1e-4
                needed = 1.5 * max(maximum(abs, multipliers), 1.0)
                needed < weight && (weight = needed; J = cost(lin, X))
            end
            # The penalty holds every multiplier within ±weight. If one sits at that
            # bound and the iterates have settled with gaps left, the weight is too
            # small to close them.
            if pull < 1e-4 && maximum(abs, _defects(lin, X)) > defect_tol &&
               maximum(abs, multipliers) > 0.99 * weight
                weight > 1e4 && return finish(false, k, "the gaps cannot be closed from this guess")
                weight *= 3
                J = cost(lin, X)
            end
            if curvature && maximum(abs, _defects(lin, X)) < 1e-2
                M = _control_curvature(p, times, lin, X, W, σ, multipliers)
                L = M === nothing ? flat : M
            end
        end
        ρ = ratio < 0.05 ? 4ρ : ratio < 0.4 ? 2ρ : ratio > 0.8 ? max(ρ / 3, 1e-6) : ρ
        ρ > 1e8 && return finish(false, k, "no step improves the solution")
    end
    return finish(false, maxiter, "ran out of iterations")
end

"""
    coast_blend(p, times; middle=0.5, width=0.1, offset=(0, 0, 0))

Starting guess with no thrust: coast forward from the start and backward from
the target, and pass from one to the other with a smooth weight centred at the
fraction `middle` of the flight. `offset` displaces the path around that point,
fading over the same `width`.
"""
function coast_blend(p::Transfer, times::AbstractVector; middle::Real = 0.5, width::Real = 0.1,
                     offset = (0.0, 0.0, 0.0))
    f(x, _, t) = drift(p.field, x)
    coast(x, span) = solve(ODEProblem(f, x, span), Vern9(); reltol = 1e-10, abstol = 1e-10)
    ahead, back = coast(p.x0, (0.0, p.tf)), coast(p.xf, (p.tf, 0.0))
    N = length(times) - 1
    X = ones(7, N + 1)
    for (k, t) in enumerate(times)
        τ = (t / p.tf - middle) / width
        s = (1 + tanh(τ)) / 2
        X[1:6, k] = (1 - s) * ahead(t) + s * back(t)
        X[1:3, k] += exp(-τ^2 / 2) * collect(offset)
    end
    return X, zeros(3, N), zeros(N)
end

"""
    sample_extremal(p, e, times)

Starting guess taken from an indirect solution `e` integrated with `dense=true`:
its states at the mesh points, and its thrust averaged over each interval.
"""
function sample_extremal(p::Transfer, e::Extremal, times::AbstractVector)
    N = length(times) - 1
    X = reduce(hcat, [Vector(_state(e.solution(t))[SVector{7}(1:7)]) for t in times])
    W, σ = zeros(3, N), zeros(N)
    M = 20
    for k in 1:N, j in 1:M
        y = _state(e.solution(times[k] + (j - 0.5) / M * (times[k+1] - times[k])))
        S = switching_function(p, y)
        u = throttle(S, e.ε, throttle_mode(S, switching_rate(p, y), e.ε)) * p.tmax
        W[:, k] -= u * _λv(y) / norm(_λv(y)) / M
        σ[k] += u / M
    end
    return X, W, σ
end

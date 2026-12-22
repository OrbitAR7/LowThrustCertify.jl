# Indirect single shooting: find initial costates whose extremal reaches the
# target state with a free final mass.
#
# Units: nondimensional, as in `Transfer`.

mutable struct _Branch
    ε::Float64
    mode::Throttle
    switches::Vector{Float64}
end

"""
    Extremal

An integrated extremal.

- `y0`, `yf`: extended state at both ends
- `ε`: homotopy parameter, 0 for minimum fuel
- `switches`: times at which the throttle law changes branch
- `sensitivity`: ∂yf/∂λ0 (14×7), or `nothing` if it was not requested
- `solution`: the dense ODE solution, or `nothing`
"""
struct Extremal{S}
    y0::SVector{14,Float64}
    yf::SVector{14,Float64}
    ε::Float64
    switches::Vector{Float64}
    sensitivity::Union{Nothing,SMatrix{14,7,Float64,98}}
    solution::S
end

"Final mass of an extremal, as a fraction of the initial mass."
final_mass(e::Extremal) = e.yf[7]

_state(Y::SVector{14}) = Y
_state(Y::SMatrix{14,8}) = Y[:, 1]

_rate(y::SVector{14}, p, b) = extremal_rate(p, y, b.ε, b.mode)
function _rate(Y::SMatrix{14,8}, p, b)
    y = Y[:, 1]
    M = extremal_jacobian(p, y, b.ε, b.mode) * Y[:, SVector(2, 3, 4, 5, 6, 7, 8)]
    return hcat(extremal_rate(p, y, b.ε, b.mode), M)
end

# At ε = 0 the throttle jumps, and so do the sensitivities: a perturbation moves
# the switch by δt = −(∇S·δy)/Ṡ, which leaves δy⁺ = δy⁻ + (ẏ⁺ − ẏ⁻)(∇S·δy)/Ṡ.
_jump(y::SVector{14}, p, before, after) = y
function _jump(Y::SMatrix{14,8}, p, before, after)
    y = Y[:, 1]
    Δ = extremal_rate(p, y, 0.0, after) - extremal_rate(p, y, 0.0, before)
    M = Y[:, SVector(2, 3, 4, 5, 6, 7, 8)]
    return hcat(y, M + Δ * (switching_gradient(p, y)' * M) / switching_rate(p, y))
end

function _switch!(integrator, p, threshold)
    b = integrator.p
    y = _state(integrator.u)
    rising = switching_rate(p, y) > 0
    before = b.mode
    after = b.ε == 0 ? (rising ? OFF : FULL) :
            threshold > 0 ? (rising ? OFF : PARTIAL) : (rising ? PARTIAL : FULL)
    if after != before
        b.ε == 0 && (integrator.u = _jump(integrator.u, p, before, after))
        b.mode = after
        push!(b.switches, integrator.t)
    end
    return nothing
end

"""
    propagate_extremal(p, λ0, ε; sensitivity=false, dense=false, reltol=1e-12, abstol=1e-12)

Integrate the extremal with initial costates `λ0 = [λr; λv; λm]` over the whole
flight time with Vern9, stopping exactly at each change of the throttle law.
Returns an `Extremal`, or `nothing` if the trajectory could not be integrated
to the end (it hit a primary, or ran out of steps).
"""
function propagate_extremal(p::Transfer, λ0::AbstractVector, ε::Real; sensitivity::Bool = false,
                            dense::Bool = false, reltol::Real = 1e-12, abstol::Real = 1e-12,
                            maxiters::Integer = 4_000)
    y0 = vcat(p.x0, SVector(1.0), SVector{7,Float64}(λ0))
    b = _Branch(ε, throttle_mode(switching_function(p, y0), switching_rate(p, y0), ε), Float64[])
    Y0 = sensitivity ? hcat(y0, vcat(zero(SMatrix{7,7,Float64}), SMatrix{7,7}(1.0I))) : y0
    thresholds = ε == 0 ? (0.0,) : (Float64(ε), -Float64(ε))
    events = map(thresholds) do s
        ContinuousCallback((Y, t, i) -> switching_function(p, _state(Y)) - s, i -> _switch!(i, p, s);
                           save_positions = (dense, dense))
    end
    prob = ODEProblem((Y, b, t) -> _rate(Y, p, b), Y0, (0.0, p.tf), b)
    # the solver's warnings are silenced because a failure is returned, not hidden
    sol = with_logger(NullLogger()) do
        # Lazy interpolation would evaluate its extra stages after the solve, with
        # the throttle branch of the last arc instead of the one in force.
        solve(prob, Vern9(lazy = false); reltol, abstol, maxiters, callback = CallbackSet(events...),
              dense, save_everystep = dense)
    end
    sol.retcode == ReturnCode.Success || return nothing
    Yf = sol.u[end]
    all(isfinite, Yf) || return nothing
    M = sensitivity ? Yf[:, SVector(2, 3, 4, 5, 6, 7, 8)] : nothing
    return Extremal(y0, _state(Yf), Float64(ε), b.switches, M, dense ? sol : nothing)
end

"Miss at the final time: position, velocity and the final mass costate."
function shooting_residual(p::Transfer, e::Extremal)
    y = e.yf
    return vcat(_x(y) - p.xf, SVector(y[14]))
end

"Derivative of `shooting_residual` with respect to the initial costates."
shooting_jacobian(e::Extremal) = e.sensitivity[SVector(1, 2, 3, 4, 5, 6, 14), :]

"""
    ShootingResult

Outcome of `shoot`: whether it converged, the costates reached, the largest
component of the final miss, the iteration count, and the extremal.
"""
struct ShootingResult
    converged::Bool
    λ0::SVector{7,Float64}
    miss::Float64
    iterations::Int
    extremal::Union{Nothing,Extremal}
end

"""
    shoot(p, λ0, ε; tol=1e-10, maxiter=60)

Solve for the initial costates by the Levenberg-Marquardt method with the exact
sensitivities. Converged means every component of the miss is below `tol`.
"""
function shoot(p::Transfer, λ0::AbstractVector, ε::Real; tol::Real = 1e-10, maxiter::Integer = 60,
               reltol::Real = 1e-12, abstol::Real = 1e-12)
    λ = SVector{7,Float64}(λ0)
    e = propagate_extremal(p, λ, ε; sensitivity = true, reltol, abstol)
    e === nothing && return ShootingResult(false, λ, Inf, 0, nothing)
    R = shooting_residual(p, e)
    damping, growth = 1e-6, 4.0
    for k in 1:maxiter
        norm(R, Inf) < tol && return ShootingResult(true, λ, norm(R, Inf), k - 1, e)
        J = shooting_jacobian(e)
        D = Diagonal(max.(vec(sqrt.(sum(abs2, J, dims = 1))), 1e-12))
        improved = false
        while damping < 1e8
            δ = -(vcat(Matrix(J), sqrt(damping) * Matrix(D)) \ vcat(Vector(R), zeros(7)))
            trial = propagate_extremal(p, λ + SVector{7}(δ), ε; reltol, abstol)
            if trial !== nothing && norm(shooting_residual(p, trial)) < norm(R)
                # the sensitivities cost about ten times the trajectory, so they
                # are computed for accepted steps only
                full = propagate_extremal(p, λ + SVector{7}(δ), ε; sensitivity = true, reltol, abstol)
                full === nothing && break
                λ, e = λ + SVector{7}(δ), full
                R = shooting_residual(p, e)
                damping = max(damping / 10, 1e-16)
                growth = 4.0
                improved = true
                break
            end
            damping *= growth
            growth *= 2
        end
        improved || return ShootingResult(norm(R, Inf) < tol, λ, norm(R, Inf), k, e)
    end
    return ShootingResult(norm(R, Inf) < tol, λ, norm(R, Inf), maxiter, e)
end

"""
    energy_to_fuel(p, λ0; first=1.0, last=0.0, factor=0.5, smallest=1e-4)

Follow a solution from `ε = first` down to `ε = last`, multiplying ε by `factor`
each time. A step that fails is retried from the last solution with a smaller
reduction. Returns the last `ShootingResult`; `converged` is false if the path
could not be followed to the end.
"""
function energy_to_fuel(p::Transfer, λ0::AbstractVector; first::Real = 1.0, last::Real = 0.0,
                        factor::Real = 0.5, smallest::Real = 1e-4, kwargs...)
    current = shoot(p, λ0, first; kwargs...)
    current.converged || return current
    ε, f = Float64(first), Float64(factor)
    while ε > last
        next = ε * f
        next < smallest && (next = Float64(last))
        trial = shoot(p, current.λ0, next; maxiter = 25, kwargs...)
        if trial.converged
            current, ε, f = trial, next, max(f^1.5, 0.2)
        else
            f = sqrt(f)
            f > 0.995 && return ShootingResult(false, current.λ0, current.miss, current.iterations, current.extremal)
        end
    end
    return current
end

"""
    random_costates(rng)

Initial costates for a random start. Eight numbers are drawn uniformly on the
unit sphere, the last being the multiplier of the cost, as in the normalization
of Jiang, Baoyin & Li (2012); dividing by it gives costates in the units used
here. The cost multiplier and λm are taken positive.
"""
function random_costates(rng)
    v = randn(rng, SVector{8,Float64})
    v /= norm(v)
    return SVector(v[1], v[2], v[3], v[4], v[5], v[6], abs(v[7])) / abs(v[8])
end

# State and costate equations of the minimum-fuel problem.
#
# Units: nondimensional, as in `Transfer`. The extended state is
# y = [r; v; m; λr; λv; λm], an SVector{14}.
#
# Cost, with the energy-to-fuel homotopy of Bertrand & Epenoy (2002):
#   J = (T/c) ∫ [u − ε u (1 − u)] dt,   ε from 1 (energy) to 0 (fuel)
# Pontryagin's principle gives thrust along −λv, and with the switching function
#   S = 1 − c‖λv‖/m − λm
# throttle u = 0 for S > ε, u = 1 for S < −ε and u = (ε − S)/(2ε) in between.
# docs/derivations.md has the derivation.

"Which branch of the throttle law is active."
@enum Throttle OFF PARTIAL FULL

_r(y) = SVector(y[1], y[2], y[3])
_x(y) = SVector(y[1], y[2], y[3], y[4], y[5], y[6])
_λr(y) = SVector(y[8], y[9], y[10])
_λv(y) = SVector(y[11], y[12], y[13])
_λx(y) = SVector(y[8], y[9], y[10], y[11], y[12], y[13])

"Switching function S = 1 − c‖λv‖/m − λm. The engine is on where S < 0."
switching_function(p::Transfer, y) = 1 - p.c * norm(_λv(y)) / y[7] - y[14]

"Time derivative of the switching function. It does not depend on the throttle."
switching_rate(p::Transfer, y) = p.c * dot(_λv(y), _λr(y)) / (y[7] * norm(_λv(y)))

"Throttle in [0, 1] from the switching function."
function throttle(S, ε, mode::Throttle)
    mode == OFF && return zero(S)
    mode == FULL && return one(S)
    return (ε - S) / (2ε)
end

"Branch of the throttle law for the switching function `S` and its rate `Ṡ`."
function throttle_mode(S, Ṡ, ε)
    S > ε && return OFF
    S < -ε && return FULL
    ε > 0 && return PARTIAL
    return Ṡ > 0 ? OFF : FULL            # S = 0 exactly at ε = 0
end

"""
    extremal_rate(p, y, ε, mode)

Time derivative of the extended state on one branch of the throttle law.
"""
function extremal_rate(p::Transfer, y::SVector{14}, ε, mode::Throttle)
    x, m, λv = _x(y), y[7], _λv(y)
    u = throttle(switching_function(p, y), ε, mode)
    L = norm(λv)
    a = drift(p.field, x) - vcat(zero(λv), λv) * (u * p.tmax / (m * L))
    λ̇ = -(drift_jacobian(p.field, x)' * _λx(y))
    return vcat(a, SVector(-u * p.tmax / p.c), λ̇, SVector(-L * u * p.tmax / m^2))
end

"Gradient of the switching function with respect to the extended state."
function switching_gradient(p::Transfer, y::SVector{14,T}) where {T}
    m, λv = y[7], _λv(y)
    L = norm(λv)
    gv = -p.c / (m * L) * λv
    return SVector{14}(ntuple(Val(14)) do i
        i == 7 ? p.c * L / m^2 : 11 <= i <= 13 ? gv[i-10] : i == 14 ? -one(T) : zero(T)
    end)
end

"""
    extremal_jacobian(p, y, ε, mode)

14×14 Jacobian of `extremal_rate` on one branch of the throttle law.
"""
function extremal_jacobian(p::Transfer, y::SVector{14,T}, ε, mode::Throttle) where {T}
    x, m, λv = _x(y), y[7], _λv(y)
    L = norm(λv)
    n = λv / L
    u = throttle(switching_function(p, y), ε, mode)
    A = drift_jacobian(p.field, x)
    k = u * p.tmax / m
    dn = (SMatrix{3,3}(1.0I) - n * n') / L            # ∂n/∂λv
    J = zero(MMatrix{14,14,T})
    # gravity and the frame, throttle held fixed
    @inbounds for j in 1:6, i in 1:6
        J[i, j] = A[i, j]
        J[7+i, 7+j] = -A[j, i]
    end
    H = gravity_hessian(p.field, _r(y), λv)
    @inbounds for j in 1:3, i in 1:3
        J[7+i, j] = -H[i, j]
        J[3+i, 10+j] = -k * dn[i, j]
    end
    @inbounds for i in 1:3
        J[3+i, 7] = k * n[i] / m
        J[14, 10+i] = -k * n[i] / m
    end
    J[14, 7] = 2L * k / m^2
    # throttle varying through S on the partial branch
    if mode == PARTIAL
        dudS = -1 / (2ε)
        ∇S = switching_gradient(p, y)
        fu = vcat(zero(n), -p.tmax / m * n, SVector(-p.tmax / p.c), zero(_λx(y)), SVector(-L * p.tmax / m^2))
        J .+= (fu * dudS) * ∇S'
    end
    return SMatrix{14,14}(J)
end

"""
    hamiltonian(p, y, ε, mode)

Hamiltonian of the smoothed problem. It is constant along an extremal because
the problem does not depend on time.
"""
function hamiltonian(p::Transfer, y::SVector{14}, ε, mode::Throttle)
    S = switching_function(p, y)
    u = throttle(S, ε, mode)
    return dot(_λx(y), drift(p.field, _x(y))) + p.tmax / p.c * u * (S - ε + ε * u)
end

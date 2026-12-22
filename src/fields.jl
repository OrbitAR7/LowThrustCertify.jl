# Force models without thrust.
#
# Units: nondimensional. Frames: the CR3BP is written in the frame that rotates
# with the Earth and Moon, state x = [r; v]; free space is an inertial frame.
#
# A field supplies three functions:
#   drift(f, x)              the 6-vector [v; g(r) + h(v)]
#   drift_jacobian(f, x)     its 6×6 Jacobian A
#   gravity_hessian(f, r, p) ∂(G(r) p)/∂r, with G = ∂g/∂r and p held fixed

"Force model without thrust."
abstract type Field end

"Circular restricted three-body problem with mass ratio `μ`, rotating frame."
struct CR3BP <: Field
    μ::Float64
end

"No gravity, inertial frame. Used where the optimal transfer has a closed form."
struct FreeSpace <: Field end

drift(f::CR3BP, x::SVector{6}) = cr3bp_eom(x, f.μ)
drift_jacobian(f::CR3BP, x::SVector{6}) = cr3bp_jacobian(x, f.μ)

# For one attracting mass k at relative position d,
#   G p = k (3 d (d·p)/ρ⁵ − p/ρ³)
#   ∂(G p)/∂d = 3k [(d·p) I + d pᵀ + p dᵀ]/ρ⁵ − 15k (d·p) d dᵀ/ρ⁷
function _attractor_hessian(k, d::SVector{3}, p::SVector{3})
    ρ² = dot(d, d)
    ρ⁵ = ρ²^2 * sqrt(ρ²)
    s = dot(d, p)
    return 3k / ρ⁵ * (s * SMatrix{3,3}(1.0I) + d * p' + p * d') - 15k * s / (ρ⁵ * ρ²) * (d * d')
end

function gravity_hessian(f::CR3BP, r::SVector{3}, p::SVector{3})
    d1 = SVector(r[1] + f.μ, r[2], r[3])
    d2 = SVector(r[1] - 1 + f.μ, r[2], r[3])
    return _attractor_hessian(1 - f.μ, d1, p) + _attractor_hessian(f.μ, d2, p)
end

drift(::FreeSpace, x::SVector{6,T}) where {T} =
    SVector(x[4], x[5], x[6], zero(T), zero(T), zero(T))
drift_jacobian(::FreeSpace, ::SVector{6}) =
    SMatrix{6,6}(ntuple(k -> (c = (k - 1) ÷ 6 + 1; i = (k - 1) % 6 + 1; c == i + 3 ? 1.0 : 0.0), Val(36)))
gravity_hessian(::FreeSpace, ::SVector{3}, ::SVector{3}) = zero(SMatrix{3,3,Float64})

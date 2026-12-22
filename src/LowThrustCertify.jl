"""
    LowThrustCertify

Minimum-fuel low-thrust transfers in the Earth-Moon circular restricted
three-body problem, solved by indirect shooting and by sequential convex
programming, with each solution used to check the other.

Units and frames: nondimensional (length = Earth-Moon distance, time = 1/mean
motion, mass = initial spacecraft mass) in the frame rotating with the Earth
and Moon. `Units` holds the conversion to km, seconds and kg.

- `fields.jl`: gravity and its derivatives.
- `transfers.jl`: the transfer problem and the two published cases.
- `extremals.jl`: state and costate equations, throttle law, Hamiltonian.
- `shooting.jl`: indirect shooting and the energy-to-fuel homotopy.
- `convex.jl`: sequential convex programming.
- `certify.jl`: costates from the convex multipliers, and the checks.
"""
module LowThrustCertify

using LinearAlgebra
using Logging: NullLogger, with_logger
using StaticArrays
using OrbitalMechanics: cr3bp_eom, cr3bp_jacobian
using OrdinaryDiffEqVerner: ODEProblem, solve, Vern9
using JuMP: Model, @variable, @constraint, @objective, @expression, set_silent, set_attribute, optimize!, value, dual,
            objective_value, termination_status, SecondOrderCone, OPTIMAL, ALMOST_OPTIMAL, ConstraintRef
import Clarabel
using SciMLBase: ContinuousCallback, CallbackSet, ReturnCode

include("fields.jl")
include("transfers.jl")
include("extremals.jl")
include("shooting.jl")
include("convex.jl")
include("certify.jl")

export Field, CR3BP, FreeSpace, drift, drift_jacobian, gravity_hessian
export Units, Transfer, with_thrust, fuel_kg, days, velocity_km_s, force_N, gto_to_l1_halo, l2_to_l1_halo
export Throttle, OFF, PARTIAL, FULL, switching_function, switching_rate, switching_gradient, throttle,
       throttle_mode, extremal_rate, extremal_jacobian, hamiltonian
export Extremal, final_mass, propagate_extremal, shooting_residual, shooting_jacobian, ShootingResult, shoot,
       energy_to_fuel, random_costates
export ConvexSolution, propagate_interval, solve_convex, coast_blend, sample_extremal
export Certificate, recover_costates, certify

end

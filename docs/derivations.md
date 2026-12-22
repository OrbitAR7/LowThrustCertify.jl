# Derivations

Units are nondimensional throughout: length is the Earth-Moon distance, time is
1/(mean motion), mass is the initial spacecraft mass. The frame rotates with the
Earth and Moon.

## The problem

State (r, v, m), thrust T u α with throttle u in [0, 1] and unit direction α,
exhaust velocity c:

    ṙ = v
    v̇ = g(r) + h(v) + (T u / m) α
    ṁ = −T u / c

Both end states and the flight time are fixed; the final mass is free. Fuel is
(T/c) ∫ u dt = 1 − m(tf).

## Necessary conditions

With the energy-to-fuel homotopy of Bertrand & Epenoy (2002) the cost is

    J = (T/c) ∫ [u − ε u (1 − u)] dt,   ε from 1 to 0

and the Hamiltonian is

    H = λr·v + λv·(g + h + (T u/m) α) − λm T u/c + (T/c) [u − ε u (1 − u)]

Minimizing over α gives α = −λv/‖λv‖. Collecting the terms in u,

    H = λr·v + λv·(g + h) + (T u/c) (S − ε + ε u),   S = 1 − c‖λv‖/m − λm

so u = 0 for S > ε, u = 1 for S < −ε and u = (ε − S)/(2ε) in between. The
costates follow from −∂H/∂(state). With A the Jacobian of the thrust-free
dynamics,

    d(λr, λv)/dt = −Aᵀ (λr, λv),   λ̇m = −‖λv‖ T u / m²

The final mass is free, so λm(tf) = 0. H is constant because time does not
appear. Along the rate of S the terms in u cancel and

    Ṡ = c λv·λr / (m ‖λv‖)

which is used to choose the branch of the throttle law at a switch.

**Sensitivities.** The Jacobian of the 14 equations needs ∂(G p)/∂r with
G = ∂g/∂r. For one attracting mass k at relative position d,

    G p = k [3 d (d·p)/d⁵ − p/d³]
    ∂(G p)/∂d = 3k [(d·p) I + d pᵀ + p dᵀ]/d⁵ − 15k (d·p) d dᵀ/d⁷

At ε = 0 the throttle jumps where S = 0. A perturbation δy moves the switch by
−(∇S·δy)/Ṡ, so sensitivities jump by (ẏ⁺ − ẏ⁻)(∇S)ᵀ/Ṡ.

## The convex subproblem

Take the thrust vector w and a bound σ on its size as controls:

    v̇ = g(r) + h(v) + w/m,   ṁ = −σ/c,   ‖w‖ ≤ σ ≤ T

The bound is a second-order cone, and no variable change in the mass is needed.
At a solution with λv ≠ 0 the cone is active, so σ = ‖w‖. Controls are constant
on each of N intervals. With x_{k+1} = F_k(x_k, w_k, σ_k) the exact flow over
interval k, each iteration minimizes

    −m_N + W Σ_k ‖gap_k‖₁ + ½ δUᵀ C δU + ½ ρ ‖step‖²

subject to the linearized flow, the cone and the end states. C is the Hessian of
the Lagrangian as a function of the controls alone, with the states eliminated
through the linearized flow and its negative eigenvalues set to zero. Both
quadratic terms have zero gradient at zero step, so fixed points are stationary
points of the discretized problem, and the multipliers there do not depend on ρ
or C.

The L1 penalty is exact when W exceeds the largest multiplier. A step of length
s leaves gaps of order s², and a W far above that threshold charges for them far
more than they are worth, which stalls the last iterations. So W drops to 1.5
times the largest multiplier once the gaps are small. The penalty also holds
every multiplier within ±W, so a multiplier sitting at that bound while gaps
remain means W is too small, and it is tripled. A step that falls short of its
predicted decrease gets a second-order correction.

## From multipliers to costates

Write the discretized problem's Lagrangian with multipliers μ_k:

    L = −m_N + Σ_k μ_k · (F_k(x_k, u_k) − x_{k+1})

Stationarity in the interior states gives

    μ_{k−1} = Φ_kᵀ μ_k,   Φ_k = ∂F_k/∂x_k

F_k is integrated exactly, so this is the adjoint equation of the continuous
problem along the solution, sampled at the mesh points: **μ_k is the costate at
the end of interval k**, with no factor of the step length. Stationarity in m_N
gives μ_N,m = −1. The indirect method charges fuel through the running cost and
has λm(tf) = 0, so

    (λr, λv) = (μ_r, μ_v),   λm = μ_m + 1

The costate equation therefore holds by construction. What the mesh does cost is
the pointwise minimum condition. Stationarity in a constant control only gives
its average over the interval,

    ∫_k Bᵀλ dt + (cone multiplier) = 0

so the thrust lines up with an average of −λv, and a switch inside an interval
appears as a partial throttle. The error is first order in the step for the
costates and second order for the fuel. First order is the limit for bang-bang
controls on a fixed mesh, whatever the integrator (Scarinci & Veliov 2017). The
test suite measures both orders on a transfer with a closed-form optimum.

## The closed-form transfer used in the tests

Rest to rest along a line without gravity: burn for t₁, coast, brake for t₃.
With b = T/c the masses are m₁ = 1 − b t₁ and m₃ = m₁ − b t₃. Equal speed
changes give m₁ = √m₃. λr is constant and λv is linear in time. On the coast m
and λm are constant and S = 0 at both ends, so ‖λv‖ is equal there and λv
crosses zero at the middle of the coast. S = 0 at t₁ with λm(tf) = 0 then fixes
the scale.

## What the check does not show

These are first-order conditions. Passing them makes a trajectory an extremal.
It does not make it a local minimum, which needs second-order conditions (Chen
2016 gives them for this problem), and says nothing about the global one.

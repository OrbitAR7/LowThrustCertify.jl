# LowThrustCertify.jl

Minimum-fuel low-thrust transfers in the Earth-Moon three-body problem, solved
two ways: indirect shooting on Pontryagin's conditions, and sequential convex
programming (SCP). The multipliers of the convex solver give the costates that
the indirect method needs. So each SCP answer can be tested against the
optimality conditions, then handed to the shooting method, which either confirms
it or doesn't.

**Main result.** On a 12.7-day transfer between halo orbits, SCP converged in 64
of 80 cold starts (40 random coasting guesses, each on 30 and 60 intervals). The
check confirmed 62 of those as one of two published solutions, and rejected the
other two, which had converged to the same trajectory near 77 kg. On 60 intervals
the confirmed convex answers cost 0.01 to 0.14 kg more fuel than the exact
extremals. Convergence and fuel are not enough to trust
an answer, though: from one converged solution at 35.5 kg, shooting went to a
different extremal that burns 61.3 kg.

![Three transfers, solved by both methods](results/figures/two_methods.png)

*Three solutions of the same transfer from an L2 to an L1 halo orbit (2000 kg,
1.5 N, 2000 s), in the rotating frame. Top: thrust and coast arcs. Below:
throttle and switching function from indirect shooting (blue) and from the
multipliers of the convex solution (orange). The engine should be on exactly
where the switching function is negative. The third convex solution did not pass
the check at this mesh: its switching function has the right signs but sits about
0.45 too low after the pass by the Moon.*

## Problem

A convex solver returns a trajectory that satisfies the dynamics. It doesn't say
how close that trajectory is to a true extremal, or how much fuel the mesh costs.
Three-body transfers make this harder because one pair of end states has several
locally optimal answers. I wanted to know how fine the mesh has to be before the
check passes, and what the check catches.

## Methods

- **Test cases.** Both are taken from Hecht and Botta (2023), who print the end
  states and their costates. The halo transfer is originally from Aziz et al.
  (2019). The other goes from a geostationary transfer orbit (GTO) to an L1 halo
  and is originally from Zhang et al. (2015).
- **Indirect.** State and costates are integrated together, stopping at every
  engine switch. Sensitivities are analytic and include the jump at a switch. A
  homotopy leads from minimum energy to minimum fuel (Bertrand and Epenoy 2002).
- **Direct.** Thrust is constant on each interval and its limit is a
  second-order cone. The dynamics inside an interval are integrated, not
  collocated, so a converged solution flies as it is on any mesh. JuMP and
  Clarabel solve the subproblems.
- **The check.** The multipliers of the dynamics are the costates at the mesh
  points, with no scaling. A converged solution is certified if shooting from
  them also converges and the two paths stay within 0.05 Earth-Moon distances of
  each other.

Starting an indirect solve from SCP multipliers is not new (Tang, Jiang and Li
2018). I searched for published pass and fail rates of such a check against mesh
size in the Earth-Moon problem and found none, but I could read several of the
papers only as abstracts. The derivations are in
[docs/derivations.md](docs/derivations.md).

## Findings

**The published solutions reproduce.** Shooting recovers all three halo solutions
(35.34, 61.27 and 81.28 kg) to the printed digits. From random starts it finds
five of the six GTO solutions, including the best one at 134.4 kg. The 140.0 kg
solution never turned up in 600 starts.

**A finer mesh helps, but not in order.** I started SCP from each halo solution on
11 meshes, from 10 to 160 intervals.

| Solution | SCP converged | Certified | Extra fuel, 10 intervals | 60 intervals | 160 intervals |
|---|---|---|---|---|---|
| 35.34 kg | 11 of 11 | 9 | 2.46 kg | 0.093 kg | 0.013 kg |
| 61.27 kg | 11 of 11 | 11 | 0.36 kg | 0.010 kg | 0.001 kg |
| 81.28 kg | 8 of 11 | 4 | 1.73 kg | 0.110 kg | 0.011 kg |

The 35.34 kg solution passes at 15, 20 and 30 intervals and fails at 40, where
shooting lands on the 61.27 kg solution. The 81.28 kg solution passes at 40, fails
at 50 and 60, and passes again at 80. It has a four-hour coast at its closest
pass by the Moon, and I suspect the result depends on where the mesh points fall
around it, but I haven't tested that.

**Cheap checks miss the failures.** In all six converged runs of this sweep that
shooting did not confirm, the switching function had the right sign on every interval that was
fully on or off. In five of the six the thrust was within 1.4° rms of the
optimal direction. Those two tests alone would have passed them.

![Costate error and extra fuel against mesh size](results/figures/mesh.png)

*Error of the initial costates, and fuel above the indirect solution, for the
runs where SCP converged. Hollow markers did not pass the check. Fuel converges
at second order (fitted 1.8 to 2.0). The costates scatter around first order
(fitted 0.8 to 1.5), the limit for on-off thrust on a fixed mesh (Scarinci and
Veliov 2017).*

**Cold starts find two of the three solutions.** On each mesh 32 of the 40 guesses
converged (95% interval 65 to 90%). Of the 62 certified runs, 28
reached 35.34 kg and 34 reached 61.27 kg. None reached 81.28 kg. The two rejected
runs, at 77.09 kg on 30 intervals, match nothing published. The same two guesses
did not converge on 60 intervals, so I don't count this as a new solution.

All tables are in [results/summary.md](results/summary.md).

## Verification

497 tests, about two minutes, covering 99% of the lines in `src/`. The main ones
compare against answers that don't come from this code:

- a burn-coast-brake transfer without gravity that has a closed-form optimum.
  Shooting matches it to 1e-8, and the costates from SCP approach it at first
  order and the fuel at second order;
- the published fuel and costates of the three halo solutions and the best GTO
  solution;
- finite differences and automatic differentiation for the sensitivities, and a
  constant Hamiltonian along each extremal.

Two tests make sure failure shows: multipliers with the wrong sign have to put
the thrust more than 90° off, and a transfer with too little thrust to exist has
to end without converging.

## Gaps

- The check covers first-order conditions only. It does not prove that a
  trajectory is a local minimum, and says nothing about the global one.
- I could not get the full text of Zhang et al. (2015). Its case and fuel values
  come from Hecht and Botta.
- SCP was run on the halo transfer only. The GTO spirals, near-rectilinear halo
  orbits and other thrust levels are still to do.
- The mesh is uniform. Moving mesh points to the switches should help the 81.28 kg
  case most.
- 1000 iterations is the limit for SCP. The runs that hit it might still converge.

## Reproduce

```bash
julia --project=scripts -e 'using Pkg; Pkg.instantiate()'
julia --project=scripts scripts/reproduce_all.jl
```

This takes about 40 minutes on four cores and needs no data. Tests:
`julia --project=. -e 'using Pkg; Pkg.test()'`. The committed manifests are for
Julia 1.12. On 1.10 or 1.11, delete `Manifest.toml` and run
`julia --project=. .github/install_sources.jl` before the tests. The scripts have
only been run on 1.12. References are in
[docs/references.bib](docs/references.bib).

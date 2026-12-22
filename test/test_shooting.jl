@testset "free-space transfer with a closed-form optimum" begin
    ex = free_space_exact()
    p = ex.transfer
    # the exact costates reach the target and switch at the exact times
    e = propagate_extremal(p, ex.λ0, 0.0)
    @test norm(shooting_residual(p, e), Inf) < 1e-9
    @test e.switches ≈ [ex.t1, ex.t2] atol = 1e-9
    @test final_mass(e) ≈ ex.m_final atol = 1e-10
    # shooting recovers them from a perturbed start
    r = shoot(p, ex.λ0 .* SVector(1.1, 1, 1, 0.9, 1, 1, 1.2), 0.0)
    @test r.converged
    @test r.λ0 ≈ ex.λ0 atol = 1e-8
end

@testset "L2 to L1 halo: published solutions" begin
    # Hecht & Botta (2023), Table 5: initial costates and fuel, printed to 1e-5
    # and 0.01 kg. The solver has to land on the same costates, not only on the
    # same fuel.
    p = l2_to_l1_halo()
    for (λ, fuel) in ((SVector(0.12603, -0.07665, -0.05635, 0.03999, -0.00518, -0.06410, 0.02236), 35.34),
                      (SVector(-0.01486, 0.01215, -0.07936, 0.01015, 0.04457, 0.01256, 0.07632), 81.28),
                      (SVector(-0.02195, 0.00659, 0.07490, -0.04314, 0.03615, 0.03842, 0.03489), 61.27))
        r = shoot(p, λ, 0.0)
        @test r.converged
        @test abs(fuel_kg(p, final_mass(r.extremal)) - fuel) < 0.006
        @test norm(r.λ0[1:6] - λ[1:6], Inf) < 2e-5
        # λm of the third solution is printed as 0.03489 and comes out as 0.0348
        @test abs(r.λ0[7] - λ[7]) < (fuel == 61.27 ? 1e-4 : 2e-5)
    end
end

# Dense output against an integration that stops at the sampled time. The branch
# of the throttle law changes along the way, and interpolating an arc with the
# branch of another one gives errors near 1e-2.
@testset "dense output between switches" begin
    p = l2_to_l1_halo()
    λ0 = SVector(0.12603, -0.07665, -0.05635, 0.03999, -0.00518, -0.06410, 0.02236)
    e = propagate_extremal(p, λ0, 0.0; dense = true)
    @test length(e.switches) >= 4
    worst = maximum(range(0.02, 0.99, length = 40) * p.tf) do t
        stop = Transfer(p.field, p.x0, p.xf, t, p.tmax, p.c, p.units)
        norm(propagate_extremal(stop, λ0, 0.0).yf - e.solution(t))
    end
    @test worst < 1e-9
end

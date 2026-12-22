@testset "interval sensitivities" begin
    p = l2_to_l1_halo()
    z = vcat(p.x0, SVector(0.95))
    w = 0.6 * p.tmax * normalize(SVector(1.0, -2.0, 0.5))
    σ, h = 0.7 * p.tmax, 0.1
    _, Φ, B = propagate_interval(p, z, w, σ, h)
    f(v) = propagate_interval(p, z + v[SVector{7}(1:7)], w + v[SVector(8, 9, 10)], σ + v[11], h)[1]
    fd = reduce(hcat, map(1:11) do i
        d = 1e-5 * SVector{11}(I[1:11, i])
        (f(d) - f(-d)) / 2e-5
    end)
    @test hcat(Φ, B) ≈ fd rtol = 1e-8
end

@testset "costates recovered from a problem with a closed-form optimum" begin
    ex = free_space_exact()
    p = ex.transfer
    fuel = 1 - ex.m_final
    err, extra = Float64[], Float64[]
    meshes = (10, 20, 40, 80, 160)
    for N in meshes
        times = range(0, p.tf, length = N + 1)
        # a straight line in position, no thrust: nothing of the optimum is in it
        X = ones(7, N + 1)
        X[1:6, :] = reduce(hcat, [p.x0 + t / p.tf * (p.xf - p.x0) for t in times])
        s = solve_convex(p, times, X, zeros(3, N), zeros(N))
        @test s.converged
        λ = recover_costates(s)
        # λm at the end is fixed by the cost alone, which tests sign and shift
        @test abs(λ[7, end]) < 1e-7
        push!(err, norm(λ[:, 1] - ex.λ0) / norm(ex.λ0))
        push!(extra, (1 - final_mass(s)) - fuel)
    end
    # Constant thrust on each interval is a restriction of the real problem, so
    # the convex answer can only cost more. A switch falls inside an interval, so
    # the costates converge at first order whatever the integrator (Scarinci &
    # Veliov 2017), and the fuel, being stationary, at second order.
    order(v) = log2(v[1] / v[end]) / (length(v) - 1)
    @test all(>(0), extra)
    @test 0.9 < order(err) < 1.3
    @test 1.8 < order(extra) < 2.2
end

@testset "certification on the L2 to L1 halo transfer" begin
    p = l2_to_l1_halo()
    published = SVector(-0.02195, 0.00659, 0.07490, -0.04314, 0.03615, 0.03842, 0.03489)   # 61.27 kg
    e = propagate_extremal(p, shoot(p, published, 0.0).λ0, 0.0; dense = true)
    times = range(0, p.tf, length = 41)
    s = solve_convex(p, times, sample_extremal(p, e, times)...)
    @test s.converged
    @test s.defect < 1e-9
    c = certify(p, s)
    @test c.certified
    @test c.sign_agreement == 1
    @test fuel_kg(p, final_mass(c.shooting.extremal)) ≈ 61.27 atol = 0.005
    @test 0 < c.extra_fuel_kg < 0.05
    # The check has to be able to fail: reverse the costates' direction in space
    # and the thrust no longer points along −λv.
    broken = ConvexSolution(s.times, s.states, s.thrust, s.level,
                            vcat(-s.multipliers[1:6, :], s.multipliers[7:7, :]), s.initial_transition, s.defect,
                            s.pull, s.converged, s.iterations, s.reason)
    @test certify(p, broken).angle_rms_deg > 90
end

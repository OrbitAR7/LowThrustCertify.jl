# random points near the Earth-Moon region, away from the primaries
random_point(rng) = vcat(SVector(0.8, 0.1, 0.05) + 0.1 * randn(rng, SVector{3}), 0.3 * randn(rng, SVector{3}),
                         SVector(0.9), 0.1 * randn(rng, SVector{3}), 0.05 * randn(rng, SVector{3}), SVector(0.1))

@testset "costate equations" begin
    p = l2_to_l1_halo()
    rng = Xoshiro(1)
    # The Hamiltonian with the control held fixed. Differentiating it gives the
    # state and costate equations independently of the hand-written ones.
    function H(z, u, α)
        x, m = z[SVector(1, 2, 3, 4, 5, 6)], z[7]
        λ, λm = z[SVector(8, 9, 10, 11, 12, 13)], z[14]
        f = drift(p.field, x) + vcat(zero(α), α) * (u * p.tmax / m)
        return dot(λ, f) - λm * u * p.tmax / p.c
    end
    for (ε, mode) in ((0.0, OFF), (0.0, FULL), (0.7, PARTIAL)), _ in 1:20
        y = random_point(rng)
        u = throttle(switching_function(p, y), ε, mode)
        λv = y[SVector(11, 12, 13)]
        g = ForwardDiff.gradient(z -> H(z, u, -λv / norm(λv)), y)
        @test extremal_rate(p, y, ε, mode) ≈ vcat(g[SVector{7}(8:14)], -g[SVector{7}(1:7)]) rtol = 1e-12
        J = ForwardDiff.jacobian(z -> extremal_rate(p, z, ε, mode), y)
        @test extremal_jacobian(p, y, ε, mode) ≈ J rtol = 1e-12
        @test switching_gradient(p, y) ≈ ForwardDiff.gradient(z -> switching_function(p, z), y) rtol = 1e-12
        @test switching_rate(p, y) ≈ dot(switching_gradient(p, y), extremal_rate(p, y, ε, mode)) atol = 1e-12
    end
end

@testset "throttle law minimizes the Hamiltonian" begin
    # The part of H that depends on u is u S − ε u (1 − u) up to a positive factor.
    for ε in (0.0, 0.3, 1.0), S in -1.45:0.1:1.45
        u = throttle(S, ε, throttle_mode(S, 1.0, ε))
        cost(v) = v * S - ε * v * (1 - v)
        @test 0 <= u <= 1
        @test cost(u) <= minimum(cost, 0:0.001:1) + 1e-12
    end
end

@testset "conservation and sensitivities along an extremal" begin
    p = l2_to_l1_halo()
    λ0 = SVector(-0.02195, 0.00659, 0.07490, -0.04314, 0.03615, 0.03842, 0.03489)
    for ε in (0.0, 0.05, 1.0)
        e = propagate_extremal(p, λ0, ε; sensitivity = true, dense = true)
        h(y) = hamiltonian(p, y, ε, throttle_mode(switching_function(p, y), switching_rate(p, y), ε))
        # tolerance: integration error at reltol 1e-12, plus round-off
        @test maximum(abs(h(Y[:, 1]) - h(e.y0)) for Y in e.solution.u) < 1e-9
        # fourth-order central differences, so that the comparison is limited by the
        # integration tolerance and not by the difference formula
        fd = reduce(hcat, map(1:7) do k
            y(s) = propagate_extremal(p, λ0 + s * 3e-6 * SVector{7}(I[1:7, k]), ε).yf
            (8 * (y(1) - y(-1)) - (y(2) - y(-2))) / (12 * 3e-6)
        end)
        @test e.sensitivity ≈ fd rtol = 1e-6
        ε < 1 && @test !isempty(e.switches)          # the check covers switch crossings
    end
end

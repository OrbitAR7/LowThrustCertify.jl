import Aqua

@testset "package hygiene" begin
    Aqua.test_all(LowThrustCertify; ambiguities = false)
end

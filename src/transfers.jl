# Fixed-time minimum-fuel transfers between two fixed states, and the two
# published cases used as benchmarks.
#
# Units inside a Transfer are nondimensional: length = Earth-Moon distance,
# time = 1/mean motion, mass = initial spacecraft mass. `Units` converts back.

"Standard gravity used by both benchmark papers [m/s²]."
const G0 = 9.81

"""
    Units(length_km, time_s, mass_kg)

Size of one nondimensional unit of length [km], time [s] and mass [kg].
"""
struct Units
    length_km::Float64
    time_s::Float64
    mass_kg::Float64
end

velocity_km_s(u::Units) = u.length_km / u.time_s
force_N(u::Units) = u.mass_kg * u.length_km * 1e3 / u.time_s^2

"""
    Transfer(field, x0, xf, tf, tmax, c, units)

Fixed-time transfer from state `x0` to state `xf` in time `tf`, starting from
unit mass, with thrust at most `tmax` and exhaust velocity `c`. Everything is
nondimensional.
"""
struct Transfer{F<:Field}
    field::F
    x0::SVector{6,Float64}
    xf::SVector{6,Float64}
    tf::Float64
    tmax::Float64
    c::Float64
    units::Units
end

"""
    Transfer(field, units, x0, xf; days, thrust_N, isp_s)

Build a transfer from its flight time [days], maximum thrust [N] and specific
impulse [s]. The end states are already nondimensional.
"""
function Transfer(field::Field, units::Units, x0, xf; days::Real, thrust_N::Real, isp_s::Real)
    return Transfer(field, SVector{6,Float64}(x0), SVector{6,Float64}(xf), days * 86400 / units.time_s,
                    thrust_N / force_N(units), isp_s * G0 / 1e3 / velocity_km_s(units), units)
end

"The same transfer with a different maximum thrust [N]."
with_thrust(p::Transfer, thrust_N::Real) =
    Transfer(p.field, p.x0, p.xf, p.tf, thrust_N / force_N(p.units), p.c, p.units)

"Fuel used [kg] for a nondimensional final mass."
fuel_kg(p::Transfer, m_final::Real) = (1 - m_final) * p.units.mass_kg

"Days for a nondimensional time."
days(p::Transfer, t::Real) = t * p.units.time_s / 86400

# Hecht & Botta (2023), arXiv:2302.04128, Table 1.
const BENCHMARK_MU = 1.21506038e-2
const BENCHMARK_LENGTH_KM = 384400.0
const BENCHMARK_TIME_S = 3.75162997e5

"""
    gto_to_l1_halo(; thrust_N = 10.0)

Geostationary transfer orbit to an L1 halo orbit: 1500 kg, 3000 s, 8.6404 days.
The case of Zhang et al. (2015), with the end states and constants as reprinted
by Hecht & Botta (2023), section 4.1 and Table 1.
"""
gto_to_l1_halo(; thrust_N::Real = 10.0) = Transfer(
    CR3BP(BENCHMARK_MU), Units(BENCHMARK_LENGTH_KM, BENCHMARK_TIME_S, 1500.0),
    (-0.0194885115, -0.0160334798, 0.0, 8.9188819237, -4.0817936888, 0.0),
    (0.8233851820, 0.0, -0.0222775563, 0.0, 0.1341841703, 0.0);
    days = 8.6404, thrust_N, isp_s = 3000.0)

"""
    l2_to_l1_halo(; thrust_N = 1.5)

L2 halo orbit to L1 halo orbit: 2000 kg, 2000 s, 12.7 days. The case of Aziz,
Scheeres & Lantoine (2019), with the end states as reprinted by Hecht & Botta
(2023), section 4.2.
"""
l2_to_l1_halo(; thrust_N::Real = 1.5) = Transfer(
    CR3BP(BENCHMARK_MU), Units(BENCHMARK_LENGTH_KM, BENCHMARK_TIME_S, 2000.0),
    (1.1599795702248494, 0.009720428035815552, -0.12401864915284157,
     0.008477705130550553, -0.20786307954141953, -0.010841912833115475),
    (0.8484736688482315, 0.00506488863463682, 0.17343680487577373,
     0.005241131023638693, 0.26343491250951045, -0.008541420325316247);
    days = 12.7, thrust_N, isp_s = 2000.0)

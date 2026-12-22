# A minimum-fuel transfer with a closed-form answer: rest to rest along one axis
# without gravity, in fixed time, with constant exhaust velocity.
#
# The optimum is burn, coast, brake. With b = T/c the burns last t1 and t3, and
#   m1 = 1 − b t1,  m3 = m1 − b t3
#   coast speed   V = c ln(1/m1) = c ln(m1/m3)   so m1 = sqrt(m3)
#   distance      D = D1 + V t2 + D3
# The final mass follows from D by a scalar root. The costates are λr constant
# and λv linear in time; S = 0 at both switches fixes them.

struct FreeSpaceExact
    transfer::Transfer{FreeSpace}
    t1::Float64          # end of the first burn
    t2::Float64          # start of the second burn
    m_final::Float64
    λ0::SVector{7,Float64}
end

# distance covered while burning for t from speed v0 and mass m0, accelerating
function burn_distance(v0, m0, t, T, c)
    b = T / c
    m = m0 - b * t
    return v0 * t + c * (t - (m / b) * log(m0 / m))
end

function free_space_exact(; T = 0.5, c = 2.0, tf = 3.0, m_final = 0.6)
    b = T / c
    m1 = sqrt(m_final)
    t1 = (1 - m1) / b
    t3 = (m1 - m_final) / b
    t2 = tf - t3
    @assert t2 > t1
    V = c * log(1 / m1)
    # braking is a burn with the sign of the thrust reversed
    D = burn_distance(0.0, 1.0, t1, T, c) + V * (t2 - t1) + (V * t3 - burn_distance(0.0, m1, t3, T, c))
    transfer = Transfer(FreeSpace(), SVector(0.0, 0, 0, 0, 0, 0), SVector(D, 0.0, 0, 0, 0, 0), tf, T, c,
                        Units(1.0, 1.0, 1.0))
    # λv = −p (1 − t/tm) with tm the zero crossing in the middle of the coast.
    # At both switches the mass is m1 and λm has the same value (it is constant
    # on the coast), so |λv| is equal there and tm = (t1 + t2)/2.
    # λ̇m = −|λv| T/m² on the burns. With q = |λv|/p this gives
    #   λm(coast) = p I3,  I3 = ∫ over the second burn of q T/m² dt
    #   S = 1 − c p q1/m1 − p I3 = 0
    tm = (t1 + t2) / 2
    q(t) = abs(1 - t / tm)
    m_of(t) = t <= t1 ? 1 - b * t : t <= t2 ? m1 : m1 - b * (t - t2)
    I3 = simpson(t -> q(t) * T / m_of(t)^2, t2, tf)
    I1 = simpson(t -> q(t) * T / m_of(t)^2, 0.0, t1)
    p = 1 / (c * q(t1) / m1 + I3)
    λ0 = SVector(-p / tm, 0.0, 0.0, -p, 0.0, 0.0, p * (I1 + I3))
    return FreeSpaceExact(transfer, t1, t2, m_final, λ0)
end

function simpson(f, a, b; n = 2000)
    h = (b - a) / n
    return h / 3 * (f(a) + f(b) + sum((iseven(k) ? 2 : 4) * f(a + k * h) for k in 1:n-1))
end

"""Optimizes the working point of the vectorial attack at v = 26 with the rule of
Theorem 4 of Zhang et al. (ASIACRYPT 2025), the two later passes of Section
3.4 included. It prints the B_g optimum and the data, time and memory of the
full attack, and the change of the totals when the three further feasible
supports are added. Historical: this script belongs to the earlier V_26 model of a previous revision
and is kept as the revision record only; the current model is cost_v29.py."""

import math

PS = 0.999992
L = 512
TAU = 2401 / 2 ** 66
SEI2 = 2.0 ** -216.797094
SEI2_EXT = 2.0 ** -216.520327     # with the three further feasible supports
V = 26                       # dimension of the space W = V_26
SINGLE_TIME = 250.919
SINGLE_DATA = 250.028


def qinv(p):
    lo, hi = 0.0, 60.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if 0.5 * math.erfc(mid / math.sqrt(2)) > p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


q1 = qinv(1 - PS)


def Meq(c, B):
    return (1 / c ** 2) * (q1 + qinv(2.0 ** (-B - 1))) ** 2


def dec(B, M):
    if B <= math.log2(M):
        return B * 2.0 ** B + M
    return 2.0 ** B * (1 + math.ceil(math.log2(M)))


def later_passes(rem):
    best = None
    for B2 in range(rem + 1):
        B3 = rem - B2
        M2 = Meq(TAU * TAU, B2)
        N2 = 2 * M2
        T2 = N2 + dec(B2, M2)
        if B3 > 0:
            M3 = Meq(TAU, B3)
            N3 = M3
            T3 = N3 + dec(B3, M3)
        else:
            N3, T3 = 0.0, 0.0
        data = max(N2, N3)
        time = T2 + T3
        if best is None or max(time, data) < best[0]:
            best = (max(time, data), B2, B3, data, time, N2, T2, N3, T3)
    return best


def cost(sei, Bg, cache={}):
    if Bg not in cache:
        cache[Bg] = later_passes(L - Bg)
    _, B2, B3, dl, tl, N2, T2, N3, T3 = cache[Bg]
    N1 = 4 * Bg * math.log(2) / sei
    # Sample generation, v components per sample, each a folded check of two
    # clocks with three masked-word parities and two word ops per parity.
    T1 = (2 + 2 * V) * N1 + Bg * 2.0 ** Bg
    M1 = V * 2.0 ** Bg
    data = max(6 * N1, dl)  # samples six clocks apart, so their windows are disjoint
    time = T1 + tl
    mem = max(M1, data)
    return (max(data, time, mem), data, time, mem, N1, T1, M1,
            B2, B3, N2, T2, N3, T3)


def report(label, sei):
    rows = [(cost(sei, Bg)[0], Bg) for Bg in range(1, L + 1)]
    rows.sort()
    Bg = rows[0][1]
    _, data, time, mem, N1, T1, M1, B2, B3, N2, T2, N3, T3 = cost(sei, Bg)
    print(label)
    print("  optimum B_g = %d" % Bg)
    print("  first stage: log2 N = %.3f  log2 T = %.3f  log2 M = %.3f"
          % (math.log2(N1), math.log2(T1), math.log2(M1)))
    print("  later pass 1 (%d bits): log2 N = %.3f  log2 T = %.3f"
          % (B2, math.log2(N2), math.log2(T2)))
    print("  later pass 2 (%d bits): log2 N = %.3f  log2 T = %.3f"
          % (B3, math.log2(N3), math.log2(T3)))
    print("  totals: log2 data = %.3f  log2 time = %.3f  log2 memory = %.3f"
          % (math.log2(data), math.log2(time), math.log2(mem)))
    print("  gain over the single attack: %.3f bits in time, %.3f bits in data"
          % (SINGLE_TIME - math.log2(time), SINGLE_DATA - math.log2(data)))
    return data, time, mem


base = report("V_26, capacity 2^-216.797094", SEI2)
ext = report("enlarged space, capacity 2^-216.520327", SEI2_EXT)
print("change of the totals with the three further supports:"
      " time %.3f bits lower, data %.3f bits higher, memory unchanged"
      % (math.log2(base[1]) - math.log2(ext[1]),
         math.log2(ext[0]) - math.log2(base[0])))

obj240, data240, time240, mem240 = cost(SEI2, 240)[:4]
print("B_g = 240: log2 data = %.3f  log2 time = %.3f  log2 memory = %.3f"
      % (math.log2(data240), math.log2(time240), math.log2(mem240)))

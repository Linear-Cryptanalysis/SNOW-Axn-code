#!/usr/bin/env python3
"""Costs the single-approximation attack at success probability p_s = 0.9, the
value fixed by Eq. (12) of Section 3.4. The printed numbers are M, N, T1, T2
and the total time T1 + T2, which is Table 1 row (c). The repetition cost
2^228.560 is left out because it does not change the first three decimals."""
import math

L = 512
PS = 0.9
TAU = 2401.0 / 2.0 ** 66
BG = 241
T3 = 2.0 ** 228.560


def qinv(p):
    """Returns x with Q(x) = p, the normal upper quantile Phi^{-1}(1 - p)."""
    lo, hi = 0.0, 60.0
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if 0.5 * math.erfc(mid / math.sqrt(2.0)) > p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def main():
    rho = TAU * TAU
    M = (qinv(1 - PS) + qinv(2.0 ** (-BG - 1))) ** 2 / rho ** 2
    T1 = math.sqrt(M * 2.0 ** (L - BG))
    N = 2.0 * T1
    T2 = BG * 2.0 ** BG + M
    total = T1 + T2
    print("M     = 2^%.6f" % math.log2(M))
    print("N     = 2^%.6f" % math.log2(N))
    print("T1    = 2^%.6f" % math.log2(T1))
    print("T2    = 2^%.6f" % math.log2(T2))
    print("T3    = 2^%.6f (repetition, omitted from T_tot)" % math.log2(T3))
    print("T_tot = 2^%.6f" % math.log2(total))
    assert abs(math.log2(M) - 227.637) < 1e-3
    assert abs(math.log2(N) - 250.318) < 1e-3
    assert abs(math.log2(total) - 250.130) < 1e-3


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Costs the single-approximation attack with the designers' linear approximation
of Appendix A of the design document, under the same model as
``cost_single.py`` (Section 3.4, success probability p_s = 0.9).  This is the
recomputed designers' row of Table 1: the designers' own published estimate in
the design document uses a different rule and is quoted separately in the paper.

The printed numbers are the optimal B_g, data (N), time (T_tot) and memory
(max(N, 2^B_g)); B_g minimizes the largest of the three.
"""
import math

L = 512
PS = 0.9
TAU = 1225.0 / 2.0 ** 66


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


def cost(bg):
    rho = TAU * TAU
    M = (qinv(1 - PS) + qinv(2.0 ** (-bg - 1))) ** 2 / rho ** 2
    T1 = math.sqrt(M * 2.0 ** (L - bg))
    N = 2.0 * T1
    T2 = bg * 2.0 ** bg + M
    total = T1 + T2
    mem = max(N, 2.0 ** bg)
    return M, N, T1, T2, total, mem


def main():
    best = None
    for bg in range(1, L + 1):
        values = cost(bg)
        obj = max(values[1], values[4], values[5])
        if best is None or obj < best[0]:
            best = (obj, bg, values)
    _, bg, (M, N, T1, T2, total, mem) = best
    print("designers' approximation, tau = 1225/2^66 = 2^-55.741434")
    print("B_g   = %d" % bg)
    print("M     = 2^%.6f" % math.log2(M))
    print("N     = 2^%.6f" % math.log2(N))
    print("T1    = 2^%.6f" % math.log2(T1))
    print("T2    = 2^%.6f" % math.log2(T2))
    print("T_tot = 2^%.6f" % math.log2(total))
    print("Mem   = 2^%.6f" % math.log2(mem))
    assert bg == 243, bg
    assert abs(math.log2(N) - 251.266) < 1e-3
    assert abs(math.log2(total) - 251.633) < 1e-3
    assert abs(math.log2(mem) - 251.266) < 1e-3


if __name__ == "__main__":
    main()

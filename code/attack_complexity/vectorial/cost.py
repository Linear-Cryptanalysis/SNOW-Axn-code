"""Costs the vectorial attack of Section 4.2 from the capacities of the nested
spaces V_1 to V_26. One sample carries the whole vector over V_v, so no pair
of clocks has to collide, and the rule of Zhang, Liu, Meier, Sun, Feng and Wu
(ASIACRYPT 2025) charges 54N + kappa 2^kappa operations for N = 4 kappa ln 2 /
SEI(V_v) samples and v 2^kappa memory. The scan at kappa = 214 gives the
dimension column of Table 5, whose v = 26 entry is log2 N = 226.010."""

import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
KAPPA = 214                      # state bits decoded in one step, optimized in bg_opt.py
TAIL = [-216.820106, -216.797094]  # v = 25, 26


def log2_data(log2sei):
    """Base-two logarithm of 4 kappa ln 2 / SEI."""
    return math.log2(4.0 * KAPPA * math.log(2.0)) - log2sei


def main():
    sei = (json.load(open(os.path.join(HERE, 'sei_nested.json'))) +
           json.load(open(os.path.join(HERE, 'sei_nested_24.json'))) + TAIL)
    assert len(sei) == 26
    print('%2s %12s %10s' % ('v', 'log2 SEI', 'log2 N'))
    best_v, best_n = 0, None
    for v, s in enumerate(sei, start=1):
        n = log2_data(s)
        print('%2d %12.3f %10.3f' % (v, s, n))
        if best_n is None or n < best_n:
            best_v, best_n = v, n
    print()
    print('kappa = %d  ->  log2 mem of the transform = %.3f (v = 26)' % (KAPPA, math.log2(26) + KAPPA))
    print('v = 26: log2 N = %.3f' % log2_data(sei[-1]))
    print()
    print('paper, Table 5 column at kappa = 214: v = 26 gives 226.010')
    assert best_v == 26
    assert abs(log2_data(sei[-1]) - 226.010) < 5e-4
    print('checks passed')


if __name__ == '__main__':
    main()

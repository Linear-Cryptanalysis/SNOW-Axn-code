# -*- coding: utf-8 -*-
"""Costs the vectorial attack on the 29-dimensional space W with capacity
2^-216.520327, the space that adds the three further feasible supports to
V_26. The scan over B_g minimizes the largest of data, time and memory, the
two later passes are added, and the gains over the single attack are printed.
It is an auxiliary variant of cost_v29.py."""
import math

L = 512
V = 29
SEI2 = 2.0 ** -216.520327
LATER_DATA = 2.0 ** 227.356
LATER_TIME = 2.0 ** 228.515
SINGLE_DATA = 250.318
SINGLE_TIME = 250.130

best = None
for Bg in range(1, L + 1):
    M = 4 * Bg * math.log(2) / SEI2
    Nc = math.sqrt(M * 2.0 ** (L + 1 - Bg))
    T1 = 2 * math.sqrt(M * 2.0 ** (L - Bg)) + Bg * 2.0 ** Bg
    mem = max(Nc, V * 2.0 ** Bg)
    data = max(Nc, LATER_DATA)
    time = T1 + LATER_TIME
    obj = max(data, time, mem)
    if best is None or obj < best[0]:
        best = (obj, Bg, data, time, mem, M, Nc, T1)

_, Bg, data, time, mem, M, Nc, T1 = best
print("W basis: v = %d, SEI_2 = 2^%.6f" % (V, math.log2(SEI2)))
print("optimum B_g = %d" % Bg)
for name, x in [("M", M), ("N_c", Nc), ("T_1", T1), ("data", data), ("time", time), ("memory", mem)]:
    print("%-8s 2^%.3f" % (name, math.log2(x)))
print("gains over single: data %.3f, time %.3f, memory %.3f"
      % (SINGLE_DATA - math.log2(data), SINGLE_TIME - math.log2(time),
         SINGLE_DATA - math.log2(mem)))

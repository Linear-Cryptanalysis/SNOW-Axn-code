# Minimal reproduction of the current paper numbers

Environment: Python 3.10+ with numpy.

## 1. Exact three-clock optimum

    python code/mask_search/correlation/verify.py
    python code/mask_search/search/global_optimum_scan.py

Expected: `log2 tau* = -54.770580312`, designers `-55.741...`, four feasible
supports, and the four support optima `-54.770580312` / `-55.155870468`.

## 2. Correlation attack costs (Table 1)

    python code/attack_complexity/single/cost_single.py

Expected: `Bg = 241`, `M = 2^227.637`, `N = 2^250.318`,
`T_tot = 2^250.130` (success probability 0.9).

    python code/attack_complexity/single/cost_designers.py

Expected: `Bg = 243`, `N = 2^251.266`, `T_tot = 2^251.633`,
`Mem = 2^251.266` (the designers' approximation under the same model).

The historical `audit_attack_costs.py` keeps the older constants and the
designers' own rule; it does not reproduce Table 1.

## 3. Final vectorial attack (v = 29)

    python code/attack_complexity/vectorial/cost_v29.py

Expected:

    basis triples: 29
    Cap_2(W) = 2^-211.887010
    optimal B_g = 239
    data  = 2^248.130
    time  = 2^248.020
    memory= 2^248.130
    gains: data 2.188, time 2.110, memory 2.188

`data/w29_opt.json` is the basis. The v = 29 point is the best point of the
joint (v, B_g) scan, not a global optimality claim.

## 4. Distinguisher

    python code/attack_complexity/vectorial/cap_w29.py

Expected: `Cap_2(W) = 2^-211.887`, `Cap_3(W) = 2^-321.64`. The distinguisher
needs `1/Cap_3(W) = 2^321.64` keystream words. The script enumerates the
2^29 - 1 nonzero elements of the span in Gray-code order and takes about ten
minutes; a partial run (`python ... cap_w29.py 2`) already lands within 0.1 bit.

The earlier revision used `sei_v26.py` on the 26-dimensional span V_26; that
script is kept as the revision record and is not the paper's distinguisher.

# Code for "Linear Cryptanalysis of SNOW-Axn"

Two groups of scripts: the mask search, which gives the correlation results on the three-word
approximation, and the attack complexity, which gives the cost of the single-approximation,
vectorial and distinguishing attacks. The observed output of every script is recorded in
`VERIFICATION.md`.

    code/
      README.md
      VERIFICATION.md
      mask_search/
        correlation/      LAT and ILAT tables, the per-byte factorisation, and the
                          exact correlation of the optimal and designers' triples
        search/           support enumeration, exact optimum, feasibility and dimension
                          checks, and the search for the optimal spanning spaces and the final 29-mask basis W
      attack_complexity/
        single/           single-approximation fast correlation attack
        vectorial/        vectorial fast correlation attack
        distinguishing/   distinguishing attack
      reduced_scale/      reduced-scale analogue of the cipher and its Monte Carlo
                          and exact correlation experiments (supplementary reduced-scale experiments)

## Current paper result

The final single and vectorial results use

    python code/attack_complexity/single/cost_single.py
    python code/attack_complexity/vectorial/cost_v29.py

Expected single: M = 2^227.637, N = 2^250.318, T_tot = 2^250.130 (success probability 0.9).
Expected vectorial: Cap_2(W) = 2^-211.887010, B_g = 239, data 2^248.130,
time 2^248.020, memory 2^248.130, gains 2.188/2.110/2.188.
A minimal command list is in ../REPRODUCE.md.

## Requirements and how to run

* Python 3.10 or newer with numpy. The last full reproduction used Python 3.10.11 and numpy 2.0.2 on Windows.
* The .NET SDK (or another C# compiler) for the two enumerations. Each file defines a static `Run()`
  method and no entry point, so compile it with a one-line `Main`. With the .NET SDK, for example,

        dotnet new console -o enum
        cp <path>/global_support_enumeration.cs enum/
        printf 'public static class Program { public static void Main() { SnowSupports.Run(); } }' > enum/Program.cs
        dotnet run --project enum

  For `global_support_verify.cs` the call is `IndependentEnumeration.Run()`.
* Any script runs from any directory, for example `python code/mask_search/correlation/verify.py`.
  Every script locates `verify.py` and the data from its own path.

## Mask search

### correlation

`verify.py` rebuilds GF(2^8), the AES S-box, the linear layers L and sigma, and the LAT
and ILAT tables, factorises the three-block correlation per byte, and evaluates the
optimal triple of Eq. (11) and the designers' triple of Appendix A of the design
document. The designers' trail is reproduced box by box: 18 active S-boxes with table
absolute values 32, 28 and 20 and total correlation 2^-55.7414.

| Script | Paper object | Expected output |
| --- | --- | --- |
| `verify.py` | Table 3 (distribution of the absolute values of LAT and ILAT) and Eq. (11) (the optimal triple display) | `log2 tau* = -54.7706`, designers `-55.7414`, gap `0.9709` bits |
| `check_triple.py` | Eq. (11), recomputed from the mask bytes printed in the paper | `log2 tau=-54.770580` |
| `unit_tau.py` | Eq. (11), byte-by-byte unit check | `log2 tau = -54.77058031176958` |
| `verify_exact.py` | Section 4.1 correlation profile | 11,093,111 non-zero, max `log2\|tau\| = -54.7706` at one pair `(B,C)`, 3,295 levels |
| `profile.py` | Section 4.1 by exhaustive enumeration of Theta_mu | 11,093,111 non-zero, max `log2\|tau\| = -54.7706`, 3,295 distinct levels |
| `levels.py` | Table 4, the level list near the head | `all levels 0..7 (22 masks) + 4 of the 4 masks at level 8 (-55.76355)`; `uniquely determined: True` |
| `ties.py` | number of bytewise maximizers among the 24 strongest | 11,476 of 65,536 pairs have more than one maximiser; 72 tied active bytes among the 24 masks |
| `fourth2.py` | profile sums and the two cost rules behind Section 4.2 | `sum tau^2 = 2^-97.938`, `sum tau^4 = 2^-213.382`, `sum tau^6 = 2^-326.187` |
| `t24.py` | tau^2, tau^4 and the cross-term bound over the 24 strongest | `log2 sum tau^2 = -106.272`, `log2 sum tau^4 = -216.881`, relative bound `-69.003` |
| `triple_count.py` | Section 4.1 pair counts and the approximation count of the necessary condition in Section 4.2 | nonzero pairs `11,093,111 / 11,193,038 / 11,032,069 / 11,082,491` (as in the paper); approximations `538,930,000 = 2^29.005523` for the optimal support and `2,154,559,625 = 2^31.004746` over the four supports; the condition holds |
| `verify_W2.py` | span of one 22 + 2 selection of the 24 strongest (used by `ties.py`) | `python verify_W2.py 22,24`: rank 24, 6,254,429 non-zero; the canonical (22,23) selection gives 6,138,951 and is enumerated by `verify_list.py` |

### search

`global_support_enumeration.cs` and `global_support_verify.cs` enumerate every support with
exactly eighteen active S-boxes and screen those with fewer, and both find the same four,
each feasible with activity 18.
`global_optimum_scan.py` evaluates the exact optimum of those four supports.
`feas.py`, `feas2.py` and `structure_check.py` check feasibility and the dimensions 16
and 8, and `screen24.py` screens the choice of the last two masks. The remaining scripts
search the nested spans of the profile and return the 24 triples that span W;
`verify_list.py` in `attack_complexity/distinguishing` enumerates the resulting span.

| Script | Paper object | Expected output |
| --- | --- | --- |
| `global_support_enumeration.cs` | Section 3.3 support enumeration, Table 2 | `eq18 all=158317600 screened=373544 feasible=4 same=4`, `lower all=314668232 screened=552044 feasible=0` |
| `global_support_verify.cs` | the same enumeration by row-space membership | the same totals and the same four hits |
| `global_support_matrix.py` | byte matrices and the four MDS blocks behind the proof | `256` basis pullbacks agree, all `276` minors nonzero |
| `global_optimum_scan.py` | Section 3.3 and Table 2, exact optimum of the four supports | `mu=7070 ... log2tau=-54.770580312`, one optimal pair with 100 triples; three at `-55.155870468` |
| `feas.py` | random sparse feasibility of the 0/1 model | `feasible witness found: False` |
| `feas2.py` | structured feasibility with gamma = sigma(L(alpha)) | `structured hits: 6` |
| `structure_check.py` | Section 3.2 dimensions of B_mu and C_mu | `dim B = 16, dim C = 8, \|Theta\| = 2^24` for all four patterns |
| `screen24.py` | rank screening of the six 22 + 2 selections | `rank384 = 24` for all six, `rank(B,C) = 20` or `21` |
| `verify_space.py` | the two basis-selection strategies; writes `sei_nested.json` next to itself | `nested best: k=1 log2 T=221.5536`, `greedy best: k=1 log2 T=221.5536` |
| `search_space.py` | nested spans of the k strongest masks | `best k=1 log2 T=221.5536 log2 SEI=-219.0823` |
| `pair_search.py` | pairs and triples from a 400-mask pool | `best pair: SEI -218.6562`; `best triple: SEI -218.3277` |
| `push_k24.py` | extends the nested search to k = 24; writes `sei_nested_24.json` next to itself | `k=21 ... k=24 log2 SEI = -216.9048 ... -216.8437` |
| `rank_check.py` | GF(2) rank of the 24 strongest complete triples | `rank of the 24 strongest masks = 24` |
| `crosscheck_sei.py` | independent SEI for k = 1, 2, 3 and sampled k = 24 | `k=1 direct SEI = -219.082321`, `k=2 = -218.656208`, `k=3 = -218.327675` |

## Attack complexity

All costs below are base-2 logarithms of data, time and memory.

### single

Single-approximation fast correlation attack, Meier and Staffelbach (1989) and Selcuk (2008).
Gives the cost of Section 3.4.

| Script | Computes | Expected output |
| --- | --- | --- |
| `cost_single.py` | Table 1, second row (Section 3.4), and Eq. (12) | `Bg = 241`: `M = 2^227.637`, `N = 2^250.318`, `T_tot = 2^250.130` (success probability 0.9) |
| `cost_designers.py` | Table 1, designers' approximation recomputed under the model of Section 3.4 | `Bg = 243`: `N = 2^251.266`, `T_tot = 2^251.633`, `Mem = 2^251.266` |
| `audit_attack_costs.py` (historical) | earlier revision: designers' rule and older constants, not Table 1 | `bg=241 ... time=250.919215250`; designers' trail under the rule of Section 3.4, `bg=243 ... time=252.201402061`; designers' rule, `bg=248 ... time=257.186283588`; optimum under the designers' rule, `bg=246 ... time=255.896018098` |

### vectorial

The current paper's vectorial attack uses `cost_v29.py` with the 29-dimensional span W of
`data/w29_opt.json`. The scripts marked historical below belong to the earlier V_26 model
of a previous revision and are kept as the revision record.

Vectorial fast correlation attack, Zhang, Liu, Meier, Sun, Feng and Wu (ASIACRYPT 2025).
The current paper uses the 29-dimensional span W of `data/w29_opt.json`, whose capacity is
Cap_2(W) = 2^-211.887. The rule of Theorem 4 gives Q = 4 B_g ln 2 / Cap_2(W) and
N_c = 2 (Q 2^(l - B_g))^(1/2) samples; the time is (Q 2^(l - B_g))^(1/2) + B_g 2^B_g + Q, the memory
is max(N_c, 29 2^B_g), and the success probability is 0.9. `cost_v29.py` scans B_g and prints
the vectorial row of Table 1.

| Script | Computes | Expected output |
| --- | --- | --- |
| `cap_w29.py` | Capacities of the span W behind Sections 4.2 and 4.3 | `Cap_2(W) = 2^-211.887`, `Cap_3(W) = 2^-321.64`. Gray-code enumeration of the 2^29 - 1 nonzero elements, about ten minutes |
| `cost.py` (historical) | earlier revision: v-scan at fixed Bg | `v = 26: log2 N = 226.010` |
| `cost_w29.py` (historical) | earlier revision: final costs of the V_26 model | `v = 29`, `B_g = 241`; data `2^248.952`, time `2^250.208`, memory `2^248.952`; gains `0.866/0.572/0.866`; the same success probability 0.9 |
| `bg_opt.py` (historical) | the B_g scan of Section 4.2 with the two later passes and the sensitivity to the three further supports | `B_g = 78`; first stage `N = 224.554`, `T = 230.309`, `M = 82.700`; later passes `216` bits (`N = 228.927`, `T = 229.538`) and `218` bits (`N = 118.396`, `T = 224.907`); total data `228.927`, time `230.996`, memory `228.927`; gain `19.923` bits in time, `21.101` in data; with capacity `2^-216.520327` the time falls `0.167` bits, data and memory unchanged |
| `coset_other.py` (historical) | per-support effect on the capacity of W (Section 4.2) | each strongest further triple gives `coset sum4 = 2^-220.623482`; `log2 SEI_2` rises by `0.098` |
| `bg_scan_v.py` (historical) | earlier revision: auxiliary robustness scan over v and B_g | auxiliary scan only; uses the corrected first-stage accounting of Section 4.2 |
| `coset_v28.py` (historical) | capacity of V_28 (Section 4.2) | `coset sum4 = 2^-222.395499`; `SEI_2(V_28) = 2^-216.741826`; first-stage data falls 0.029 bits |
| `coset_v27.py` (historical) | capacity of V_27 (Section 4.2) | `coset sum4 = 2^-222.560324`; `SEI_2(V_27) = 2^-216.770773`; first-stage data falls 0.026 bits |
| `coset_all.py` (historical) | total effect of the three further feasible supports on the capacity of W (Section 4.2) | singles `2^-220.623482`, pairs `2^-441.246964`/`2^-373.606336`, triple `2^-594.229818`; total `log2 SEI_2` rise `0.2768`; first-stage data fall `0.2768` bits (the change of the totals is printed by `bg_opt.py`) |
| `sei_v26.py` (historical) | earlier revision: power sums of the span V_26 | `SEI_2(V_26) = 2^-216.797094`, `SEI_3(V_26) = 2^-327.184547`, `log2 N = 226.010` |
| `tie_sensitivity.py` (historical) | earlier revision: tie-breaking rule of the 26 representatives: 78 tied active bytes, and the power sums for the smallest, largest and random maximizer | `rank 26` for every rule; smallest maximizer reproduces the stored basis; `log2 SEI_2 = -216.797094` (smallest), `-216.798145` (largest), `-216.829548` (random seed 20261118); `log2 SEI_3 = -327.184547 / -327.184618 / -327.193051`; the change of `log2 N` is at most `0.017` bits |
| `sei_nested.json`, `sei_nested_24.json` (historical) | cached capacities for v = 1..20 and v = 21..24, read by `cost.py` | the same files that `verify_space.py` and `push_k24.py` regenerate |

### distinguishing

Distinguishing attack, linear masking of Nyberg and Wallen (2006), the multidimensional
capacity of Nyberg and Hermelin (2007) and the vectorized approximations of Yang, Johansson
and Maximov (2020). Gives the cost of Section 4.3.

| Script | Computes | Expected output |
| --- | --- | --- |
| `profile_supports.py` | profiles of the four feasible supports (Section 4.1) | optimal `11093111/3295/-54.771`; others `11193038/3165`, `11032069/3266`, `11082491/3299`, all `-55.156` |
| `verify_list.py` (historical) | enumerates the earlier 24-mask span of `../data/w24.json` (the W of the paper is the 29-triple basis in `../data/w29_opt.json`) | rank 24, 6,138,951 non-zero, `log2_sum4=-216.8436669675`, `log2_sum6=-327.2032268545` |
| `verify_mask_relations.py` | separated-time linear masking kernel ranks | `T=(0, 2, 3) rank=383 nullity=1`, `T=(0, 1, 2, 4) rank=480 nullity=32` |

## Reduced-scale validation

The scripts in `reduced_scale/` implement the byte analogue of SNOW-Axn used in
supplementary reduced-scale experiments: an eight-byte LFSR with the byte recurrence and the multipliers of the
design, a three-byte FSM with the AES S-box, the bit rotation sigma and L = I, and
the three-word linear approximation. They run with Python 3.10 and numpy only; on a
machine whose default `python` is a different distribution without numpy, use
`python3.10`.

| Script | Paper object | Expected output |
| --- | --- | --- |
| `build_tables.py` | the tables of the analogue (GF(2^8), S-box, alpha, beta, sigma, LAT, ILAT) | the tables used by the other scripts, built from scratch |
| `verify.py` | earlier revision: structure checks | all checks V1 to V9 pass; the piling-up identity at clock zero by exhaustive enumeration; the two equivalent forms of e(t); both mask conventions |
| `search_masks.py` | earlier revision: mask search over 255^3 masks | `111` triples with `log2 abs(tau) = -9.000`; three linearly independent; predicted span capacity `2^-34.415` |
| `monte_carlo.py` | earlier revision: single-clock estimates at N = 2^24 and 2^26 | `t1 = +1.9688e-3`, `t2 = +1.9155e-3`, `t3 = +1.8990e-3`, `w5 = +1.016e-4`, `w7 = -5.52e-5` at N = 2^26, standard error `2^-13` |
| `exact_folded.py` | earlier revision: folded correlations and capacity | `d = 1` ratios `-4.0 / -6.0 / -50.0 / -409.6 / 0`; `d = 3` ratio exactly one; capacity `d = 1` `2^-24.681` against the prediction `2^-34.415`; `d = 3` capacity `2^-34.415` |
| `collect_results.py` | earlier revision: regenerates the tables of the experiment report | the tables quoted in supplementary reduced-scale experiments |

The Monte Carlo run at N = 2^26 takes about 47 seconds, the exact folded computation
about 6 seconds, and the remaining scripts a few seconds each.

## Data

`../data/w29_opt.json` is the 29-triple basis of the span W used in the paper and the
input of `cost_v29.py` and `cap_w29.py`. It records `log2_Cap2 = -211.887010` and
`log2_Cap3 = -321.639799` and the 29 triples. The earlier bases (`w24.json`, `w26.json`,
`w24_opt.json`, `w26_opt.json`, `w29.json`) belong to earlier revisions and are kept as
the revision record; `../data/w24.log` is the recorded output of the last
`verify_list.py` run.

## Licence

MIT, see `../LICENSE`.

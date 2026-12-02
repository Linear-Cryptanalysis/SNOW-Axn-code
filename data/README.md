# Data

`w29_opt.json` is the current basis: 29 triples spanning the span W of the paper,
drawn from all four feasible supports. It records the capacities of Sections 4.2
and 4.3 as `log2_Cap2 = -211.887010` and `log2_Cap3 = -321.639799`, and it is the
input of `code/attack_complexity/vectorial/cost_v29.py` and
`code/attack_complexity/vectorial/cap_w29.py`.

| file | status | content |
| --- | --- | --- |
| `w29_opt.json` | **current** | 29 triples spanning W; `log2_Cap2 = -211.887010`, `log2_Cap3 = -321.639799` |
| `w26_opt.json` | historical | earlier 26-dimensional optimal basis |
| `w24_opt.json` | historical | earlier 24-dimensional optimal basis |
| `w24.json` | historical | 24-triple basis from the earlier profile-only revision |
| `w26.json` | historical | 26-triple basis from the earlier profile-only revision |
| `w29.json` | historical | earlier 29-triple basis with three supports |

The historical JSON files keep the field names `log2_SEI2` and `log2_SEI3` of the
earlier revision; the current file uses `log2_Cap2` and `log2_Cap3`, matching the
capacity notation of the paper.

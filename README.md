# Code and data for "Linear Cryptanalysis of SNOW-Axn"

Code and data behind the computational results of the paper. The paper itself is not in
this repository. SNOW-Axn is a 256-bit AEAD stream cipher for 6G.

The paper determines the exact maximum of the absolute correlation over all three-clock
linear approximations of the cipher. The designers' approximation has absolute correlation
2^-55.741 and came from a constraint-programming search. Enumerating every support with
eighteen active S-boxes leaves four supports, and the supports with fewer than eighteen
active S-boxes all fail, so the exact optimum is 2^-54.771, compared with the designers'
2^-55.741. From the keystream, the optimal
approximation recovers the LFSR state in time 2^250.130 and in data and memory 2^250.318,
and the 29-triple vectorial attack lowers this to 2^248.020 in time and 2^248.130 in data
and memory at success probability 0.9. The remaining 384 FSM bits follow with 2^128
guesses. Without a known state, the strongest approximations give a distinguisher on a
29-triple span W that needs 2^321.64 keystream words.

The repository is <https://github.com/Linear-Cryptanalysis/SNOW-Axn-code>.

## Layout

    code/                              Python and C# scripts, see code/README.md for the script list
    code/mask_search/correlation/      LAT and ILAT tables, byte factorisation, correlations
    code/mask_search/search/           support enumeration, exact optimum, feasibility and dimension checks
    code/attack_complexity/            single, vectorial and distinguishing attack costs
    data/                              spanning bases of the vectorial attacks

## Reproducing the results

    python code/mask_search/correlation/verify.py
    python code/mask_search/search/global_optimum_scan.py
    python code/attack_complexity/single/cost_single.py
    python code/attack_complexity/single/cost_designers.py
    python code/attack_complexity/vectorial/cost_v29.py

The first prints the two correlations, -54.7706 and -55.7414. `cost_single.py` and
`cost_designers.py` print the two single-attack rows of Table 1: M = 2^227.637,
N = 2^250.318 and T_tot = 2^250.130 for the paper's approximation, and N = 2^251.266 and
T_tot = 2^251.633 for the designers' approximation under the same model. `cost_v29.py`
prints 2^248.130 / 2^248.020 / 2^248.130 for the vectorial attack together with the gains
over the single approximation. `code/VERIFICATION.md` maps every other script to the
number it reproduces.

The final vectorial result uses `data/w29_opt.json`, 29 optimal triples of rank 29 drawn
from all four supports:

    python code/attack_complexity/vectorial/cost_v29.py
    basis triples: 29
    Cap_2(W) = 2^-211.887010
    optimal B_g = 239
    data  = 2^248.130
    time  = 2^248.020
    memory= 2^248.130
    gains: data 2.188, time 2.110, memory 2.188

The v = 29 point is the best point of the joint (v, B_g) scan. It is not a global
optimality claim. The v = 24 and v = 26 bases are kept from the revision record.

## Requirements

Python 3.10 or newer with numpy. The last full run used Python 3.10.11 and numpy 2.0.2
on Windows. The two C# enumerations need the .NET SDK or Mono. Each defines a class with
a static `Run()` method and no entry point, so compile it together with a one-line `Main`
that calls `SnowSupports.Run()` or `IndependentEnumeration.Run()`, for example

    dotnet new console -o enum
    cp code/mask_search/search/global_support_enumeration.cs enum/
    printf 'public static class Program { public static void Main() { SnowSupports.Run(); } }' > enum/Program.cs
    dotnet run --project enum

The scripts locate `verify.py` and the data from their own path, so they run from any
directory.

## Data

`data/w29_opt.json` is the 29-triple basis of the span W used in the paper, the input of
`cost_v29.py` and `cap_w29.py`. The earlier bases `w24.json`, `w26.json`, `w24_opt.json`,
`w26_opt.json` and `w29.json` belong to earlier revisions and are kept as the revision
record; `data/w24.log` is the recorded output of the last `verify_list.py` run.

## Runtime

`cap_w29.py` enumerates 2^29 span elements in about ten minutes, the two C# enumerations
take about ten seconds each including the build, and the other current scripts finish in
seconds. The scripts of the earlier revisions, such as `verify_list.py`, `sei_v26.py` and
`push_k24.py`, are kept as the revision record and are not needed for the results.

## Licence

Code and data are released under the MIT licence, see `LICENSE`.

## Citation

    @misc{snowa2026,
      title  = {Linear Cryptanalysis of {SNOW-Axn}},
      author = {{The SNOW-Axn authors}},
      year   = {2026},
      note   = {Manuscript, venue pending}
    }

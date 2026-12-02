"""Enumerates the span of the 29 triples in data/w29_opt.json in Gray-code order
and prints Cap_2(W) and Cap_3(W), the capacities used in Sections 4.2 and 4.3.
A full run touches 2^29 - 1 elements and takes about half an hour. Pass a chunk
count as the first argument to stop early (the sums are then partial)."""

import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(CODE, "mask_search", "correlation"))
from verify import LAT, ILAT, L, Linv, sigma, pullback  # noqa: E402

DATA = os.path.normpath(os.path.join(CODE, "..", "data", "w29_opt.json"))
K = 29
LO = 15
HI = K - LO
CH = 1 << 18
FULL = (1 << K) // CH
NEG = -1e6


def to_bytes(h):
    return [int(h[2 * i:2 * i + 2], 16) for i in range(16)]


def log_table(tab):
    out = np.full((256, 256), NEG, dtype=np.float32)
    nz = np.abs(tab.astype(np.int32)) > 0
    out[nz] = np.log2(np.abs(tab.astype(np.int32))[nz] / 256.0)
    return out


def halve(basis):
    """Look-up tables for the low LO bits and the high HI bits of the span."""
    lo = np.zeros((1 << LO, 16), dtype=np.uint8)
    for j in range(LO):
        lo[1 << j:2 << j] = lo[:1 << j] ^ basis[j]
    hi = np.zeros((1 << HI, 16), dtype=np.uint8)
    for j in range(HI):
        hi[1 << j:2 << j] = hi[:1 << j] ^ basis[LO + j]
    return lo, hi


d = json.load(open(DATA, encoding="utf-8"))
ents = d["triples"]
Ab_ = np.array([to_bytes(e["A"]) for e in ents], dtype=np.uint8)
Bb_ = np.array([to_bytes(e["B"]) for e in ents], dtype=np.uint8)
Cb_ = np.array([to_bytes(e["C"]) for e in ents], dtype=np.uint8)
Pb_ = np.array([[pullback(int.from_bytes(bytes(r), "little"), Linv) >> (8 * i) & 0xff
                 for i in range(16)] for r in Bb_], dtype=np.uint8)
Qb_ = np.array([[pullback(int.from_bytes(bytes(r), "little"),
                          lambda s: Linv(sigma(L(s)))) >> (8 * i) & 0xff
                 for i in range(16)] for r in Cb_], dtype=np.uint8)

LOG_L = log_table(LAT)
LOG_I = log_table(ILAT)
TAB = {name: halve(b) for name, b in
       (("A", Ab_), ("B", Bb_), ("C", Cb_), ("P", Pb_), ("Q", Qb_))}


def spread(name, idx):
    lo, hi = TAB[name]
    return lo[idx & ((1 << LO) - 1)] ^ hi[idx >> LO]


def log2_tau(A, B, C, P, Q):
    lg = np.zeros(A.shape[0], dtype=np.float32)
    for l in range(16):
        lg += LOG_L[P[:, l], Q[:, l]]
        lg += LOG_I[C[:, l] ^ B[:, l], A[:, l]]
        lg += LOG_I[C[:, l], A[:, l]]
    return lg


def check_basis():
    """The 29 basis triples must reproduce the correlations of Table 4."""
    bad = 0
    for k in range(K):
        idx = np.array([1 << k] if k < LO else [1 << (k - LO) << LO])
        A = spread("A", idx)
        B = spread("B", idx)
        C = spread("C", idx)
        P = spread("P", idx)
        Q = spread("Q", idx)
        lg = float(log2_tau(A, B, C, P, Q)[0])
        if abs(lg + 54.7706) > 1e-3 and abs(lg + 55.1559) > 1e-3:
            print("basis triple %d has log2|tau| = %.6f" % (k + 1, lg))
            bad += 1
    if bad:
        raise SystemExit("basis check failed for %d triples" % bad)


def main():
    check_basis()
    nchunks = int(sys.argv[1]) if len(sys.argv) > 1 else FULL
    nchunks = min(nchunks, FULL)
    sum4 = 0.0
    sum6 = 0.0
    t0 = time.time()
    for start in range(0, nchunks * CH, CH):
        idx = np.arange(start, start + CH, dtype=np.int64)
        g = idx ^ (idx >> 1)                      # Gray-code order
        A = spread("A", g)
        B = spread("B", g)
        C = spread("C", g)
        P = spread("P", g)
        Q = spread("Q", g)
        lg = log2_tau(A, B, C, P, Q)
        if start == 0:
            lg[0] = NEG
        sum4 += float(np.exp2(4.0 * lg, dtype=np.float64).sum(dtype=np.float64))
        sum6 += float(np.exp2(6.0 * lg, dtype=np.float64).sum(dtype=np.float64))
        if (start // CH) % 128 == 0:
            print("chunk %d/%d  %.0fs  log2 Cap_2 = %.4f  log2 Cap_3 = %.4f"
                  % (start // CH, nchunks, time.time() - t0,
                     math.log2(sum4), math.log2(sum6)), flush=True)
    print("Cap_2(W) = 2^%.6f" % math.log2(sum4))
    print("Cap_3(W) = 2^%.6f" % math.log2(sum6))
    if nchunks == FULL:
        assert abs(math.log2(sum4) + 211.887) < 1e-3
        assert abs(math.log2(sum6) + 321.64) < 1e-2


if __name__ == "__main__":
    main()

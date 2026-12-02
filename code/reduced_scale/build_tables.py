#!/usr/bin/env python3.10
"""Lookup tables for the reduced-scale SNOW-Axn analogue.

Builds the AES S-box from scratch, the alpha and beta companion-matrix maps,
the sigma rotations and the linear approximation table. The functions tau and
tau_unit predict the three-clock correlation from those tables.
"""

import numpy as np

MASK = 0xFF
SHIFT = 3  # sigma = rotl3

# GF(2^8) for the AES S-box, polynomial x^8+x^4+x^3+x+1 = 0x11B

def gf_mul(a, b, poly=0x11B):
    """Product in GF(2^8) modulo poly, slow reference implementation."""
    r = 0
    for _ in range(8):
        if b & 1:
            r ^= a
        b >>= 1
        hi = a & 0x80
        a = (a << 1) & MASK
        if hi:
            a ^= poly & MASK
    return r


def _parity_table():
    return np.array([bin(x).count("1") & 1 for x in range(256)], dtype=np.uint8)


def build_aes_sbox():
    """AES S-box built from scratch, inversion in GF(2^8) followed by the affine map."""
    inv = np.zeros(256, dtype=np.uint8)
    for x in range(1, 256):
        for y in range(1, 256):
            if gf_mul(x, y) == 1:
                inv[x] = y
                break
    def rotl8(v, s):
        return ((v << s) | (v >> (8 - s))) & MASK
    sbox = np.zeros(256, dtype=np.uint8)
    for x in range(256):
        v = int(inv[x])
        sbox[x] = v ^ rotl8(v, 1) ^ rotl8(v, 2) ^ rotl8(v, 3) ^ rotl8(v, 4) ^ 0x63
    return sbox


# alpha and beta are the companion-matrix maps of the two design polynomials

ALPHA_REDUCE = 0x39  # alpha^8 = 1 + alpha^3 + alpha^4 + alpha^5
BETA_REDUCE = 0xA5   # beta^8  = 1 + beta^2 + beta^5 + beta^7


def _mul_by_root_table(reduce_byte):
    """Table of the linear map v -> root*v in the polynomial basis 1, root, ..."""
    t = np.zeros(256, dtype=np.uint8)
    for v in range(256):
        out = (v << 1) & MASK
        if v & 0x80:
            out ^= reduce_byte
        t[v] = out
    return t


def _rotl_table(s):
    return np.array([((v << s) | (v >> (8 - s))) & MASK for v in range(256)],
                    dtype=np.uint8)


# Linear approximation table

def build_lat(sbox):
    """LAT[a][b] = sum_x (-1)^{a.x ^ b.S(x)} as int16 (range [-256,256])."""
    x = np.arange(256, dtype=np.int64)
    par = _parity_table()
    # W[a][x] = (-1)^{a.x}
    W = 1 - 2 * par[(np.arange(256)[:, None] & x[None, :])].astype(np.int16)
    # Ws[b][x] = (-1)^{b.S(x)}
    Ws = W[:, sbox.astype(np.int64)]
    return (W.astype(np.int32) @ Ws.T.astype(np.int32)).astype(np.int16)


# Table bundle

class Tables:
    __slots__ = ("sbox", "inv_sbox", "parity", "lat", "alpha", "beta",
                 "rotl", "rotr")

    def __init__(self):
        self.sbox = build_aes_sbox()
        self.inv_sbox = np.zeros(256, dtype=np.uint8)
        self.inv_sbox[self.sbox] = np.arange(256, dtype=np.uint8)
        self.parity = _parity_table()
        self.lat = build_lat(self.sbox)
        self.alpha = _mul_by_root_table(ALPHA_REDUCE)
        self.beta = _mul_by_root_table(BETA_REDUCE)
        self.rotl = _rotl_table(SHIFT)
        self.rotr = _rotl_table(8 - SHIFT)

    # Scalar cipher primitives, used by verify.py and exact_folded.py
    def lfsr_advance_scalar(self, u):
        a, b = int(self.alpha[0]), int(self.beta[0])  # unused, kept explicit
        u = [int(v) & MASK for v in u]
        return [
            int(self.alpha[u[0]]) ^ u[1] ^ u[3],
            int(self.alpha[u[1]]) ^ u[2] ^ u[4],
            int(self.alpha[u[2]]) ^ u[3] ^ u[5],
            int(self.alpha[u[3]]) ^ u[4] ^ u[6],
            int(self.beta[u[4]]) ^ u[5] ^ u[7],
            int(self.beta[u[5]]) ^ u[6] ^ u[0],
            int(self.beta[u[6]]) ^ u[7] ^ u[1],
            int(self.beta[u[7]]) ^ u[0] ^ u[2],
        ]

    # Vectorized LFSR step, u is a list of eight uint8 arrays
    def lfsr_advance(self, u):
        u0, u1, u2, u3, u4, u5, u6, u7 = u
        a, b = self.alpha, self.beta
        return [a[u0] ^ u1 ^ u3,
                a[u1] ^ u2 ^ u4,
                a[u2] ^ u3 ^ u5,
                a[u3] ^ u4 ^ u6,
                b[u4] ^ u5 ^ u7,
                b[u5] ^ u6 ^ u0,
                b[u6] ^ u7 ^ u1,
                b[u7] ^ u0 ^ u2]

    # Vectorized FSM step
    def fsm_advance(self, r1, r2, r3, h_next):
        n1 = self.rotl[r2 ^ r3 ^ h_next]
        n2 = self.sbox[r1]
        n3 = self.sbox[r2]
        return n1, n2, n3

    def block_vectors(self, r1, r2, r3):
        """Return the three byte-valued block quantities A,B,C with
        e = a.A ^ b.B ^ c.C for any linear masks a,b,c."""
        A = self.inv_sbox[r2] ^ self.inv_sbox[r3]
        B = r1 ^ r2
        C = self.rotl[r2 ^ r3] ^ self.sbox[r1]
        return A, B, C


TABLES = None


def get_tables():
    global TABLES
    if TABLES is None:
        TABLES = Tables()
    return TABLES


# Prediction helpers

def sigma_inv(c):
    """c' = sigma^-1(c) (rotr by 3) for a 0..255 integer."""
    return int(((c >> SHIFT) | (c << (8 - SHIFT))) & MASK)


def tau_unit(a, b, c, T=None):
    """Integer numerator of the piling-up correlation. The correlation is
    tau_unit / 2^24."""
    T = T or get_tables()
    cp = sigma_inv(c)
    return int(T.lat[b][c]) * int(T.lat[a][(b ^ cp) & MASK]) * int(T.lat[a][cp])


def tau(a, b, c, T=None):
    return tau_unit(a, b, c, T) / 16777216.0


def tau_note_formula(a, b, c, T=None):
    """The expression as printed in the work order, with LAT[b][c'] as the
    first factor. verify.py uses it to show that it does not match the toy as
    defined."""
    T = T or get_tables()
    cp = sigma_inv(c)
    return int(T.lat[b][cp]) * int(T.lat[a][(b ^ cp) & MASK]) * int(T.lat[a][cp])


if __name__ == "__main__":
    T = get_tables()
    print("AES S-box [0:16] =", [int(v) for v in T.sbox[:16]])
    print("alpha table [0:8] =", [int(v) for v in T.alpha[:8]])
    print("beta  table [0:8] =", [int(v) for v in T.beta[:8]])
    print("sigma identity: c.sigma(y) == sigma^-1(c).y for all c,y:",
          all(bin(c & int(T.rotl[y])).count("1") % 2 ==
              bin(sigma_inv(c) & int(y)).count("1") % 2
              for c in range(256) for y in range(256)))
    print("max |LAT| =", int(np.abs(T.lat).max()))

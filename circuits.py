"""Battery equivalent circuits used for the measured spectra (numpy only).

Circuit: L0 - R0 - n x (R || CPE) - (C2 || open Warburg), with n = 1, 2 or 3 arcs.
Parameters are in fitting units: log10 for every positive parameter, linear for CPE exponents.
Same formulas as bat.py, without the PyTorch dependency.
"""
import numpy as np

CLASSES = ["1arc", "2arc", "3arc"]
NARC = [1, 2, 3]
K = 3


def names(k):
    n = ["L0", "R0"]
    for a in range(NARC[k]):
        n += [f"R{a+1}", f"Q{a+1}", f"n{a+1}"]
    return n + ["C2", "Wr", "Wt"]


NP = np.array([len(names(k)) for k in range(K)])
MAXP = int(NP.max())
LIN = np.zeros((K, MAXP), bool)
for _k in range(K):
    for _j, _n in enumerate(names(_k)):
        LIN[_k, _j] = _n.startswith("n")


def zfrom(k, v, f):
    """Impedance of circuit class k. v: (n, NP[k]) in fitting units; f: (m,) in Hz. Returns (n, m) complex."""
    v = np.atleast_2d(np.asarray(v, float))
    w = 2 * np.pi * np.asarray(f, float)[None, :]
    p = {x: (v[:, j] if LIN[k, j] else 10 ** v[:, j])[:, None] for j, x in enumerate(names(k))}
    z = 1j * w * p["L0"] + p["R0"]
    for a in range(NARC[k]):
        R, Q, n = p[f"R{a+1}"], p[f"Q{a+1}"], p[f"n{a+1}"]
        z = z + R / (1 + R * Q * (1j * w) ** n)
    s = np.sqrt(1j * w * p["Wt"])
    W = p["Wr"] / (s * np.tanh(s))
    return z + 1 / (1 / W + 1j * w * p["C2"])

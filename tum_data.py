"""Read the TUM impedance dataset (Lin et al., 2026, doi:10.14459/2025mp1838532) into one record per spectrum.

Expects the two files Impedance_data_with_ECM_A.txt (two-arc fits) and Impedance_data_with_ECM_B.txt
(one-arc fits) in RAW_DIR, as unpacked by download_data.py. The record order is the order used for the
released model outputs in intermediate/tum_outputs.npz.
"""
import os
import numpy as np
import pandas as pd

from circuits import LIN, NP

RAW_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "tum", "m1838532", "Impedance_data")
KEYS = ["Cell", "Temperature", "loop", "SoC"]
SPLIT = {"tune": ["a1", "b1", "d1"], "cal": ["a2", "b2", "c1"], "test": ["a3", "a4", "b3", "b4", "c2", "d2"]}


def _records(X, model):
    out = []
    for key, s in X.groupby(KEYS, sort=False):
        s = s.sort_values("frequency")
        r = s.iloc[0]
        if model == 1:   # two arcs
            v, k = [r.L0, r.R0, r.Rsei, r.CPEsei_0, r.CPEsei_1, r.Rct, r.CPEdl_0, r.CPEdl_1, r.C2, r.Wo1, r.Wo2], 1
        else:            # one arc
            v, k = [r.L0, r.R0, r.Rmulti, r.CPEmulti_0, r.CPEmulti_1, r.C2, r.Wo1, r.Wo2], 0
        v = np.array(v, float)
        u = np.where(LIN[k, :NP[k]], v, np.log10(np.abs(v) + 1e-30))
        out.append(dict(Cell=key[0], Temp=key[1], loop=key[2], SoC=key[3], y=k,
                        f=s.frequency.values, Z=s.Re.values + 1j * s.Im.values, p_authors=u))
    return out


def load_records(raw_dir=RAW_DIR):
    """One row per spectrum: cell, temperature, loop, SoC, label (0 = one arc, 1 = two arcs),
    frequencies, impedance, the authors' parameters (fitting units) and the cell split."""
    a = pd.read_csv(os.path.join(raw_dir, "Impedance_data_with_ECM_A.txt"), sep=r"\s+")
    b = pd.read_csv(os.path.join(raw_dir, "Impedance_data_with_ECM_B.txt"), sep=r"\s+")
    df = pd.DataFrame(_records(a, 1) + _records(b, 3))
    df["set"] = df.Cell.map({c: s for s, cs in SPLIT.items() for c in cs})
    return df


def check_alignment(df, outputs):
    """True if the records are in the same order as the released model outputs."""
    return (np.array_equal(df.Cell.values.astype(str), outputs["key_cell"])
            and np.array_equal(df.Temp.values, outputs["key_temp"])
            and np.array_equal(df.loop.values, outputs["key_loop"])
            and np.array_equal(df.SoC.values, outputs["key_soc"]))

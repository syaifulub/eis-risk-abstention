"""Label budget for a new domain (Section 5.4, Supplementary S4): theoretical floor and cells-versus-spectra resampling.

Usage: python experiments/06_label_budget.py OUT_DIR      (seconds; needs only intermediate/tum_outputs.npz)
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import beta

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import reproduce_tables as RT  # noqa: E402


def theory(delta=0.05):
    """Smallest number of answered calibration spectra that can certify risk r when the observed error is a fraction of r."""
    rows = []
    for r in [0.02, 0.05, 0.10, 0.20]:
        for fr in [0.0, 0.25, 0.5, 0.75]:
            for n in range(5, 200001):
                d = delta / int(np.ceil(np.log2(n)))
                k = int(np.floor(fr * r * n))
                ub = 1.0 if k == n else beta.ppf(1 - d, k + 1, n - k)
                if ub < r:
                    rows.append(dict(risk=r, error_over_risk=fr, min_answered_calibration_spectra=n))
                    break
    return pd.DataFrame(rows)


def empirical(draws=200, seed=2026):
    O = RT.load_outputs()
    P, _ = RT.systems(O)
    p = P["Boosting (selected)"]
    y, split, cells = O["label"], O["split"], O["key_cell"]
    conf, err = p.max(1), p.argmax(1) != y
    te = split == "test"
    pool = np.unique(cells[(split == "cal") | (split == "tune")])
    idx = {c: np.where(cells == c)[0] for c in pool}
    rng = np.random.default_rng(seed)
    rows = []
    for kc in [1, 2, 3, 4, 6]:
        for m in [25, 50, 100, 200, 400]:
            for r in (0.05, 0.10):
                res = []
                for _ in range(draws):
                    cs = rng.choice(pool, kc, replace=False)
                    s = np.concatenate([rng.choice(idx[c], min(m, len(idx[c])), replace=False) for c in cs])
                    t = RT.sgr(conf[s], err[s], r)
                    if t is None:
                        res.append((0, 0.0, np.nan))
                        continue
                    a = conf[te] >= t
                    res.append((1, a.mean(), err[te][a].mean()))
                res = np.array(res)
                ok = res[:, 0] == 1
                rows.append(dict(cells=kc, spectra_per_cell=m, labels=kc * m, risk=r, share_certified=ok.mean(),
                                 answered_median=np.median(res[ok, 1]) if ok.any() else 0.0,
                                 share_violating=np.mean(res[ok, 2] > r) if ok.any() else np.nan,
                                 error_answered_max=np.nanmax(res[ok, 2]) if ok.any() else np.nan))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    os.makedirs(out, exist_ok=True)
    A = theory()
    A.to_csv(os.path.join(out, "LabelBudget_theory.csv"), index=False)
    print(A.pivot(index="error_over_risk", columns="risk", values="min_answered_calibration_spectra"))
    B = empirical()
    B.to_csv(os.path.join(out, "LabelBudget_empirical.csv"), index=False)
    print(B.pivot_table(index="cells", columns=["risk", "spectra_per_cell"], values="share_certified").round(2))

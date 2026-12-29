import numpy as np
from scipy.optimize import least_squares
import qs

CL = qs.CLASSES


def tod(c, v):
    return {n: (v[j] if qs.islin(n) else 10 ** v[j]) for j, n in enumerate(qs.CIRC[c])}


def fit_one(c, f, z, init, lo, hi, nfev=400):
    k = len(qs.CIRC[c])
    lo, hi = lo[:k], hi[:k]
    x0 = np.clip(np.nan_to_num(init[:k], nan=0.0), lo + 1e-6, hi - 1e-6)

    def res(v):
        r = (qs.zq(c, tod(c, v), f) - z) / np.abs(z)
        r = np.concatenate([r.real, r.imag])
        return np.where(np.isfinite(r), r, 1e3)

    s = least_squares(res, x0, bounds=(lo, hi), max_nfev=nfev, x_scale="jac")
    N = 2 * len(z)
    rss = max(2 * s.cost, 1e-300)
    bic = N * np.log(rss / N) + k * np.log(N)
    zm = qs.zq(c, tod(c, s.x), f)
    mape = float(np.mean(np.abs(zm - z) / np.abs(z)))
    return s.x, bic, mape


def all_job(a):
    """a = (f, z, inits[K, MAXP], LO[K, MAXP], HI[K, MAXP]) -> BIC[K], params list, MAPE[K]"""
    f, z, inits, LO, HI = a
    out = [fit_one(c, f, z, inits[k], LO[k], HI[k]) for k, c in enumerate(CL)]
    return np.array([o[1] for o in out]), [o[0] for o in out], np.array([o[2] for o in out])

import time
import numpy as np
from scipy.optimize import differential_evolution, dual_annealing
import qs
import qsfit


def _cost(c, f, z):
    names = qs.CIRC[c]
    lin = np.array([qs.islin(n) for n in names])

    def cost(X):
        X = np.asarray(X, float)
        one = X.ndim == 1
        if one:
            X = X[:, None]
        d = {n: (X[j] if lin[j] else 10 ** X[j]) for j, n in enumerate(names)}
        r = (qs.zq(c, d, f) - z) / np.abs(z)
        v = np.sum(np.abs(r) ** 2, -1)
        v = np.where(np.isfinite(v), v, 1e12)
        return float(v[0]) if one else v

    return cost


def mape(c, f, z, v):
    return float(np.mean(np.abs(qs.zq(c, qsfit.tod(c, v), f) - z) / np.abs(z)))


def bench(a):
    """a = (c, f, z, init_resnet, lo, hi, seed) -> {method: (mape, seconds)}"""
    c, f, z, init, lo, hi, seed = a
    k = len(qs.CIRC[c])
    lo, hi = lo[:k], hi[:k]
    out = {}
    t = time.time(); v, _, m = qsfit.fit_one(c, f, z, init, lo, hi); out["ResNet pra-fit + CNLS"] = (m, time.time() - t)
    t = time.time(); v, _, m = qsfit.fit_one(c, f, z, np.random.default_rng(seed).uniform(lo, hi), lo, hi); out["CNLS awal acak"] = (m, time.time() - t)
    cost = _cost(c, f, z)
    t = time.time()
    r = differential_evolution(cost, list(zip(lo, hi)), seed=seed, vectorized=True, updating="deferred", polish=True)
    out["Differential evolution"] = (mape(c, f, z, r.x), time.time() - t)
    t = time.time()
    r = dual_annealing(cost, list(zip(lo, hi)), seed=seed, maxfun=20000)
    out["Simulated annealing"] = (mape(c, f, z, r.x), time.time() - t)
    return out

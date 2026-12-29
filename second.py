"""Second-domain circuits: L0 - R0 - n x (R || CPE), n = 1..4, without a diffusion tail.

Impedance is normalised by a per-spectrum scale s (median |Z|), so the library is free of units.
Fitting units: log10 for L0, R0, R, Q; linear for CPE exponents n.
"""
import numpy as np
from scipy.optimize import least_squares

K = 4
NARC = [1, 2, 3, 4]


def names(k):
    n = ["L0", "R0"]
    for a in range(NARC[k]):
        n += [f"R{a+1}", f"Q{a+1}", f"n{a+1}"]
    return n


NP = np.array([len(names(k)) for k in range(K)])
MAXP = int(NP.max())
LIN = np.zeros((K, MAXP), bool)
for _k in range(K):
    for _j, _n in enumerate(names(_k)):
        LIN[_k, _j] = _n.startswith("n")


def zfrom(k, v, f):
    v = np.atleast_2d(np.asarray(v, float))
    w = 2 * np.pi * np.asarray(f, float)[None, :]
    z = 1j * w * 10 ** v[:, 0:1] + 10 ** v[:, 1:2]
    for a in range(NARC[k]):
        R, Q, n = 10 ** v[:, 2 + 3 * a:3 + 3 * a], 10 ** v[:, 3 + 3 * a:4 + 3 * a], v[:, 4 + 3 * a:5 + 3 * a]
        z = z + R / (1 + R * Q * (1j * w) ** n)
    return z


def sort_arcs(k, v):
    v = np.atleast_2d(v).copy()
    if NARC[k] < 2:
        return v
    b = np.stack([v[:, 2 + 3 * a:5 + 3 * a] for a in range(NARC[k])], 1)
    tau = (b[:, :, 0] + b[:, :, 1]) / b[:, :, 2]
    o = np.argsort(tau, 1)
    b = np.take_along_axis(b, o[:, :, None], 1)
    v[:, 2:2 + 3 * NARC[k]] = b.reshape(len(v), -1)
    return v


def bounds(k, f):
    """Broad bounds in normalised units; time constants limited to two decades beyond the measured window."""
    lo = [-12, -3]
    hi = [-2, 1]
    for _ in range(NARC[k]):
        lo += [-4, -8, 0.3]
        hi += [1.5, 4, 1.0]
    return np.array(lo, float), np.array(hi, float)


def resid(v, k, f, Z):
    zm = zfrom(k, v, f)[0]
    r = (zm - Z) / np.abs(Z)
    return np.r_[r.real, r.imag]


def fit_multistart(k, f, Z, nstart=5, seed=0, x0=None):
    """CNLS (trust-region reflective, modulus weighting) from several random starts; returns params, rss, bic."""
    rng = np.random.default_rng(seed)
    lo, hi = bounds(k, f)
    w = 2 * np.pi * f
    best = None
    starts = [] if x0 is None else [np.clip(x0, lo + 1e-6, hi - 1e-6)]
    for _ in range(nstart):
        v = lo + (hi - lo) * rng.uniform(0.2, 0.8, len(lo))
        # place arc time constants inside the measured window
        lt = np.sort(rng.uniform(np.log10(1 / w.max()), np.log10(1 / w.min()), NARC[k]))
        for a in range(NARC[k]):
            R = rng.uniform(-1.5, 0)
            n = rng.uniform(0.6, 0.95)
            v[2 + 3 * a:5 + 3 * a] = [R, n * lt[a] - R, n]
        v[1] = np.log10(max(np.real(Z).min(), 1e-3))
        starts.append(np.clip(v, lo + 1e-6, hi - 1e-6))
    for v0 in starts:
        try:
            r = least_squares(resid, v0, args=(k, f, Z), bounds=(lo, hi), method="trf", x_scale="jac", max_nfev=600)
        except Exception:
            continue
        if best is None or r.cost < best.cost:
            best = r
    rss = 2 * best.cost
    N = 2 * len(f)
    bic = N * np.log(rss / N) + NP[k] * np.log(N)
    return sort_arcs(k, best.x)[0], rss, bic


def sample(k, n, f, rng, ratio_rng=(-0.7, 1.0), L_rng=(-3.0, -0.3), n_rng=(0.6, 1.0), min_sep=1.0, min_frac=0.1):
    """Library in normalised units, set relative to R0 = 1 so that every arc stays visible:
    total arc resistance / R0 = 10**U(ratio_rng) (tuning SOEC fits: 0.6-1.5), w_max*L / R0 = 10**U(L_rng),
    arc time constants inside the measured window and at least `min_sep` decades apart, each arc carrying at
    least `min_frac` of the total arc resistance, CPE exponents U(n_rng)."""
    w = 2 * np.pi * np.asarray(f)
    ltmin, ltmax = np.log10(1 / w.max()) + 0.2, np.log10(1 / w.min()) - 0.2
    out = np.zeros((n, NP[k]))
    i = 0
    while i < n:
        lt = np.sort(rng.uniform(ltmin, ltmax, NARC[k]))
        if NARC[k] > 1 and np.min(np.diff(lt)) < min_sep:
            continue
        frac = rng.dirichlet(np.ones(NARC[k]))
        if frac.min() < min_frac:
            continue
        Rtot = 10 ** rng.uniform(*ratio_rng)
        nn = rng.uniform(*n_rng, NARC[k])
        v = [rng.uniform(*L_rng) - np.log10(w.max()), 0.0]
        for a in range(NARC[k]):
            R = Rtot * frac[a]
            v += [np.log10(R), nn[a] * lt[a] - np.log10(R), nn[a]]
        out[i] = v
        i += 1
    return out


def to_ref(f, Z, fref):
    """log|Z| and unwrapped phase interpolated onto the reference grid (end values held outside the measured range)."""
    o = np.argsort(f)
    f, Z = f[o], Z[o]
    lf = np.log10(fref)
    m = np.interp(lf, np.log10(f), np.log10(np.abs(Z)))
    ph = np.interp(lf, np.log10(f), np.unwrap(np.angle(Z)))
    return 10 ** m * np.exp(1j * ph)


def feat(Z):
    """(n, m) complex -> (n, 5, m): centred log|Z|, phase, normalised Z', -Z'', log-level."""
    m = np.log10(np.abs(Z))
    off = m.mean(1, keepdims=True)
    mx = np.abs(Z).max(1, keepdims=True)
    return np.stack([m - off, np.angle(Z) / (np.pi / 2), Z.real / mx, -Z.imag / mx,
                     np.repeat(off, Z.shape[1], 1) / 3], 1).astype(np.float32)


def corrupt(Z, w, rng, smin=1e-3, smax=1e-2, p_art=0.5, Lmax=0.05, Cmax=0.05):
    """Proportional complex noise 0.1-1 %; with probability p_art an extra lead inductance and stray capacitance."""
    Z = np.array(Z, complex, ndmin=2)
    n = len(Z)
    art = rng.random(n) < p_art
    L = np.where(art, rng.uniform(0, Lmax, n), 0)[:, None] * np.abs(Z[:, [np.argmax(w)]]) / w.max()
    Cs = np.where(art, rng.uniform(0, Cmax, n), 0)[:, None] / (w.max() * np.abs(Z).max(1, keepdims=True))
    Z = Z + 1j * w * L
    Z = Z / (1 + 1j * w * Cs * Z)
    s = rng.uniform(smin, smax, (n, 1))
    return Z * (1 + s * (rng.standard_normal(Z.shape) + 1j * rng.standard_normal(Z.shape)))


def simulate(fref, n_per_class, seed, **kw):
    rng = np.random.default_rng(seed)
    w = 2 * np.pi * fref
    X, y = [], []
    for k in range(K):
        v = sample(k, n_per_class, fref, rng, **kw)
        Z = corrupt(zfrom(k, v, fref), w, rng)
        ok = np.isfinite(Z).all(1) & (np.abs(Z) > 0).all(1)
        X.append(feat(Z[ok]))
        y.append(np.full(ok.sum(), k))
    return np.concatenate(X), np.concatenate(y)


def train_cnn(X, y, seed=0, epochs=10, w=32, lr=2e-3):
    """Classification-only ResNet-1D (same blocks as the battery model)."""
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)

    class Block(nn.Module):
        def __init__(s, i, o, stride):
            super().__init__()
            s.a = nn.Sequential(nn.Conv1d(i, o, 5, stride, 2), nn.BatchNorm1d(o), nn.GELU(), nn.Conv1d(o, o, 5, 1, 2), nn.BatchNorm1d(o))
            s.sk = nn.Identity() if (i == o and stride == 1) else nn.Sequential(nn.Conv1d(i, o, 1, stride), nn.BatchNorm1d(o))
            s.act = nn.GELU()

        def forward(s, x):
            return s.act(s.a(x) + s.sk(x))

    net = nn.Sequential(nn.Conv1d(5, w, 5, 1, 2), nn.BatchNorm1d(w), nn.GELU(), Block(w, w, 1), Block(w, 2 * w, 2),
                        Block(2 * w, 2 * w, 1), Block(2 * w, 4 * w, 2), nn.AdaptiveAvgPool1d(1), nn.Flatten(),
                        nn.Linear(4 * w, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, K))
    Xt, yt = torch.tensor(X), torch.tensor(y)
    B = 256
    steps = max(1, len(y) // B)
    opt = torch.optim.AdamW(net.parameters(), lr / 1.5, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps * epochs)
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(y))
        for j in range(steps):
            i = perm[j * B:(j + 1) * B]
            loss = nn.functional.cross_entropy(net(Xt[i]), yt[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
    net.eval()
    return net


def predict_cnn(net, X):
    import torch
    with torch.no_grad():
        return torch.cat([torch.softmax(net(torch.tensor(X[i:i + 4000])), 1) for i in range(0, len(X), 4000)]).numpy()


def drt(f, Z, lam=0.1, ntau=60, ext=1.0):
    """Tikhonov-regularised DRT (second-difference penalty) by NNLS, with R0, L and a series capacitance; as for TUM."""
    from scipy.optimize import nnls
    f = np.asarray(f, float)
    w = 2 * np.pi * f
    tmin = np.log10(1 / (2 * np.pi * f.max())) - ext
    tmax = np.log10(1 / (2 * np.pi * f.min())) + ext
    lt = np.linspace(tmin, tmax, ntau)
    tau = 10 ** lt
    d = np.log(10) * (lt[1] - lt[0])
    Kd = 1 / (1 + 1j * w[:, None] * tau[None, :]) * d
    az = np.abs(Z)[:, None]
    Acols = np.hstack([np.ones((len(w), 1)), 1j * w[:, None], Kd, -1j / w[:, None]])
    A = np.vstack([(Acols / az).real, (Acols / az).imag])
    b = np.r_[(Z / az[:, 0]).real, (Z / az[:, 0]).imag]
    D = np.zeros((ntau - 2, Acols.shape[1]))
    for j in range(ntau - 2):
        D[j, 2 + j:2 + j + 3] = [1, -2, 1]
    sc = np.abs(Z).mean()
    A2 = np.vstack([A, np.sqrt(lam) * D / sc])
    b2 = np.r_[b, np.zeros(ntau - 2)]
    x, _ = nnls(A2, b2, maxiter=2000)
    return lt, x[2:2 + ntau]


def npeaks(lt, g, f, prom=0.02, cut=0.0):
    """Number of DRT peaks with prominence >= prom * max inside the measured time-constant window."""
    from scipy.signal import find_peaks
    lo = np.log10(1 / (2 * np.pi * np.max(f)))
    hi = np.log10(1 / (2 * np.pi * np.min(f))) - cut
    pk, _ = find_peaks(np.r_[0, g, 0], prominence=prom * g.max())
    pk = pk - 1
    return int(np.sum((lt[pk] >= lo) & (lt[pk] <= hi)))


def kk_floor(f, Z):
    """Linear Kramers-Kronig fit with R0, L, a series capacitance and M = n/3 (8-40) RC elements on a log grid over the
    measured time constants; returns the rms relative residual (the 'KK floor' of the out-of-library check)."""
    f = np.asarray(f, float)
    Z = np.asarray(Z, complex)
    w = 2 * np.pi * f
    M = int(min(40, max(8, len(f) // 3)))
    tau = np.logspace(np.log10(1 / w.max()), np.log10(1 / w.min()), M)
    A = np.hstack([np.ones((len(w), 1)), 1 / (1 + 1j * w[:, None] * tau[None, :]), 1j * w[:, None], -1j / w[:, None]])
    az = np.abs(Z)[:, None]
    x, *_ = np.linalg.lstsq(np.vstack([(A / az).real, (A / az).imag]), np.r_[(Z / np.abs(Z)).real, (Z / np.abs(Z)).imag], rcond=None)
    return float(np.sqrt(np.mean(np.abs((A @ x - Z) / np.abs(Z)) ** 2) / 2))


def flag_threshold(ratios, alpha=0.01):
    """Finite-sample (1 - alpha) quantile of in-library ratios: the ceil((n+1)(1-alpha))-th smallest value."""
    c = np.sort(np.asarray(ratios))
    k = int(np.ceil((len(c) + 1) * (1 - alpha)))
    return float(c[min(k, len(c)) - 1])

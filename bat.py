"""Battery equivalent circuits for the TUM validation (L - R0 - n x (R||CPE) - (C2 || Wo)).
Fitting units: log10 for every positive parameter, linear for CPE exponents."""
import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import least_squares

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
    """v: (n, NP[k]) fitting units; f: (m,) Hz -> (n, m) complex"""
    v = np.atleast_2d(v)
    w = 2 * np.pi * np.asarray(f)[None, :]
    nm = names(k)
    p = {x: (v[:, j] if LIN[k, j] else 10 ** v[:, j])[:, None] for j, x in enumerate(nm)}
    z = 1j * w * p["L0"] + p["R0"]
    for a in range(NARC[k]):
        R, Q, n = p[f"R{a+1}"], p[f"Q{a+1}"], p[f"n{a+1}"]
        z = z + R / (1 + R * Q * (1j * w) ** n)
    s = np.sqrt(1j * w * p["Wt"])
    W = p["Wr"] / (s * np.tanh(s))
    return z + 1 / (1 / W + 1j * w * p["C2"])


def sort_arcs(k, v):
    """order arcs by time constant tau = (R Q)^(1/n), ascending, so regression targets are unique"""
    v = v.copy()
    if NARC[k] < 2:
        return v
    i0 = 2
    blocks = np.stack([v[:, i0 + 3 * a:i0 + 3 * a + 3] for a in range(NARC[k])], 1)  # (n, arcs, 3)
    tau = (blocks[:, :, 0] + blocks[:, :, 1]) / blocks[:, :, 2]  # log10 tau
    o = np.argsort(tau, 1)
    blocks = np.take_along_axis(blocks, o[:, :, None], 1)
    v[:, i0:i0 + 3 * NARC[k]] = blocks.reshape(len(v), -1)
    return v


def feat(Z):
    m = np.log10(np.abs(Z))
    off = m.mean(1, keepdims=True)
    mx = np.abs(Z).max(1, keepdims=True)
    return np.stack([m - off, np.angle(Z) / (np.pi / 2), Z.real / mx, -Z.imag / mx,
                     np.repeat(off, Z.shape[1], 1) / 3], 1).astype(np.float32)


class Block(nn.Module):
    def __init__(s, i, o, stride):
        super().__init__()
        s.a = nn.Sequential(nn.Conv1d(i, o, 5, stride, 2), nn.BatchNorm1d(o), nn.GELU(), nn.Conv1d(o, o, 5, 1, 2), nn.BatchNorm1d(o))
        s.sk = nn.Identity() if (i == o and stride == 1) else nn.Sequential(nn.Conv1d(i, o, 1, stride), nn.BatchNorm1d(o))
        s.act = nn.GELU()

    def forward(s, x):
        return s.act(s.a(x) + s.sk(x))


class ResNet1D(nn.Module):
    def __init__(s, nf, w=48, drop=0.1):
        super().__init__()
        s.body = nn.Sequential(nn.Conv1d(5, w, 5, 1, 2), nn.BatchNorm1d(w), nn.GELU(), Block(w, w, 1), Block(w, w, 1),
                               Block(w, 2 * w, 2), Block(2 * w, 2 * w, 1), Block(2 * w, 4 * w, 2), Block(4 * w, 4 * w, 1),
                               nn.Flatten())
        with torch.no_grad():
            nh = s.body(torch.zeros(2, 5, nf)).shape[1]
        s.head = nn.Sequential(nn.Linear(nh, 256), nn.GELU(), nn.Dropout(drop))
        s.cls = nn.Linear(256, K)
        s.reg = nn.Sequential(nn.Linear(256, 256), nn.GELU(), nn.Linear(256, K * MAXP))

    def forward(s, x):
        h = s.head(s.body(x))
        return s.cls(h), s.reg(h).view(-1, K, MAXP)


def train(X, y, T, pm, ps, seed, epochs=12, w=48, lr=1e-3, drop=0.1, wd=1e-2):
    torch.manual_seed(seed)
    net = ResNet1D(X.shape[2], w, drop)
    mask_k = torch.tensor(np.arange(MAXP)[None, :] < NP[:, None], dtype=torch.float32)
    X = torch.tensor(X)
    y = torch.tensor(y)
    Tn = torch.tensor(((T - pm[y.numpy()]) / ps[y.numpy()]).astype(np.float32))
    B = 256
    steps = max(1, len(y) // B)
    opt = torch.optim.AdamW(net.parameters(), lr / 1.5, weight_decay=wd)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps * epochs)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(y))
        for k in range(steps):
            i = perm[k * B:(k + 1) * B]
            lg, rg = net(X[i])
            r = rg[torch.arange(len(i)), y[i]]
            m = mask_k[y[i]]
            loss = nn.functional.cross_entropy(lg, y[i]) + ((r - Tn[i]).abs() * m).sum() / m.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
    net.eval()
    return net


def predict(net, X, pm, ps):
    with torch.no_grad():
        o = [net(torch.tensor(X[i:i + 4000])) for i in range(0, len(X), 4000)]
    return torch.softmax(torch.cat([a[0] for a in o]), 1).numpy(), torch.cat([a[1] for a in o]).numpy() * ps[None] + pm[None]


def fit_one(k, f, z, x0, lo, hi, nfev=400):
    lo, hi = lo[:NP[k]], hi[:NP[k]]
    x0 = np.clip(x0[:NP[k]], lo + 1e-9, hi - 1e-9)
    az = np.abs(z)

    def res(x):
        d = (zfrom(k, x[None], f)[0] - z) / az
        return np.r_[d.real, d.imag]
    try:
        r = least_squares(res, x0, bounds=(lo, hi), method="trf", max_nfev=nfev, x_scale="jac")
        x, rss = r.x, 2 * r.cost
    except Exception:
        x, rss = x0, float(np.sum(res(x0) ** 2))
    N = 2 * len(f)
    bic = N * np.log(max(rss, 1e-30) / N) + NP[k] * np.log(N)
    return x, rss, bic


def all_job(a):
    """a = (f, z, init (K, MAXP), lo (K, MAXP), hi (K, MAXP)) -> (bic (K,), [params], rss (K,))"""
    f, z, init, lo, hi = a
    P, R, Bc = [], [], []
    for k in range(K):
        x, rss, bic = fit_one(k, f, z, init[k], lo[k], hi[k])
        P.append(x); R.append(rss); Bc.append(bic)
    return np.array(Bc), P, np.array(R)


def multistart_job(a):
    """a = (f, z, lo, hi, nstart, seed): random starts inside the bounds, best of nstart per class"""
    f, z, lo, hi, ns, seed = a
    rng = np.random.default_rng(seed)
    P, R, Bc = [], [], []
    for k in range(K):
        best = None
        for s in range(ns):
            x0 = rng.uniform(lo[k], hi[k])
            x, rss, bic = fit_one(k, f, z, x0, lo[k], hi[k])
            if best is None or rss < best[1]:
                best = (x, rss, bic)
        P.append(best[0]); R.append(best[1]); Bc.append(best[2])
    return np.array(Bc), P, np.array(R)

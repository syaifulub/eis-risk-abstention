import time
import numpy as np
import torch
import torch.nn as nn
import qs

G = np.geomspace(10, 1e5, 40)
LG = np.log10(G)
CL = qs.CLASSES
K = len(CL)
NP = np.array([len(qs.CIRC[c]) for c in CL])
MAXP = int(NP.max())
LIN = np.zeros((K, MAXP), bool)
for _k, _c in enumerate(CL):
    for _j, _n in enumerate(qs.CIRC[_c]):
        LIN[_k, _j] = qs.islin(_n)


def to_grid(f, Z):
    """log|Z| and unwrapped phase interpolated onto G (end values held outside the measured range)."""
    o = np.argsort(f)
    f, Z = f[o], Z[o]
    m = np.interp(LG, np.log10(f), np.log10(np.abs(Z)))
    ph = np.interp(LG, np.log10(f), np.unwrap(np.angle(Z)))
    return 10 ** m * np.exp(1j * ph)


def feat(Zg):
    m = np.log10(np.abs(Zg))
    off = m.mean(1, keepdims=True)
    mx = np.abs(Zg).max(1, keepdims=True)
    return np.stack([m - off, np.angle(Zg) / (np.pi / 2), Zg.real / mx, -Zg.imag / mx,
                     np.repeat(off, Zg.shape[1], 1) / 3], 1).astype(np.float32)


def corrupt(Z, w, rng, smin=2e-3, smax=2e-2, p_art=0.5, Lmax=0.05, Cmax=0.05):
    """Z: (n, m) complex on axis w (m,). Noise 0.2-2 % (complex, proportional); with probability p_art a lead
    inductance (up to Lmax of |Z| at the highest frequency) and a stray parallel capacitance (up to Cmax)."""
    Z = np.array(Z, complex, ndmin=2)
    n = len(Z)
    art = rng.random(n) < p_art
    L = np.where(art, rng.uniform(0, Lmax, n), 0)[:, None] * np.abs(Z[:, [np.argmax(w)]]) / w.max()
    Cs = np.where(art, rng.uniform(0, Cmax, n), 0)[:, None] / (w.max() * np.abs(Z).max(1, keepdims=True))
    Z = Z + 1j * w * L
    Z = Z / (1 + 1j * w * Cs * Z)
    s = rng.uniform(smin, smax, (n, 1))
    return Z * (1 + s * (rng.standard_normal(Z.shape) + 1j * rng.standard_normal(Z.shape)))


def sample_params(k, base, lo, hi, n, rng):
    """bootstrap rows of training parameters (fitting units) with log-space jitter, clipped to the training range"""
    b = base[rng.integers(0, len(base), n)][:, :NP[k]]
    jit = np.where(LIN[k, :NP[k]], rng.normal(0, 0.03, b.shape), rng.normal(0, 0.3, b.shape))
    return np.clip(b + jit, lo, hi)


def zfrom(k, v, w):
    c = CL[k]
    d = {nm: (v[:, j] if qs.islin(nm) else 10 ** v[:, j]) for j, nm in enumerate(qs.CIRC[c])}
    return qs.zq(c, d, w)


class Block(nn.Module):
    def __init__(s, i, o, stride):
        super().__init__()
        s.a = nn.Sequential(nn.Conv1d(i, o, 5, stride, 2), nn.BatchNorm1d(o), nn.GELU(), nn.Conv1d(o, o, 5, 1, 2), nn.BatchNorm1d(o))
        s.sk = nn.Identity() if (i == o and stride == 1) else nn.Sequential(nn.Conv1d(i, o, 1, stride), nn.BatchNorm1d(o))
        s.act = nn.GELU()

    def forward(s, x):
        return s.act(s.a(x) + s.sk(x))


class ResNet1D(nn.Module):
    def __init__(s, w=48, drop=0.0):
        super().__init__()
        s.body = nn.Sequential(nn.Conv1d(5, w, 5, 1, 2), nn.BatchNorm1d(w), nn.GELU(), Block(w, w, 1), Block(w, w, 1),
                               Block(w, 2 * w, 2), Block(2 * w, 2 * w, 1), Block(2 * w, 4 * w, 2), Block(4 * w, 4 * w, 1),
                               nn.Flatten(), nn.Linear(4 * w * 10, 256), nn.GELU(), nn.Dropout(drop))
        s.cls = nn.Linear(256, K)
        s.reg = nn.Sequential(nn.Linear(256, 256), nn.GELU(), nn.Linear(256, K * MAXP))

    def forward(s, x):
        h = s.body(x)
        return s.cls(h), s.reg(h).view(-1, K, MAXP)


def train(X, y, T, pm, ps, seed, epochs=12, w=48, lr=3e-3, drop=0.0, wd=1e-2):
    torch.manual_seed(seed)
    net = ResNet1D(w, drop)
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
        o = [net(torch.tensor(X[i:i + 2000])) for i in range(0, len(X), 2000)]
    return torch.softmax(torch.cat([a[0] for a in o]), 1).numpy(), torch.cat([a[1] for a in o]).numpy() * ps[None] + pm[None]

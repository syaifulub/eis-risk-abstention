import time

import numpy as np, torch, torch.nn as nn
F = np.logspace(0,5,50); W = 2*np.pi*F
NAMES = ["R-C","R-(R||C)","R-(R||CPE)","Randles-Warburg","R-(RC)-(RC)"]
NPAR = [2,3,4,5,5]
LOGP = [[1,1],[1,1,1],[1,1,1,0],[1,1,1,0,1],[1,1,1,1,1]]   # 0 = linear (CPE exponent)

def zmodel(c,p,w=W):
    p = [np.asarray(v,float)[...,None] for v in p]; jw = 1j*w
    if c==0: Rs,C = p; return Rs + 1/(jw*C)
    if c==1: Rs,R,C = p; return Rs + R/(1+jw*R*C)
    if c==2: Rs,R,Q,n = p; return Rs + R/(1+R*Q*jw**n)
    if c==3:
        Rs,R,Q,n,s = p; zw = s*(1-1j)/np.sqrt(w)
        return Rs + 1/(Q*jw**n + 1/(R+zw))
    Rs,R1,C1,R2,C2 = p; return Rs + R1/(1+jw*R1*C1) + R2/(1+jw*R2*C2)

def lu(rng,a,b,n): return 10**rng.uniform(np.log10(a),np.log10(b),n)

def params(c,n,rng,ratio=(1.2,1000.)):
    Rs = lu(rng,10,1e3,n)
    if c==0: return [Rs, lu(rng,1e-8,1e-4,n)]
    if c==4:
        t1 = lu(rng,3e-6,1e-3,n); k = lu(rng,*ratio,n); R1 = lu(rng,1e2,3e4,n); R2 = R1*lu(rng,.3,3,n)
        return [Rs,R1,t1/R1,R2,t1*k/R2]
    R = lu(rng,1e2,1e5,n)
    if c==1: return [Rs,R,lu(rng,1e-8,1e-4,n)]
    Q = lu(rng,1e-7,1e-4,n)
    if c==2: return [Rs,R,Q,rng.uniform(.6,.92,n)]
    return [Rs,R,Q,rng.uniform(.75,1.0,n),lu(rng,1e2,1e4,n)]

def noise(Z,rng):
    n = len(Z); s = lu(rng,1e-3,2e-2,n)[:,None]
    return Z*(1 + s*(rng.standard_normal(Z.shape)+1j*rng.standard_normal(Z.shape)))

def base_meas(Z,rng):                       # same as first prototype
    n = len(Z); L = lu(rng,1e-8,1e-6,n)[:,None]
    return noise(Z + 1j*W*L, rng)

def known_artefacts(Z,rng):                 # lead inductance, stray C, amplifier delay, gain error
    n = len(Z)
    on = lambda: (rng.random(n)<.75)[:,None]
    L = lu(rng,1e-8,1e-5,n)[:,None]; Cs = lu(rng,1e-11,2e-10,n)[:,None]*on()
    fc = lu(rng,1e6,2e7,n)[:,None]; g = 1 + rng.uniform(-.01,.01,n)[:,None]
    Zc = Z + 1j*W*L
    Zc = Zc/(1 + 1j*W*Cs*Zc)
    Zc = Zc*g*np.where(on(), 1/(1+1j*F/fc), 1)
    return noise(Zc,rng)

def unseen_artefacts(Z,rng):                # never used in training: slow drift + 50 Hz pickup
    n = len(Z); d = rng.uniform(-.05,.05,n)[:,None]
    Zd = base_meas(Z,rng)*(1 + d/np.sqrt(F))
    near = np.exp(-0.5*(np.log10(F/50)/0.06)**2)
    amp = rng.uniform(.03,.10,n)[:,None]*np.exp(1j*rng.uniform(0,2*np.pi,n))[:,None]
    return Zd*(1 + amp*near)

MEAS = {"clean":base_meas, "known":known_artefacts, "unseen":unseen_artefacts}

def feats(Z):
    a = np.abs
    return np.stack([np.log10(a(Z)), np.angle(Z)/(np.pi/2), np.log10(a(Z.real)+1e-3), np.log10(a(Z.imag)+1e-3)],1).astype(np.float32)

def make(n_per,seed,cond="clean"):
    rng = np.random.default_rng(seed); Zs,Ps,ys = [],[],[]
    for c in range(5):
        p = params(c,n_per,rng); Z = zmodel(c,p)
        Z = MEAS[cond](Z,rng) if isinstance(cond,str) else cond(Z,rng)
        Zs.append(Z); P = np.zeros((n_per,5)); P[:,:NPAR[c]] = np.stack(p,1); Ps.append(P); ys += [c]*n_per
    return np.concatenate(Zs), np.concatenate(Ps), np.array(ys)

def scaled(P,y):                            # log10 (except CPE exponent)
    T = np.zeros_like(P)
    for c in range(5):
        m = y==c
        for j in range(NPAR[c]): T[m,j] = np.log10(P[m,j]) if LOGP[c][j] else P[m,j]
    return T

class Net(nn.Module):
    def __init__(s):
        super().__init__()
        blk = lambda i,o: nn.Sequential(nn.Conv1d(i,o,5,padding=2), nn.BatchNorm1d(o), nn.GELU(), nn.MaxPool1d(2))
        s.body = nn.Sequential(blk(4,32), blk(32,64), blk(64,96), nn.Flatten(), nn.Linear(576,192), nn.GELU())
        s.cls = nn.Linear(192,5)
        s.reg = nn.Sequential(nn.Linear(192,128), nn.GELU(), nn.Linear(128,25))
    def forward(s,x):
        h = s.body(x); return s.cls(h), s.reg(h).view(-1,5,5)

from scipy.optimize import least_squares
RNG_SIM = [[(10,1e3),(1e-8,1e-4)],[(10,1e3),(1e2,1e5),(1e-8,1e-4)],[(10,1e3),(1e2,1e5),(1e-7,1e-4),(.6,.92)],
           [(10,1e3),(1e2,1e5),(1e-7,1e-4),(.75,1.0),(1e2,1e4)],[(10,1e3),(1e2,3e4),(1e-10,1e-5),(30,9e4),(2e-9,1e1)]]
BND = []
for _c in range(5):
    BND.append((np.array([np.log10(a/10) if LOGP[_c][j] else .4 for j,(a,b) in enumerate(RNG_SIM[_c])]),
                np.array([np.log10(b*10) if LOGP[_c][j] else 1. for j,(a,b) in enumerate(RNG_SIM[_c])])))
def fit(c,z,init):
    lb,ub = BND[c]
    def res(v):
        r = (zmodel(c,[10**v[j] if LOGP[c][j] else v[j] for j in range(NPAR[c])])-z)/np.abs(z); return np.concatenate([r.real,r.imag])
    s = least_squares(res,np.clip(init[:NPAR[c]],lb+1e-6,ub-1e-6),bounds=(lb,ub),max_nfev=150,x_scale="jac")
    v = s.x.copy()
    if c==4 and v[1]+v[2] > v[3]+v[4]: v[[1,2,3,4]] = v[[3,4,1,2]]
    return v, 100*np.log(2*s.cost/100)+NPAR[c]*np.log(100)
def job(a):
    z,init = a; out = [fit(c,z,init[c]) for c in range(5)]
    return np.array([o[1] for o in out]), [o[0] for o in out]

from scipy.optimize import differential_evolution, dual_annealing
SIMB = [(np.array([np.log10(a) if LOGP[c][j] else a for j,(a,b) in enumerate(RNG_SIM[c])]),
         np.array([np.log10(b) if LOGP[c][j] else b for j,(a,b) in enumerate(RNG_SIM[c])])) for c in range(5)]
def tov(c,v): return [10**v[j] if LOGP[c][j] else v[j] for j in range(NPAR[c])]
def mape(c,v,z): return float(np.mean(np.abs(zmodel(c,tov(c,v))-z)/np.abs(z)))
def order(c,v):
    v = np.array(v,float).copy()
    if c==4 and v[1]+v[2] > v[3]+v[4]: v[[1,2,3,4]] = v[[3,4,1,2]]
    return v
def cost_vec(c,z):
    def f(x):                                   # x: (npar,) or (npar, S)
        x = np.atleast_2d(x.T).T if x.ndim==1 else x
        Zm = zmodel(c,[10**x[j] if LOGP[c][j] else x[j] for j in range(NPAR[c])])
        return np.sum(np.abs((Zm-z)/np.abs(z))**2,-1)
    return f
def de_fit(c,z,seed):
    f = cost_vec(c,z); lb,ub = SIMB[c]
    r = differential_evolution(lambda x: f(x), list(zip(lb,ub)), seed=seed, vectorized=True, updating="deferred", polish=True)
    return order(c,r.x)
def sa_fit(c,z,seed):
    f = cost_vec(c,z); lb,ub = SIMB[c]
    r = dual_annealing(lambda x: float(f(x)[0]) if np.ndim(f(x)) else float(f(x)), list(zip(lb,ub)), seed=seed, maxfun=20000)
    return order(c,r.x)
def rand_fit(c,z,seed):
    lb,ub = SIMB[c]; return fit(c,z,np.random.default_rng(seed).uniform(lb,ub))[0]
def bench_job(a):
    c,z,ptrue_v,init_hs,init_rn,seed = a; out = {}; t = {}
    for name,fn in [("CNLS awal acak",lambda: rand_fit(c,z,seed)),("Differential evolution",lambda: de_fit(c,z,seed)),
                    ("Simulated annealing",lambda: sa_fit(c,z,seed)),("Hua & Shen: CNN pra-fit + CNLS",lambda: fit(c,z,init_hs)[0])]+(
                    [("Kita: ResNet pra-fit + CNLS",lambda: fit(c,z,init_rn)[0])] if init_rn is not None else []):
        t0 = time.time(); v = fn(); t[name] = time.time()-t0; out[name] = v
    return out, t, mape(c,ptrue_v,z)
def bic_job(a):
    z,inits = a; r = [fit(c,z,inits[c]) for c in range(5)]
    return np.array([x[1] for x in r]), [x[0] for x in r]

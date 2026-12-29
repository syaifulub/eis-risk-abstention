# 03_quantumscape: code as it was run, cell by cell (see README).
# Cells that raised an error are left out. 'NEW KERNEL' marks where variables were reset.


# %% [bash] Download the AutoECM repository (QuantumScape EIS data)
# mkdir -p "$CS_WORKDIR/.cache/autoecm" && cd "$CS_WORKDIR/.cache/autoecm" && (test -d AutoECM || git clone --depth 1 https://github.com/BatteryDEV/AutoECM.git) 2>&1 | tail -3
# cd AutoECM && find . -type l -ls; ls -la; find . -maxdepth 3 -type f \( -name "*.csv" -o -name "*.md" \) -exec ls -la {} \; | head -40

# ======================================================================
# NEW KERNEL: A separate Python from here: the variables above aren't in it.
# ======================================================================

# %% [python] Load QuantumScape data, check the impedance formulas reproduce the stored spectra
import os, sys, numpy as np, pandas as pd, importlib
os.chdir(os.environ["CS_WORKDIR"]); sys.path.insert(0, os.getcwd())
D = ".cache/autoecm/AutoECM/data/"
qs_src = r'''
import numpy as np
CIRC = {
 "L-R-RCPE":           ["L1","R1","R2","CPE1_C","CPE1_t"],
 "L-R-RCPE-RCPE":      ["L1","R1","R2","CPE1_C","CPE1_t","R3","CPE2_C","CPE2_t"],
 "L-R-RCPE-RCPE-RCPE": ["L1","R1","R2","CPE1_C","CPE1_t","R3","CPE2_C","CPE2_t","R4","CPE3_C","CPE3_t"],
 "RC-G-G":             ["R1","C1","R_g1","t_g1","R_g2","t_g2"],
 "RC-RC-RCPE-RCPE":    ["R1","R2","R3","R4","C1","C2","CPE3_C","CPE4_C","CPE3_t","CPE4_t"],
 "RCPE-RCPE":          ["R1","R2","CPE1_t","CPE1_C","CPE2_t","CPE2_C"],
 "RCPE-RCPE-RCPE":     ["R1","R2","R3","CPE1_t","CPE1_C","CPE2_t","CPE2_C","CPE3_t","CPE3_C"],
 "RCPE-RCPE-RCPE-RCPE":["R1","R2","R3","R4","CPE1_t","CPE1_C","CPE2_t","CPE2_C","CPE3_t","CPE3_C","CPE4_t","CPE4_C"],
 "Rs_Ws":              ["R1","W1_R","W1_T","W1_p"]}
CLASSES = list(CIRC)
def islin(n): return n.endswith("_t") or n=="W1_p"      # exponents fitted on a linear scale, the rest in log10
def rcpe(w,R,Q,t): return R/(1+R*Q*(1j*w)**t)
def zq(name, d, w):
    """d: dict of parameter arrays (broadcastable), w: angular-frequency-like axis as stored"""
    g = lambda k: np.asarray(d[k],float)[...,None]
    if name=="RC-G-G":
        return g("R1")/(1+g("R1")*g("C1")*1j*w) + g("R_g1")/np.sqrt(1+1j*w*g("t_g1")) + g("R_g2")/np.sqrt(1+1j*w*g("t_g2"))
    if name=="Rs_Ws":
        p = g("W1_p")/6.5; x = (1j*w*g("W1_T"))**p
        return g("R1") + g("W1_R")*np.tanh(x)/x
    if name=="RC-RC-RCPE-RCPE":
        return g("R1")/(1+g("R1")*g("C1")*1j*w) + g("R2")/(1+g("R2")*g("C2")*1j*w) + rcpe(w,g("R3"),g("CPE3_C"),g("CPE3_t")) + rcpe(w,g("R4"),g("CPE4_C"),g("CPE4_t"))
    if name.startswith("L-R"):
        n = name.count("RCPE"); Z = 1j*w*g("L1") + g("R1")
        for k in range(n): Z = Z + rcpe(w,g(f"R{k+2}"),g(f"CPE{k+1}_C"),g(f"CPE{k+1}_t"))
        return Z
    n = name.count("RCPE"); Z = 0
    for k in range(n): Z = Z + rcpe(w,g(f"R{k+1}"),g(f"CPE{k+1}_C"),g(f"CPE{k+1}_t"))
    return Z
'''
open("qs.py","w").write(qs_src); import qs; importlib.reload(qs)
def r2a(s): return np.array([float(c.strip("[]")) for c in s.split(", ")])
def c2a(s): return np.array([complex(c.strip("[]").replace(" ","")) for c in s.split(", ")])
def load(f, labeled=True):
    df = pd.read_csv(D+f, index_col=0); df["freq"] = df.freq.apply(r2a); df["Z"] = df.Z.apply(c2a)
    if labeled: df["P"] = df.Parameters.apply(lambda s: {i.split(":")[0].strip(): float(i.split(":")[1]) for i in s.split(",")})
    return df
tr, te = load("train_data.csv"), load("test_data.csv")
print("train", len(tr), "test", len(te)); print(tr.Circuit.value_counts().to_string())
print("points per spectrum:", tr.freq.apply(len).describe()[["min","max"]].to_dict(), " freq min range", tr.freq.apply(min).min(), tr.freq.apply(min).max(), " max range", tr.freq.apply(max).min(), tr.freq.apply(max).max())
# which convention reproduces the stored spectra: freq as given, or 2*pi*freq?
for conv,mul in [("as stored",1.0),("2*pi*freq",2*np.pi)]:
    errs = {}
    for c in qs.CLASSES:
        s = tr[tr.Circuit==c].head(30)
        e = [np.median(np.abs(qs.zq(c,r.P,r.freq*mul)[0]-r.Z)/np.abs(r.Z)) for r in s.itertuples()]
        errs[c] = float(np.median(e))
    print(conv, {k:f"{v:.1e}" for k,v in errs.items()})
print("param names match:", all(set(r.P)==set(qs.CIRC[r.Circuit]) for r in tr.itertuples()))

# %% [python] Check why stored parameters do not reproduce the spectra (units, rounding, ordering)
from scipy.optimize import least_squares
for c in ["RCPE-RCPE","RC-G-G","Rs_Ws"]:
    r = tr[tr.Circuit==c].iloc[0]; print(c, r.Parameters[:300]); print("  freq", r.freq[:3], "...", r.freq[-1], len(r.freq))
def fitq(c,z,w,p0):
    names = qs.CIRC[c]; lin = np.array([qs.islin(n) for n in names])
    x0 = np.array([p0[n] if l else np.log10(max(p0[n],1e-30)) for n,l in zip(names,lin)])
    def res(x):
        d = {n:(x[i] if lin[i] else 10**x[i]) for i,n in enumerate(names)}; r_ = (qs.zq(c,d,w)[0]-z)/np.abs(z); return np.r_[r_.real,r_.imag]
    s = least_squares(res,x0,max_nfev=2000,x_scale="jac"); return s, {n:(s.x[i] if lin[i] else 10**s.x[i]) for i,n in enumerate(names)}
for c in qs.CLASSES:
    out = []
    for r in tr[tr.Circuit==c].head(10).itertuples():
        for mul in [1,2*np.pi]:
            s,_ = fitq(c,r.Z,r.freq*mul,r.P); out.append((mul, np.median(np.abs(s.fun))))
    a = np.array(out); print(c, "median residual after fitting from stored params: as stored %.1e, 2pi %.1e"%(np.median(a[a[:,0]==1,1]),np.median(a[a[:,0]!=1,1])))

# %% [python] Test with a global search whether the spectra are exactly reproducible by their labelled circuit
import warnings; warnings.filterwarnings("ignore")
from scipy.optimize import differential_evolution
def de_q(c,z,w,P,seed=0):
    names = qs.CIRC[c]; lin = np.array([qs.islin(n) for n in names])
    # search box: stored value +-2 decades (log) or exponent range
    lo = np.array([0.3 if l else np.log10(P[n])-2 for n,l in zip(names,lin)]); hi = np.array([(13.0 if n=="W1_p" else 1.2) if l else np.log10(P[n])+2 for n,l in zip(names,lin)])
    def cost(X):
        X = np.atleast_2d(X.T).T if X.ndim==1 else X
        d = {n:(X[i] if lin[i] else 10**X[i]) for i,n in enumerate(names)}
        r = (qs.zq(c,d,w)-z)/np.abs(z); v = np.sum(np.abs(r)**2,-1); return np.where(np.isfinite(v),v,1e9)
    r = differential_evolution(cost,list(zip(lo,hi)),seed=seed,vectorized=True,updating="deferred",maxiter=3000,tol=1e-12,polish=True)
    d = {n:(r.x[i] if lin[i] else 10**r.x[i]) for i,n in enumerate(names)}
    return float(np.mean(np.abs(qs.zq(c,d,w)[0]-z)/np.abs(z))), d
for c in ["RCPE-RCPE","Rs_Ws","RC-G-G","L-R-RCPE-RCPE"]:
    out = []
    for r in tr[tr.Circuit==c].head(6).itertuples():
        m1,_ = de_q(c,r.Z,r.freq,r.P); m2,d2 = de_q(c,r.Z,2*np.pi*r.freq,r.P)
        out.append((m1,m2))
    print(c, "MAPE after global fit  [as stored | 2pi]:", [(f"{a:.1e}",f"{b:.1e}") for a,b in out])
r = tr[tr.Circuit=="RCPE-RCPE"].iloc[0]; m,d = de_q("RCPE-RCPE",r.Z,2*np.pi*r.freq,r.P); print("example stored", r.P, "\n fitted", {k:float(f"{v:.3g}") for k,v in d.items()})

# %% [python] Redo the reconstruction check using all frequencies
for conv,mul in [("as stored",1.0),("2*pi*freq",2*np.pi)]:
    out = {}
    for c in qs.CLASSES:
        s = tr[tr.Circuit==c]
        e = np.array([np.median(np.abs(qs.zq(c,x.P,x.freq*mul)-x.Z)/np.abs(x.Z)) for x in s.itertuples()])
        out[c] = (np.median(e), np.mean(e<1e-3))
    print(conv, {k:(f"{a:.1e}", round(b,3)) for k,(a,b) in out.items()})
for nm,df in [("train",tr),("test",te)]:
    print(nm, "share with a negative real part: %.3f"%df.Z.apply(lambda z: (z.real<0).any()).mean())

# %% [python] Prepare QuantumScape data: common grid, calibration split, training augmentation from training labels only
import warnings; warnings.filterwarnings("ignore")
os.makedirs(".cache/qs", exist_ok=True)
G = np.geomspace(10, 1e5, 40); lg = np.log10(G)
def to_grid(f, Z):
    o = np.argsort(f); f, Z = f[o], Z[o]
    m = np.interp(lg, np.log10(f), np.log10(np.abs(Z))); ph = np.interp(lg, np.log10(f), np.unwrap(np.angle(Z)))
    return 10**m*np.exp(1j*ph)
def feat(Zg):   # (n,40) complex -> (n,5,40)
    m = np.log10(np.abs(Zg)); off = m.mean(1,keepdims=True); mx = np.abs(Zg).max(1,keepdims=True)
    return np.stack([m-off, np.angle(Zg)/(np.pi/2), Zg.real/mx, -Zg.imag/mx, np.repeat(off,40,1)/3],1).astype(np.float32)
CL = qs.CLASSES; K = len(CL); NP = [len(qs.CIRC[c]) for c in CL]; MAXP = max(NP)
LIN = np.zeros((K,MAXP),bool)
for k,c in enumerate(CL):
    for j,n in enumerate(qs.CIRC[c]): LIN[k,j] = qs.islin(n)
def pvec(c,P):   # parameters in fitting units (log10, exponents linear)
    return np.array([P[n] if qs.islin(n) else np.log10(P[n]) for n in qs.CIRC[c]])
ok_tr = tr.Z.apply(lambda z: (z.real>0).all()).values; ok_te = te.Z.apply(lambda z: (z.real>0).all()).values
print("dropped for non-positive real part: train", (~ok_tr).sum(), "test", (~ok_te).sum())
tr2 = tr[ok_tr].reset_index(drop=True); te2 = te[ok_te].reset_index(drop=True)
ytr_all = tr2.Circuit.map(CL.index).values; yte = te2.Circuit.map(CL.index).values
rng = np.random.default_rng(0); is_cal = np.zeros(len(tr2),bool)
for k in range(K):
    i = np.where(ytr_all==k)[0]; is_cal[rng.choice(i, int(round(0.2*len(i))), replace=False)] = True
Zg_tr = np.array([to_grid(r.freq,r.Z) for r in tr2.itertuples()]); Zg_te = np.array([to_grid(r.freq,r.Z) for r in te2.itertuples()])
T_tr = np.zeros((len(tr2),MAXP)); 
for i,r in enumerate(tr2.itertuples()): T_tr[i,:NP[ytr_all[i]]] = pvec(r.Circuit,r.P)
T_te = np.zeros((len(te2),MAXP))
for i,r in enumerate(te2.itertuples()): T_te[i,:NP[yte[i]]] = pvec(r.Circuit,r.P)
# augmentation: resample training-split parameter vectors with log-space jitter, simulate on the grid, add 0-0.5 % noise
fit_idx = np.where(~is_cal)[0]; AUG = 10000; Za, ya, Ta = [], [], []
for k,c in enumerate(CL):
    i = fit_idx[ytr_all[fit_idx]==k]; base = T_tr[rng.choice(i,AUG)][:,:NP[k]]
    lo, hi = T_tr[i,:NP[k]].min(0), T_tr[i,:NP[k]].max(0)
    jit = np.where(LIN[k,:NP[k]], rng.normal(0,0.03,base.shape), rng.normal(0,0.3,base.shape))
    v = np.clip(base+jit, lo, hi)
    d = {n:(v[:,j] if qs.islin(n) else 10**v[:,j]) for j,n in enumerate(qs.CIRC[c])}
    Z = qs.zq(c,d,G); s = rng.uniform(0,5e-3,(AUG,1))
    Z = Z*(1+s*(rng.standard_normal(Z.shape)+1j*rng.standard_normal(Z.shape)))
    good = np.isfinite(Z).all(1)&(Z.real>0).all(1)
    Za.append(Z[good]); ya.append(np.full(good.sum(),k)); T = np.zeros((good.sum(),MAXP)); T[:,:NP[k]] = v[good]; Ta.append(T)
Za, ya, Ta = np.concatenate(Za), np.concatenate(ya), np.concatenate(Ta)
print("augmented spectra", len(ya), np.bincount(ya))
# check that augmentation looks like the real training spectra: nearest-neighbour feature distance (real->real vs aug->real)
pm = np.zeros((K,MAXP)); ps = np.ones((K,MAXP))
for k in range(K):
    t = T_tr[fit_idx][ytr_all[fit_idx]==k][:,:NP[k]]; pm[k,:NP[k]] = t.mean(0); ps[k,:NP[k]] = t.std(0)+1e-6
np.savez_compressed(".cache/qs/data.npz", G=G, Zg_tr=Zg_tr, Zg_te=Zg_te, ytr=ytr_all, yte=yte, is_cal=is_cal, T_tr=T_tr, T_te=T_te, Za=Za, ya=ya, Ta=Ta, pm=pm, ps=ps, LIN=LIN, NP=np.array(NP))
tr2[["freq","Z","Circuit","P"]].to_pickle(".cache/qs/tr2.pkl"); te2[["freq","Z","Circuit","P"]].to_pickle(".cache/qs/te2.pkl")
print("train-fit", (~is_cal).sum(), "calibration", is_cal.sum(), "test", len(yte))

# %% [python] Train ResNet-1D for the 9 QuantumScape circuits (training spectra only, and with augmentation)
import torch, torch.nn as nn, time
torch.set_num_threads(2)
d = np.load(".cache/qs/data.npz"); globals().update({k:d[k] for k in d.files})
NPa = NP; K = len(NPa); MAXP = Ta.shape[1]
class Block(nn.Module):
    def __init__(s,i,o,stride):
        super().__init__()
        s.a = nn.Sequential(nn.Conv1d(i,o,5,stride,2),nn.BatchNorm1d(o),nn.GELU(),nn.Conv1d(o,o,5,1,2),nn.BatchNorm1d(o))
        s.sk = nn.Identity() if (i==o and stride==1) else nn.Sequential(nn.Conv1d(i,o,1,stride),nn.BatchNorm1d(o))
        s.act = nn.GELU()
    def forward(s,x): return s.act(s.a(x)+s.sk(x))
class ResNet1D(nn.Module):
    def __init__(s,w=48):
        super().__init__()
        s.body = nn.Sequential(nn.Conv1d(5,w,5,1,2),nn.BatchNorm1d(w),nn.GELU(),Block(w,w,1),Block(w,w,1),Block(w,2*w,2),Block(2*w,2*w,1),Block(2*w,4*w,2),Block(4*w,4*w,1),nn.Flatten(),
                               nn.Linear(4*w*10,256),nn.GELU())
        s.cls = nn.Linear(256,K); s.reg = nn.Sequential(nn.Linear(256,256),nn.GELU(),nn.Linear(256,K*MAXP))
    def forward(s,x): h = s.body(x); return s.cls(h), s.reg(h).view(-1,K,MAXP)
mask_k = torch.tensor(np.arange(MAXP)[None,:] < NPa[:,None], dtype=torch.float32)
def train(X,y,T,seed,epochs=20):
    torch.manual_seed(seed); net = ResNet1D()
    X = torch.tensor(X); y = torch.tensor(y); Tn = torch.tensor(((T-pm[y.numpy()])/ps[y.numpy()]).astype(np.float32))
    B = 256; steps = max(1,len(y)//B); opt = torch.optim.AdamW(net.parameters(),2e-3,weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt,3e-3,total_steps=steps*epochs)
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(y))
        for k in range(steps):
            i = perm[k*B:(k+1)*B]; lg_,rg = net(X[i]); r = rg[torch.arange(len(i)),y[i]]; m = mask_k[y[i]]
            loss = nn.functional.cross_entropy(lg_,y[i]) + ((r-Tn[i]).abs()*m).sum()/m.sum()
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    net.eval(); return net
def predict(net,X):
    with torch.no_grad(): o = [net(torch.tensor(X[i:i+2000])) for i in range(0,len(X),2000)]
    return torch.softmax(torch.cat([a[0] for a in o]),1).numpy(), (torch.cat([a[1] for a in o]).numpy()*ps[None]+pm[None])
Xtr = feat(Zg_tr); Xte = feat(Zg_te); Xa = feat(Za)
fit_i = np.where(~is_cal)[0]; cal_i = np.where(is_cal)[0]
T0 = time.time(); OUT = {}
for name,X,y,T,seeds,ep in [("raw",Xtr[fit_i],ytr[fit_i],T_tr[fit_i],[1],60),
                            ("aug",np.concatenate([Xtr[fit_i],Xa]),np.concatenate([ytr[fit_i],ya]),np.concatenate([T_tr[fit_i],Ta]),[1,2],20)]:
    for s in seeds:
        f = f".cache/qs/pred_{name}_{s}.npz"
        if os.path.exists(f): continue
        t = time.time(); net = train(X,y,T,s,ep); tf = time.time()-t
        pc,rc = predict(net,Xtr[cal_i]); pt,rt = predict(net,Xte)
        np.savez_compressed(f,pc=pc,rc=rc,pt=pt,rt=rt,tfit=tf); torch.save(net.state_dict(),f".cache/qs/net_{name}_{s}.pt")
        print(f"[{(time.time()-T0)/60:5.1f} min] {name} seed {s}: cal acc {100*(pc.argmax(1)==ytr[cal_i]).mean():.1f}  test acc {100*(pt.argmax(1)==yte).mean():.1f}  (fit {tf:.0f} s)",flush=True)
print("done")

# %% [python] CNLS fits of all 9 circuits (ResNet starting values) on calibration and test spectra
import qsfit, importlib, pickle; importlib.reload(qsfit)
from multiprocessing import Pool
tr2 = pd.read_pickle(".cache/qs/tr2.pkl"); te2 = pd.read_pickle(".cache/qs/te2.pkl")
E = {k:(np.load(".cache/qs/pred_aug_1.npz")[k]+np.load(".cache/qs/pred_aug_2.npz")[k])/2 for k in ["pc","rc","pt","rt"]}
LO = np.zeros((K,MAXP)); HI = np.ones((K,MAXP))
for k in range(K):
    t = T_tr[fit_i][ytr[fit_i]==k][:,:NPa[k]]
    LO[k,:NPa[k]] = np.where(LIN[k,:NPa[k]], t.min(0)-0.1, t.min(0)-1); HI[k,:NPa[k]] = np.where(LIN[k,:NPa[k]], t.max(0)+0.1, t.max(0)+1)
cal_df = tr2.iloc[cal_i]
jobs_c = [(r.freq, r.Z, E["rc"][n], LO, HI) for n,r in enumerate(cal_df.itertuples())]
jobs_t = [(r.freq, r.Z, E["rt"][n], LO, HI) for n,r in enumerate(te2.itertuples())]
t0 = time.time(); _ = [qsfit.all_job(j) for j in jobs_t[:6]]; print("seconds per spectrum (9 fits):", (time.time()-t0)/6, flush=True)
T0 = time.time()
with Pool(2) as pool:
    FC = pool.map(qsfit.all_job, jobs_c, chunksize=10); print(f"calibration done {(time.time()-T0)/60:.1f} min", flush=True)
    FT = pool.map(qsfit.all_job, jobs_t, chunksize=10); print(f"test done {(time.time()-T0)/60:.1f} min", flush=True)
pickle.dump(dict(FC=FC,FT=FT,LO=LO,HI=HI), open(".cache/qs/cnls_fits.pkl","wb"))
bc = np.array([f[0] for f in FC]); bt = np.array([f[0] for f in FT])
print("CNLS+BIC accuracy: calibration %.1f, test %.1f"%(100*(bc.argmin(1)==ytr[cal_i]).mean(), 100*(bt.argmin(1)==yte).mean()))
print("ResNet ensemble accuracy: calibration %.1f, test %.1f"%(100*(E["pc"].argmax(1)==ytr[cal_i]).mean(), 100*(E["pt"].argmax(1)==yte).mean()))
mt = np.array([f[2] for f in FT]); print("test MAPE of the true circuit fit: median %.2e, share < 1%%: %.3f"%(np.median(mt[np.arange(len(yte)),yte]), (mt[np.arange(len(yte)),yte]<0.01).mean()))

# %% [python] Evaluate on the QuantumScape test set: published comparison, network-physics fusion, conformal sets, guaranteed-risk abstention
from sklearn.metrics import f1_score
from scipy.stats import beta
from scipy.special import logsumexp
FCc = pickle.load(open(".cache/qs/cnls_fits.pkl","rb")); FC, FT = FCc["FC"], FCc["FT"]
yc = ytr[cal_i]
BC = np.array([f[0] for f in FC]); BT = np.array([f[0] for f in FT])
R = {k:np.load(".cache/qs/pred_raw_1.npz")[k] for k in ["pc","pt"]}
def fuse(p, Bm, a, T):
    l = a*np.log(np.clip(p,1e-12,1)) - (Bm-Bm.min(1,keepdims=True))/(2*T); return np.exp(l-logsumexp(l,1,keepdims=True))
# split calibration into A (tune fusion) and B (conformal / risk calibration), stratified
rng = np.random.default_rng(3); inA = np.zeros(len(yc),bool)
for k in range(K):
    i = np.where(yc==k)[0]; inA[rng.choice(i,len(i)//2,replace=False)] = True
best = None
for a in [0,0.25,0.5,1,2]:
    for T in [1,3,10,30,100,300,1000]:
        q = fuse(E["pc"][inA],BC[inA],a,T); ll = -np.mean(np.log(q[np.arange(inA.sum()),yc[inA]]+1e-12))
        if best is None or ll<best[0]: best = (ll,a,T)
print("fusion chosen on calibration half A: a=%s T=%s (log-loss %.3f)"%(best[1],best[2],best[0]))
a_,T_ = best[1],best[2]
PC = {"ResNet (latih asli)":R["pc"],"ResNet (latih+augmentasi)":E["pc"],"Fusi ResNet + CNLS/BIC":fuse(E["pc"],BC,a_,T_)}
PT = {"ResNet (latih asli)":R["pt"],"ResNet (latih+augmentasi)":E["pt"],"Fusi ResNet + CNLS/BIC":fuse(E["pt"],BT,a_,T_)}
# 1) classification vs published (Schaeffer et al. 2023, same official test split, 1865 spectra; ours 1864 after dropping 1 with negative real part)
rows = [dict(metode="Random forest (terbitan)",akurasi=42.25,F1_tertimbang=40.74,F1_makro=42.91,sumber="repositori AutoECM, results/clf/rf"),
        dict(metode="tsfresh + XGBoost (terbitan, terbaik)",akurasi=52.06,F1_tertimbang=51.69,F1_makro=54.19,sumber="repositori AutoECM, results/clf/xgb")]
for n,p in list(PT.items())+[("CNLS + BIC (awal dari ResNet)",None)]:
    pred = BT.argmin(1) if p is None else p.argmax(1)
    rows.append(dict(metode=n,akurasi=100*(pred==yte).mean(),F1_tertimbang=100*f1_score(yte,pred,average="weighted"),F1_makro=100*f1_score(yte,pred,average="macro"),sumber="dihitung di sini"))
C1 = pd.DataFrame(rows); C1.to_csv("results/QS_klasifikasi_vs_terbitan.csv",index=False); print(C1.round(2).to_string(index=False))
# 2) split conformal (LAC score) calibrated on half B
B_ = ~inA
rows = []
for n in PC:
    sB = 1-PC[n][B_][np.arange(B_.sum()),yc[B_]]; m = len(sB)
    for alpha in [0.10,0.05]:
        qh = np.quantile(sB, min(1,np.ceil((m+1)*(1-alpha))/m), method="higher")
        S = (1-PT[n]) <= qh; cov = S[np.arange(len(yte)),yte]; size = S.sum(1); single = size==1
        percls = [cov[yte==k].mean() for k in range(K)]
        rows.append(dict(model=n,target_cakupan=1-alpha,cakupan_uji=cov.mean(),rata_ukuran_himpunan=size.mean(),porsi_tunggal=single.mean(),
                         akurasi_bila_tunggal=(PT[n].argmax(1)==yte)[single].mean(),cakupan_kelas_terendah=min(percls)))
C2 = pd.DataFrame(rows); C2.to_csv("results/QS_conformal.csv",index=False); print(C2.round(3).to_string(index=False))
# 3) selective classification with guaranteed risk (Geifman & El-Yaniv 2017), calibrated on half B
def sgr(conf_cal, ok_cal, rstar, delta=0.05):
    o = np.argsort(-conf_cal); okc = ok_cal[o]; m = len(o); kq = int(np.ceil(np.log2(m))); d = delta/kq
    lo_, hi_ = 0, m-1; best_ = None
    for _ in range(kq):
        mid = (lo_+hi_+1)//2; n_ = mid+1; e = n_-okc[:n_].sum()
        b = beta.ppf(1-d, e+1, n_-e) if e<n_ else 1.0
        if b < rstar: best_ = (conf_cal[o][mid], n_/m, b); lo_ = mid
        else: hi_ = mid-1
        if lo_>=hi_: break
    return best_
rows = []
for n in PC:
    cc = PC[n][B_].max(1); okc = (PC[n][B_].argmax(1)==yc[B_]); ct = PT[n].max(1); okt = PT[n].argmax(1)==yte
    for rstar in [0.02,0.05,0.10]:
        r_ = sgr(cc,okc,rstar)
        if r_ is None: rows.append(dict(model=n,risiko_maks=rstar,dijawab_uji=0.0,galat_uji_dijawab=np.nan,batas_atas_kalibrasi=np.nan)); continue
        thr,covc,b = r_; ans = ct>=thr
        rows.append(dict(model=n,risiko_maks=rstar,dijawab_uji=ans.mean(),galat_uji_dijawab=1-okt[ans].mean() if ans.any() else np.nan,batas_atas_kalibrasi=b))
C3 = pd.DataFrame(rows); C3.to_csv("results/QS_abstensi_terjamin.csv",index=False); print(C3.round(3).to_string(index=False))
np.savez_compressed(".cache/qs/fusion.npz", inA=inA, a=a_, T=T_)

# %% [python] Noise robustness, Hua & Shen fitting benchmark, and behaviour on the unlabeled set that contains measured spectra
import qsbench; importlib.reload(qsbench)
T0 = time.time(); stamp = lambda s: print(f"[{(time.time()-T0)/60:5.1f} min] {s}", flush=True)
nets = []
for s in (1,2):
    n_ = ResNet1D(); n_.load_state_dict(torch.load(f".cache/qs/net_aug_{s}.pt")); n_.eval(); nets.append(n_)
def ens(Zg):
    X = feat(Zg); o = [predict(n_,X) for n_ in nets]; return (o[0][0]+o[1][0])/2, (o[0][1]+o[1][1])/2
# ---- A) fitting benchmark in the style of Hua & Shen (circuit given, MAPE < 1 %) ----
jobs = []
for c in ["L-R-RCPE-RCPE","RC-RC-RCPE-RCPE"]:
    k = CL.index(c); idx = np.where(yte==k)[0][:60]
    for i in idx: r = te2.iloc[i]; jobs.append((c, r.freq, r.Z, E["rt"][i,k], LO[k], HI[k], int(i)))
with Pool(2) as pool: BB = pool.map(qsbench.bench, jobs, chunksize=4)
pickle.dump(BB, open(".cache/qs/bench_hs.pkl","wb")); stamp("fitting benchmark done")
rows = []
for c in ["L-R-RCPE-RCPE","RC-RC-RCPE-RCPE","keduanya"]:
    sel = [b for b,j in zip(BB,jobs) if c=="keduanya" or j[0]==c]
    for m in sel[0]:
        mp = np.array([b[m][0] for b in sel]); rows.append(dict(rangkaian=c,metode=m,n=len(sel),sukses_MAPE_1pct=(mp<0.01).mean(),sukses_MAPE_0_1pct=(mp<0.001).mean(),
                                                              median_MAPE=np.median(mp),detik_per_spektrum=np.mean([b[m][1] for b in sel])))
H = pd.DataFrame(rows); H.to_csv("results/QS_fitting_gaya_HuaShen.csv",index=False); print(H.round(4).to_string(index=False))
# ---- B) noisy copies of calibration and test spectra (0.2-1 % complex noise) ----
rngn = np.random.default_rng(11)
def noisy(df):
    out = []
    for r in df.itertuples():
        s = rngn.uniform(2e-3,1e-2); out.append(r.Z*(1+s*(rngn.standard_normal(len(r.Z))+1j*rngn.standard_normal(len(r.Z)))))
    return out
Zc_n = noisy(cal_df); Zt_n = noisy(te2)
pcn, rcn = ens(np.array([to_grid(r.freq,z) for r,z in zip(cal_df.itertuples(),Zc_n)]))
ptn, rtn = ens(np.array([to_grid(r.freq,z) for r,z in zip(te2.itertuples(),Zt_n)]))
with Pool(2) as pool:
    FCn = pool.map(qsfit.all_job, [(r.freq,z,rcn[n],LO,HI) for n,(r,z) in enumerate(zip(cal_df.itertuples(),Zc_n))], chunksize=10)
    FTn = pool.map(qsfit.all_job, [(r.freq,z,rtn[n],LO,HI) for n,(r,z) in enumerate(zip(te2.itertuples(),Zt_n))], chunksize=10)
pickle.dump(dict(FCn=FCn,FTn=FTn,pcn=pcn,ptn=ptn), open(".cache/qs/cnls_noisy.pkl","wb")); stamp("noisy fits done")
# ---- C) unlabeled set (about 20 % measured): 1500 random spectra covering 10 Hz - 100 kHz on the stored axis ----
un = pd.read_csv(D+"unlabeled_data.csv", index_col=0); un["freq"] = un.freq.apply(r2a); un["Z"] = un.Z.apply(c2a)
okU = un.apply(lambda r: np.isfinite(r.Z).all() and (r.Z.real>0).all() and r.freq.min()<=10 and r.freq.max()>=1e5 and len(r.freq)>=15, axis=1).values
print("unlabeled spectra", len(un), "usable", okU.sum())
uidx = np.random.default_rng(4).choice(np.where(okU)[0], 1500, replace=False); us = un.iloc[uidx]
pu, ru = ens(np.array([to_grid(r.freq,r.Z) for r in us.itertuples()]))
with Pool(2) as pool: FU = pool.map(qsfit.all_job, [(r.freq,r.Z,ru[n],LO,HI) for n,r in enumerate(us.itertuples())], chunksize=10)
pickle.dump(dict(FU=FU,pu=pu,uidx=uidx), open(".cache/qs/cnls_unlabeled.pkl","wb")); stamp("unlabeled fits done")

# %% [python] Score the noisy test set and describe behaviour on the unlabeled spectra
BCn = np.array([f[0] for f in FCn]); BTn = np.array([f[0] for f in FTn])
best = None
for a in [0,0.25,0.5,1,2]:
    for T in [1,3,10,30,100,300,1000,3000]:
        q = fuse(pcn[inA],BCn[inA],a,T); ll = -np.mean(np.log(q[np.arange(inA.sum()),yc[inA]]+1e-12))
        if best is None or ll<best[0]: best = (ll,a,T)
an,Tn = best[1],best[2]; print("noisy: fusion a=%s T=%s"%(an,Tn))
PCn = {"ResNet (latih+augmentasi)":pcn,"CNLS + BIC":fuse(pcn,BCn,0,Tn),"Fusi ResNet + CNLS/BIC":fuse(pcn,BCn,an,Tn)}
PTn = {"ResNet (latih+augmentasi)":ptn,"CNLS + BIC":fuse(ptn,BTn,0,Tn),"Fusi ResNet + CNLS/BIC":fuse(ptn,BTn,an,Tn)}
rows = []
for n in PTn:
    pred = PTn[n].argmax(1); d = dict(model=n,akurasi=(pred==yte).mean(),F1_tertimbang=f1_score(yte,pred,average="weighted"))
    sB = 1-PCn[n][B_][np.arange(B_.sum()),yc[B_]]; m = len(sB)
    for alpha in [0.10]:
        qh = np.quantile(sB, min(1,np.ceil((m+1)*(1-alpha))/m), method="higher"); S = (1-PTn[n])<=qh
        d.update(cakupan_conformal_90=S[np.arange(len(yte)),yte].mean(), ukuran_himpunan=S.sum(1).mean())
    cc = PCn[n][B_].max(1); okc = PCn[n][B_].argmax(1)==yc[B_]; ct = PTn[n].max(1); okt = pred==yte
    for rstar in [0.05,0.10]:
        r_ = sgr(cc,okc,rstar)
        if r_ is None: d[f"dijawab_r{int(rstar*100)}"] = 0.0; d[f"galat_r{int(rstar*100)}"] = np.nan
        else: ans = ct>=r_[0]; d[f"dijawab_r{int(rstar*100)}"] = ans.mean(); d[f"galat_r{int(rstar*100)}"] = 1-okt[ans].mean() if ans.any() else np.nan
    rows.append(d)
C4 = pd.DataFrame(rows); C4.to_csv("results/QS_uji_noise.csv",index=False); print(C4.round(3).to_string(index=False))
# unlabeled set: which spectra are synthetic (fit to rounding level) vs not exactly reproducible by any of the 9 circuits (likely measured)
BU = np.array([f[0] for f in FU]); MU = np.array([f[2] for f in FU]); bestM = MU.min(1)
print("best-circuit MAPE quantiles on unlabeled:", np.quantile(bestM,[0.1,0.5,0.7,0.8,0.9,0.95]).round(6))
meas = bestM > 1e-3
PU = fuse(pu,BU,an,Tn); cu = PU.max(1)
thr5 = sgr(PCn["Fusi ResNet + CNLS/BIC"][B_].max(1), PCn["Fusi ResNet + CNLS/BIC"][B_].argmax(1)==yc[B_], 0.05)
thr10 = sgr(PCn["Fusi ResNet + CNLS/BIC"][B_].max(1), PCn["Fusi ResNet + CNLS/BIC"][B_].argmax(1)==yc[B_], 0.10)
rows = []
for lab,m_ in [("cocok persis dengan salah satu rangkaian (MAPE <= 0,1 %, kemungkinan sintetis)",~meas),("tidak cocok persis (MAPE > 0,1 %, kemungkinan terukur)",meas)]:
    d = dict(kelompok=lab,n=int(m_.sum()),median_MAPE_terbaik=float(np.median(bestM[m_])))
    for nm,t_ in [("r5",thr5),("r10",thr10)]: d[f"dijawab_{nm}"] = float((cu[m_]>=t_[0]).mean()) if t_ else 0.0
    sel = PU[m_].argmax(1); d["kelas_terbanyak"] = CL[np.bincount(sel,minlength=K).argmax()]
    rows.append(d)
C5 = pd.DataFrame(rows); C5.to_csv("results/QS_tak_berlabel.csv",index=False); print(C5.to_string(index=False))
print("likely measured: MAPE of chosen circuit among answered (r10) vs abstained:",
      np.median(MU[meas][np.arange(meas.sum()),PU[meas].argmax(1)][cu[meas]>=thr10[0]]) if thr10 else None,
      np.median(MU[meas][np.arange(meas.sum()),PU[meas].argmax(1)][cu[meas]<thr10[0]]) if thr10 else None)

# %% [python] Generate noisy training augmentation, noisy calibration/test copies and a large synthetic calibration set
import os, sys, time, pickle, importlib, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
os.chdir(os.environ["CS_WORKDIR"]); sys.path.insert(0, os.getcwd())
import qs, qsml, qsfit; importlib.reload(qsml); from qsml import *
d = np.load(".cache/qs/data.npz"); ytr, yte, is_cal, T_tr, T_te, pm, ps = [d[k] for k in ["ytr","yte","is_cal","T_tr","T_te","pm","ps"]]
tr2 = pd.read_pickle(".cache/qs/tr2.pkl"); te2 = pd.read_pickle(".cache/qs/te2.pkl")
fit_i = np.where(~is_cal)[0]; cal_i = np.where(is_cal)[0]
rng = np.random.default_rng(2027)
LOt = np.zeros((K,MAXP)); HIt = np.ones((K,MAXP))
for k in range(K):
    t = T_tr[fit_i][ytr[fit_i]==k][:,:NP[k]]; LOt[k,:NP[k]] = t.min(0); HIt[k,:NP[k]] = t.max(0)
# 1) noisy augmentation on the network grid: 6000 per class
Za, ya, Ta = [], [], []
for k in range(K):
    base = T_tr[fit_i][ytr[fit_i]==k]; v = sample_params(k, base, LOt[k,:NP[k]], HIt[k,:NP[k]], 6000, rng)
    Z = corrupt(zfrom(k, v, G), G, rng); good = np.isfinite(Z).all(1)
    Za.append(Z[good]); ya.append(np.full(good.sum(), k)); T = np.zeros((good.sum(),MAXP)); T[:,:NP[k]] = v[good]; Ta.append(T)
Za, ya, Ta = np.concatenate(Za), np.concatenate(ya), np.concatenate(Ta)
# 2) two corrupted copies of each real training-split spectrum (on their own frequency axis)
Zr, yr, Tr = [], [], []
for rep in range(2):
    for i in fit_i:
        r = tr2.iloc[i]; Zr.append(to_grid(r.freq, corrupt(r.Z, r.freq, rng)[0])); yr.append(ytr[i]); Tr.append(T_tr[i])
Zr, yr, Tr = np.array(Zr), np.array(yr), np.array(Tr)
# 3) noisy calibration and test copies (fixed seed), kept on their own axes for fitting
rn = np.random.default_rng(77)
Zc_raw = [corrupt(tr2.iloc[i].Z, tr2.iloc[i].freq, rn)[0] for i in cal_i]
Zt_raw = [corrupt(r.Z, r.freq, rn)[0] for r in te2.itertuples()]
# 4) synthetic calibration: 3000 spectra (balanced), parameters from the training split, frequency axes borrowed from training-split spectra
rs = np.random.default_rng(99); S_f, S_Z, S_y, S_T = [], [], [], []
for k in range(K):
    base = T_tr[fit_i][ytr[fit_i]==k]; v = sample_params(k, base, LOt[k,:NP[k]], HIt[k,:NP[k]], 334, rs)
    for j in range(len(v)):
        f = tr2.iloc[rs.choice(fit_i)].freq; z = corrupt(zfrom(k, v[j:j+1], f), f, rs)[0]
        if np.isfinite(z).all(): S_f.append(f); S_Z.append(z); S_y.append(k); T = np.zeros(MAXP); T[:NP[k]] = v[j]; S_T.append(T)
S_y = np.array(S_y); S_T = np.array(S_T)
pickle.dump(dict(Za=Za,ya=ya,Ta=Ta,Zr=Zr,yr=yr,Tr=Tr,Zc_raw=Zc_raw,Zt_raw=Zt_raw,S_f=S_f,S_Z=S_Z,S_y=S_y,S_T=S_T,LOt=LOt,HIt=HIt), open(".cache/qs/noisy_data.pkl","wb"))
print("augmented", len(ya), "real noisy copies", len(yr), "noisy cal", len(Zc_raw), "noisy test", len(Zt_raw), "synthetic cal", len(S_y), np.bincount(S_y))

# %% [python] Tune ResNet on noisy data, then train 5 seeds of the best setting and 5 seeds without augmentation
import torch, json; torch.set_num_threads(2)
ND = pickle.load(open(".cache/qs/noisy_data.pkl","rb")); globals().update(ND)
inA = np.load(".cache/qs/fusion.npz")["inA"]; yc = ytr[cal_i]
Xc = feat(np.array([to_grid(tr2.iloc[i].freq, z) for i,z in zip(cal_i, Zc_raw)]))
Xt = feat(np.array([to_grid(r.freq, z) for r,z in zip(te2.itertuples(), Zt_raw)]))
Xt_clean = feat(np.array([to_grid(r.freq, r.Z) for r in te2.itertuples()]))
Xs = feat(np.array([to_grid(f, z) for f,z in zip(S_f, S_Z)]))
Xall = np.concatenate([feat(Za), feat(Zr)]); yall = np.concatenate([ya, yr]); Tall = np.concatenate([Ta, Tr])
os.makedirs(".cache/qs/noisy", exist_ok=True); T0 = time.time(); stamp = lambda s: print(f"[{(time.time()-T0)/60:5.1f} min] {s}", flush=True)
# small tuning on a 30 000 subset, 8 epochs, chosen on noisy calibration half A (network accuracy)
sub = np.random.default_rng(5).choice(len(yall), 30000, replace=False); res = []
for cfg in [dict(w=48,lr=3e-3,drop=0.0),dict(w=64,lr=3e-3,drop=0.1),dict(w=32,lr=3e-3,drop=0.0),dict(w=48,lr=1e-3,drop=0.1)]:
    net = train(Xall[sub],yall[sub],Tall[sub],pm,ps,0,epochs=8,**cfg); p,_ = predict(net,Xc[inA],pm,ps)
    res.append((float((p.argmax(1)==yc[inA]).mean()),cfg)); stamp(f"tuning {cfg}: cal-A accuracy {res[-1][0]:.3f}")
best = max(res,key=lambda r:r[0])[1]; json.dump(dict(best=best,all=[[a,c] for a,c in res]),open(".cache/qs/noisy/tuning.json","w")); stamp(f"best {best}")
for name,X,y,T,ep in [("aug",Xall,yall,Tall,12),("raw",feat(Zr),yr,Tr,30)]:
    for s in range(1,6):
        f = f".cache/qs/noisy/pred_{name}_{s}.npz"
        if os.path.exists(f): continue
        t = time.time(); net = train(X,y,T,pm,ps,s,epochs=ep,**best); tf = time.time()-t
        out = {}
        for k,XX in [("c",Xc),("t",Xt),("tc",Xt_clean),("s",Xs)]: out["p"+k],out["r"+k] = predict(net,XX,pm,ps)
        np.savez_compressed(f,tfit=tf,**out); torch.save(net.state_dict(),f.replace("pred_","net_").replace(".npz",".pt"))
        stamp(f"{name} seed {s}: noisy test acc {100*(out['pt'].argmax(1)==yte).mean():.1f}, clean test acc {100*(out['ptc'].argmax(1)==yte).mean():.1f} (fit {tf:.0f} s)")
print("done")

# %% [python] Fit the unlabeled spectra (loose filter) with the noise-trained networks
D = ".cache/autoecm/AutoECM/data/"
r2a = lambda s: np.array([float(c.strip("[]")) for c in s.split(", ")]); c2a = lambda s: np.array([complex(c.strip("[]").replace(" ","")) for c in s.split(", ")])
un = pd.read_csv(D+"unlabeled_data.csv", index_col=0); un["freq"] = un.freq.apply(r2a); un["Z"] = un.Z.apply(c2a)
loose = un.apply(lambda r: np.isfinite(r.Z).all() and len(r.freq)>=15 and (np.abs(r.Z)>0).all(), axis=1).values
strict = un.apply(lambda r: np.isfinite(r.Z).all() and (r.Z.real>0).all() and r.freq.min()<=10 and r.freq.max()>=1e5 and len(r.freq)>=15, axis=1).values
print("unlabeled", len(un), "loose", loose.sum(), "strict", strict.sum(), "loose-only", (loose&~strict).sum(), flush=True)
ru = np.random.default_rng(12)
uidx = np.r_[ru.choice(np.where(loose & ~strict)[0], 1000, replace=False), ru.choice(np.where(strict)[0], 500, replace=False)]
us = un.iloc[uidx]
best_cfg = json.load(open(".cache/qs/noisy/tuning.json"))["best"]; nets = []
for s in range(1,6):
    n_ = ResNet1D(w=best_cfg["w"], drop=best_cfg["drop"]); n_.load_state_dict(torch.load(f".cache/qs/noisy/net_aug_{s}.pt")); n_.eval(); nets.append(n_)
Xu = feat(np.array([to_grid(r.freq, r.Z) for r in us.itertuples()]))
o = [predict(n_, Xu, pm, ps) for n_ in nets]; pu = np.mean([a[0] for a in o],0); rgu = np.mean([a[1] for a in o],0)
with Pool(2) as pool: FU = pool.map(qsfit.all_job, [(r.freq, r.Z, rgu[n], LO, HI) for n,r in enumerate(us.itertuples())], chunksize=10)
pickle.dump(dict(FU=FU, pu=pu, uidx=uidx, strict=strict[uidx], fmin=us.freq.apply(min).values, fmax=us.freq.apply(max).values,
                 negreal=us.Z.apply(lambda z:(z.real<=0).any()).values, npts=us.freq.apply(len).values), open(".cache/qs/noisy/unlabeled.pkl","wb"))
stamp("unlabeled fitted")

# %% [python] Evaluate noisy QuantumScape test: ablation, guaranteed-risk abstention with small vs large calibration, Mondrian conformal, CIs over spectra and seeds
from sklearn.metrics import f1_score, confusion_matrix
from scipy.stats import beta
from scipy.special import logsumexp
FITS = pickle.load(open(".cache/qs/noisy/fits.pkl","rb"))
B = {k: np.array([f[0] for f in v]) for k,v in FITS.items()}
yc = ytr[cal_i]; B_ = ~inA; ys = S_y
P5 = [dict(np.load(f".cache/qs/noisy/pred_aug_{s}.npz")) for s in range(1,6)]; R5 = [dict(np.load(f".cache/qs/noisy/pred_raw_{s}.npz")) for s in range(1,6)]
ens = lambda L,k: np.mean([p[k] for p in L],0)
def fuse(p,Bm,a,T):
    l = a*np.log(np.clip(p,1e-12,1)) - (Bm-Bm.min(1,keepdims=True))/(2*T); return np.exp(l-logsumexp(l,1,keepdims=True))
best = None
for a in [0,0.25,0.5,1,2]:
    for T in [1,3,10,30,100,300,1000,3000]:
        q = fuse(ens(P5,"pc")[inA],B["cal"][inA],a,T); ll = -np.mean(np.log(q[np.arange(inA.sum()),yc[inA]]+1e-12))
        if best is None or ll<best[0]: best = (ll,a,T)
a_,T_ = best[1],best[2]; print("fusion weights chosen on calibration half A: a=%s T=%s"%(a_,T_))
rng = np.random.default_rng(0); BOOT = rng.integers(0,len(yte),(2000,len(yte)))
def ci(v): s = v[BOOT].mean(1); return np.percentile(s,[2.5,97.5])
# ---- 1) ablation at full coverage (noisy test) ----
systems = {"ResNet tanpa augmentasi": [r["pt"] for r in R5], "ResNet + augmentasi (tanpa CNLS)": [p["pt"] for p in P5],
           "CNLS + BIC, awal acak (tanpa jaringan)": [fuse(np.ones_like(P5[0]["pt"])/K, B["test_acak"],0,T_)],
           "CNLS + BIC, awal dari ResNet (tanpa fusi)": [fuse(np.ones_like(P5[0]["pt"])/K, B["test"],0,T_)],
           "Fusi ResNet + CNLS/BIC (sistem penuh)": [fuse(p["pt"],B["test"],a_,T_) for p in P5]}
rows = []; PRED = {}
for n,L in systems.items():
    pe = np.mean(L,0); pred = pe.argmax(1); ok = (pred==yte).astype(float); PRED[n] = pe
    seeds = [100*(q.argmax(1)==yte).mean() for q in L]
    rows.append(dict(sistem=n, akurasi=100*ok.mean(), CI95_bawah=100*ci(ok)[0], CI95_atas=100*ci(ok)[1], F1_tertimbang=100*f1_score(yte,pred,average="weighted"),
                     akurasi_per_seed_min=min(seeds), akurasi_per_seed_max=max(seeds), n_seed=len(L)))
T1 = pd.DataFrame(rows); T1.to_csv("results/QS_noise_ablasi.csv",index=False); pd.set_option("display.width",250); print(T1.round(2).to_string(index=False))
# paired difference full system vs each ablation
full_ok = (PRED["Fusi ResNet + CNLS/BIC (sistem penuh)"].argmax(1)==yte).astype(float)
for n in systems:
    if n.startswith("Fusi"): continue
    d = full_ok - (PRED[n].argmax(1)==yte); print(f"  full minus {n}: {100*d.mean():.1f} points (95% CI {100*ci(d)[0]:.1f} to {100*ci(d)[1]:.1f})")
# ---- 2) guaranteed-risk abstention (Geifman & El-Yaniv), small vs large calibration ----
def sgr(conf, ok, rstar, delta=0.05):
    o = np.argsort(-conf); okc = ok[o]; m = len(o); kq = int(np.ceil(np.log2(m))); d = delta/kq; lo_, hi_ = 0, m-1; out = None
    for _ in range(kq):
        mid = (lo_+hi_+1)//2; n_ = mid+1; e = n_-okc[:n_].sum(); b = beta.ppf(1-d, e+1, n_-e) if e<n_ else 1.0
        if b < rstar: out = (conf[o][mid], n_/m, b); lo_ = mid
        else: hi_ = mid-1
        if lo_>=hi_: break
    return out
CALS = {"nyata (745)": ("real",), "nyata + sintetis (3751)": ("real","syn"), "sintetis saja (3006)": ("syn",)}
def cal_probs(model, which):
    P, Y = [], []
    if "real" in which:
        p = ens(P5,"pc")[B_] if model=="ResNet" else fuse(ens(P5,"pc"),B["cal"],a_,T_)[B_]; P.append(p); Y.append(yc[B_])
    if "syn" in which:
        p = ens(P5,"ps") if model=="ResNet" else fuse(ens(P5,"ps"),B["syn"],a_,T_); P.append(p); Y.append(ys)
    return np.concatenate(P), np.concatenate(Y)
TEST = {"ResNet": ens(P5,"pt"), "Fusi": fuse(ens(P5,"pt"),B["test"],a_,T_)}
rows = []
for model in TEST:
    pt = TEST[model]; okt = (pt.argmax(1)==yte).astype(float); ct = pt.max(1)
    for cname, which in CALS.items():
        pc_, yc_ = cal_probs(model, which)
        for rstar in [0.02,0.05,0.10,0.20]:
            r_ = sgr(pc_.max(1), pc_.argmax(1)==yc_, rstar)
            if r_ is None: rows.append(dict(model=model,kalibrasi=cname,risiko_maks=rstar,dijawab_uji=0.0)); continue
            ans = ct>=r_[0]; err = 1-okt[ans].mean() if ans.any() else np.nan
            e_b = (1-okt)*ans; a_b = ans.astype(float); s = (e_b[BOOT].sum(1)/np.maximum(a_b[BOOT].sum(1),1))
            rows.append(dict(model=model,kalibrasi=cname,risiko_maks=rstar,dijawab_uji=ans.mean(),galat_uji_dijawab=err,
                             galat_CI95_atas=np.percentile(s,97.5),batas_atas_kalibrasi=r_[2],jaminan_terpenuhi_di_uji=bool(err<=rstar)))
T2 = pd.DataFrame(rows); T2.to_csv("results/QS_noise_abstensi_terjamin.csv",index=False); print(T2.round(3).to_string(index=False))
# ---- 3) conformal: standard vs class-conditional (Mondrian), alpha = 0.10 ----
rows = []; PERCLS = []
for model in TEST:
    pt = TEST[model]
    for cname, which in [("nyata (745)",("real",)),("nyata + sintetis (3751)",("real","syn"))]:
        pc_, yc_ = cal_probs(model, which); sc = 1-pc_[np.arange(len(yc_)),yc_]
        for kind in ["biasa","Mondrian (per kelas)"]:
            if kind=="biasa":
                m = len(sc); q = np.quantile(sc, min(1,np.ceil((m+1)*0.9)/m), method="higher"); S = (1-pt) <= q
            else:
                qk = np.array([np.quantile(sc[yc_==k], min(1,np.ceil((np.sum(yc_==k)+1)*0.9)/np.sum(yc_==k)), method="higher") for k in range(K)])
                S = (1-pt) <= qk[None,:]
            cov = S[np.arange(len(yte)),yte]; pk = [cov[yte==k].mean() for k in range(K)]
            rows.append(dict(model=model,kalibrasi=cname,conformal=kind,cakupan_uji=cov.mean(),cakupan_kelas_terendah=min(pk),cakupan_kelas_tertinggi=max(pk),
                             rata_ukuran_himpunan=S.sum(1).mean(),porsi_tunggal=(S.sum(1)==1).mean()))
            for k in range(K): PERCLS.append(dict(model=model,kalibrasi=cname,conformal=kind,kelas=CL[k],cakupan=pk[k],ukuran_himpunan=S[yte==k].sum(1).mean()))
T3 = pd.DataFrame(rows); T3.to_csv("results/QS_noise_conformal.csv",index=False); print(T3.round(3).to_string(index=False))
pd.DataFrame(PERCLS).to_csv("results/QS_noise_conformal_per_kelas.csv",index=False)
np.savez_compressed(".cache/qs/noisy/eval.npz", a=a_, T=T_, pfull=PRED["Fusi ResNet + CNLS/BIC (sistem penuh)"], pres=ens(P5,"pt"))

# %% [python] Unlabeled-set behaviour and failure analysis numbers (confusion matrices, examples)
UL = pickle.load(open(".cache/qs/noisy/unlabeled.pkl","rb"))
BU = np.array([f[0] for f in UL["FU"]]); MU = np.array([f[2] for f in UL["FU"]]); bestM = MU.min(1)
PU = fuse(UL["pu"], BU, a_, T_); cu = PU.max(1)
pc_r, yc_r = cal_probs("Fusi", ("real",)); thr20 = sgr(pc_r.max(1), pc_r.argmax(1)==yc_r, 0.20)
sc = 1-pc_r[np.arange(len(yc_r)),yc_r]; qk = np.array([np.quantile(sc[yc_r==k], min(1,np.ceil((np.sum(yc_r==k)+1)*0.9)/np.sum(yc_r==k)), method="higher") for k in range(K)])
SU = (1-PU) <= qk[None,:]
exact = bestM <= 1e-3
rows = []
for lab, m in [("cocok persis (MAPE terbaik <= 0,1 %; sintetis)", exact), ("tidak cocok persis (MAPE terbaik > 0,1 %; kemungkinan terukur)", ~exact)]:
    for flt, f2 in [("lolos saringan ketat", UL["strict"]), ("hanya lolos saringan longgar", ~UL["strict"])]:
        mm = m & f2
        if mm.sum()==0: continue
        rows.append(dict(kelompok=lab, saringan=flt, n=int(mm.sum()), median_MAPE_terbaik=float(np.median(bestM[mm])),
                         dijawab_risiko20=float((cu[mm]>=thr20[0]).mean()), rata_ukuran_himpunan_conformal=float(SU[mm].sum(1).mean()),
                         himpunan_kosong=float((SU[mm].sum(1)==0).mean()), punya_Re_negatif=float(UL["negreal"][mm].mean()),
                         f_min_median=float(np.median(UL["fmin"][mm])), f_max_median=float(np.median(UL["fmax"][mm]))))
C9 = pd.DataFrame(rows); C9.to_csv("results/QS_noise_tak_berlabel.csv", index=False); print(C9.round(4).to_string(index=False))
print("likely measured, predicted classes:", dict(zip(*np.unique(np.array(CL)[PU[~exact].argmax(1)], return_counts=True))))
# confusion matrices: earlier noise-free system and the new noise-trained system on the noisy test
old = pickle.load(open(".cache/qs/cnls_fits.pkl","rb")); BTo = np.array([f[0] for f in old["FT"]])
pto = (np.load(".cache/qs/pred_aug_1.npz")["pt"]+np.load(".cache/qs/pred_aug_2.npz")["pt"])/2
pred_clean = fuse(pto, BTo, 0.25, 300).argmax(1); pred_noisy = PRED["Fusi ResNet + CNLS/BIC (sistem penuh)"].argmax(1)
CMc = confusion_matrix(yte, pred_clean, labels=range(K), normalize="true"); CMn = confusion_matrix(yte, pred_noisy, labels=range(K), normalize="true")
pd.DataFrame(CMc, index=CL, columns=CL).to_csv("results/QS_matriks_kebingungan_tanpa_noise.csv"); pd.DataFrame(CMn, index=CL, columns=CL).to_csv("results/QS_matriks_kebingungan_noise.csv")
print("noise-free accuracy %.3f, noisy accuracy %.3f"%((pred_clean==yte).mean(), (pred_noisy==yte).mean()))
print("diagonal noise-free:", dict(zip(CL, np.round(np.diag(CMc),2)))); print("diagonal noisy:", dict(zip(CL, np.round(np.diag(CMn),2))))
# where do the errors go: share of noisy-test errors that stay inside the same family
fam = lambda k: "L-R-nRCPE" if CL[k].startswith("L-R") else ("nRCPE" if CL[k].startswith("RCPE") else CL[k])
err = pred_noisy!=yte; same = np.array([fam(a)==fam(b) for a,b in zip(yte[err], pred_noisy[err])])
print("noisy-test errors: %d; inside the same family (different number of arcs): %.3f"%(err.sum(), same.mean()))
# example spectra: one abstained (lowest confidence among true RCPE-RCPE-RCPE) and one confident error
pf = PRED["Fusi ResNet + CNLS/BIC (sistem penuh)"]; conf = pf.max(1)
k3 = CL.index("RCPE-RCPE-RCPE"); i_abs = np.where((yte==k3)&(conf<thr20[0]))[0]; i_abs = i_abs[np.argmin(conf[i_abs])]
i_wrong = np.where((pred_noisy!=yte)&(conf>=thr20[0]))[0]; i_wrong = i_wrong[np.argmax(conf[i_wrong])]
for nm,i in [("abstain",i_abs),("confident error",i_wrong)]:
    top2 = np.argsort(-pf[i])[:2]
    print(nm, "index", i, "true", CL[yte[i]], "| top-2", [(CL[t], round(float(pf[i,t]),3)) for t in top2], "| conformal set size", int(((1-pf[i])<=qk).sum()))
EX = dict(i_abs=int(i_abs), i_wrong=int(i_wrong), thr20=float(thr20[0]))

# %% [python] Draw confusion matrices and example spectra for the failure analysis
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
exec(open(os.environ["CS_PLUGINS"] + "/claude-science/skills/sci-core-figure-style/kernel.py", "rb").read())
apply_figure_style(sizes=(9, 8, 7))
short = ["L-R-RCPE","L-R-2RCPE","L-R-3RCPE","RC-G-G","RC-RC-2RCPE","2RCPE","3RCPE","4RCPE","R-Ws"]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.9), layout="constrained")
for ax, CM, ttl, let in [(axs[0], CMc, "Tanpa noise (sistem awal)", "a"), (axs[1], CMn, "Noise 0,2–2 % + kabel (sistem dilatih noise)", "b")]:
    im = ax.imshow(100*CM, cmap="viridis", vmin=0, vmax=100)
    for i in range(K):
        for j in range(K):
            v = 100*CM[i, j]; ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6, color="white" if v < 55 else "black")
    ax.set_xticks(range(K)); ax.set_xticklabels(short, rotation=60, ha="right"); ax.set_yticks(range(K)); ax.set_yticklabels(short)
    ax.set_xlabel("rangkaian yang dipilih"); ax.set_ylabel("rangkaian sebenarnya"); ax.set_title(ttl, loc="left"); panel_letter(ax, let, dx=-0.32, dy=1.04)
cb = fig.colorbar(im, ax=axs, shrink=0.8); cb.set_label("persentase baris (%)")
# Shows: Confusion matrices, QuantumScape test (n=1864), true circuit down, chosen circuit across; noise-free (accuracy 72.5 %) and noisy (50.9 %); errors concentrate among nested RCPE and L-R-RCPE classes.
# Methods:
# 1. Official QuantumScape/AutoECM test split, 1864 labelled synthetic spectra (one dropped for a negative real part).
# 2. Panel a: earlier system (ResNet trained without noise, 2 seeds) fused with CNLS/BIC of all 9 circuits, on the original noise-free spectra.
# 3. Panel b: ResNet trained with 0.2–2 % noise and cable artefacts (5 seeds) fused with CNLS/BIC, on test copies with the same kind of noise.
# 4. Fusion weights chosen on half of a held-out calibration split; each row is normalised to 100 % of that true class.
fig.savefig("QS_matriks_kebingungan.png"); check_figure(fig, "QS_matriks_kebingungan.png", final_width_in=7.2, min_pt=6); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2), layout="constrained")
for ax, i, ttl, let in [(axs[0], EX["i_abs"], "Ditolak (abstain)", "a"), (axs[1], EX["i_wrong"], "Salah, tetapi yakin", "b")]:
    r = te2.iloc[i]; z = Zt_raw[i]; top2 = np.argsort(-pf[i])[:2]
    ax.plot(z.real, -z.imag, "o", ms=2.5, color="0.35", label=f"data (benar: {short[yte[i]]})")
    for t, ls, col in zip(top2, ["-", "--"], ["#1b6ca8", "#d1495b"]):
        v = FITS["test"][i][1][t]; zm = qs.zq(CL[t], qsfit.tod(CL[t], v), r.freq)
        ax.plot(zm.real, -zm.imag, ls, lw=1.2, color=col, label=f"fit {short[t]} (p = {pf[i,t]:.2f})")
    ax.set_xlabel("Z' (Ω)"); ax.set_ylabel("−Z'' (Ω)"); ax.set_title(ttl, loc="left"); ax.legend(frameon=False, fontsize=7, loc="upper left"); ax.margins(0.04)
    panel_letter(ax, let)
# Shows: Two noisy test spectra, Nyquist plot, Z' across, -Z'' up; data with CNLS fits of the two most probable circuits. a: true 3RCPE, top probabilities 0.18 and 0.17, rejected; b: true L-R-2RCPE, chosen L-R-3RCPE with p = 1.00.
# Methods:
# 1. Noisy copies of QuantumScape test spectra (0.2–2 % noise, cable artefacts with probability 0.5).
# 2. Probabilities from the fused ResNet (5 seeds) and CNLS/BIC posterior; lines are CNLS fits started from the ResNet estimates.
# 3. a: the lowest-confidence true 3RCPE spectrum below the abstention threshold (guaranteed risk 20 %, real calibration); b: the most confident wrong answer above it.
fig.savefig("QS_contoh_gagal.png"); check_figure(fig, "QS_contoh_gagal.png", final_width_in=7.2, min_pt=6); plt.close(fig)

# %% [python] Redraw the two failure-analysis figures with title and legend fixes
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.9), layout="constrained")
for ax, CM, ttl, let in [(axs[0], CMc, "Tanpa noise", "a"), (axs[1], CMn, "Noise 0,2–2 % + kabel", "b")]:
    im = ax.imshow(100*CM, cmap="viridis", vmin=0, vmax=100)
    for i in range(K):
        for j in range(K):
            v = 100*CM[i, j]; ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6, color="white" if v < 55 else "black")
    ax.set_xticks(range(K)); ax.set_xticklabels(short, rotation=60, ha="right"); ax.set_yticks(range(K)); ax.set_yticklabels(short)
    ax.set_xlabel("rangkaian yang dipilih"); ax.set_ylabel("rangkaian sebenarnya"); ax.set_title(ttl, loc="left"); panel_letter(ax, let, dx=-0.32, dy=1.04)
cb = fig.colorbar(im, ax=axs, shrink=0.8); cb.set_label("persentase baris (%)")
# Shows: Confusion matrices, QuantumScape test (n=1864), true circuit down, chosen circuit across; noise-free (accuracy 72.5 %) and noisy (50.9 %); errors concentrate among nested RCPE and L-R-RCPE classes.
# Changed: shorter panel titles so they clear the colour bar.
# Methods:
# 1. Official QuantumScape/AutoECM test split, 1864 labelled synthetic spectra (one dropped for a negative real part).
# 2. Panel a: earlier system (ResNet trained without noise, 2 seeds) fused with CNLS/BIC of all 9 circuits, on the original noise-free spectra.
# 3. Panel b: ResNet trained with 0.2–2 % noise and cable artefacts (5 seeds) fused with CNLS/BIC, on test copies with the same kind of noise.
# 4. Fusion weights chosen on half of a held-out calibration split; each row is normalised to 100 % of that true class.
fig.savefig("QS_matriks_kebingungan.png"); check_figure(fig, "QS_matriks_kebingungan.png", final_width_in=7.2, min_pt=6); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2), layout="constrained")
for ax, i, ttl, let, loc in [(axs[0], EX["i_abs"], "Ditolak (abstain)", "a", "upper left"), (axs[1], EX["i_wrong"], "Salah, tetapi yakin", "b", "lower center")]:
    r = te2.iloc[i]; z = Zt_raw[i]; top2 = np.argsort(-pf[i])[:2]
    ax.plot(z.real, -z.imag, "o", ms=2.5, color="0.35", label=f"data (benar: {short[yte[i]]})")
    for t, ls, col in zip(top2, ["-", "--"], ["#1b6ca8", "#d1495b"]):
        v = FITS["test"][i][1][t]; zm = qs.zq(CL[t], qsfit.tod(CL[t], v), r.freq)
        ax.plot(zm.real, -zm.imag, ls, lw=1.2, color=col, label=f"fit {short[t]} (p = {pf[i,t]:.2f})")
    ax.set_xlabel("Z' (Ω)"); ax.set_ylabel("−Z'' (Ω)"); ax.set_title(ttl, loc="left"); ax.legend(frameon=False, fontsize=7, loc=loc); ax.margins(0.04)
    panel_letter(ax, let)
# Shows: Two noisy test spectra, Nyquist plot, Z' across, -Z'' up; data with CNLS fits of the two most probable circuits. a: true 3RCPE, top probabilities 0.18 and 0.17, rejected; b: true L-R-2RCPE, chosen L-R-3RCPE with p = 1.00.
# Changed: legend of panel b moved below the arc, off the data.
# Methods:
# 1. Noisy copies of QuantumScape test spectra (0.2–2 % noise, cable artefacts with probability 0.5).
# 2. Probabilities from the fused ResNet (5 seeds) and CNLS/BIC posterior; lines are CNLS fits started from the ResNet estimates.
# 3. a: the lowest-confidence true 3RCPE spectrum below the abstention threshold (guaranteed risk 20 %, real calibration); b: the most confident wrong answer above it.
fig.savefig("QS_contoh_gagal.png"); check_figure(fig, "QS_contoh_gagal.png", final_width_in=7.2, min_pt=6); plt.close(fig)

# %% [python] Load saved data for the two manuscript figures and check them
import os, sys, pickle, numpy as np, pandas as pd
os.chdir(os.environ["CS_WORKDIR"]); sys.path.insert(0, os.getcwd())
import qs, qsfit
CL = qs.CLASSES; K = len(CL)
short = ["L-R-RCPE","L-R-2RCPE","L-R-3RCPE","RC-G-G","RC-RC-2RCPE","2RCPE","3RCPE","4RCPE","R-Ws"]
d = np.load(".cache/qs/data.npz"); yte = d["yte"]
te2 = pd.read_pickle(".cache/qs/te2.pkl")
Zt_raw = pickle.load(open(".cache/qs/noisy_data.pkl","rb"))["Zt_raw"]
FITS = pickle.load(open(".cache/qs/noisy/fits.pkl","rb"))
pf = np.load(".cache/qs/noisy/eval.npz")["pfull"]
CMc = pd.read_csv("results/QS_matriks_kebingungan_tanpa_noise.csv", index_col=0).values
CMn = pd.read_csv("results/QS_matriks_kebingungan_noise.csv", index_col=0).values
print("noisy acc from pf:", round((pf.argmax(1)==yte).mean(),3), "diag noisy:", np.round(np.diag(CMn),2))
print("diag clean:", np.round(np.diag(CMc),2))
for i in [850,1863]:
    t2=np.argsort(-pf[i])[:2]; print(i, CL[yte[i]], [(CL[t], round(float(pf[i,t]),3)) for t in t2])

# %% [python] Redraw both manuscript figures with English labels
import os
try:  # load Claude Science's figure helpers
    exec(open(os.environ["CS_PLUGINS"] + "/claude-science/skills/sci-core-figure-style/kernel.py", "rb").read())
except (KeyError, OSError):
    print("figure helpers not loaded")
    apply_figure_style = set_frame = panel_letter = goodness_arrow = check_figure = render_check = panel_crops = lambda *a, **k: {}
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
apply_figure_style(sizes=(9, 8, 7))

fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.9), layout="constrained")
for ax, CM, ttl, let in [(axs[0], CMc, "Noise-free", "a"), (axs[1], CMn, "0.2–2 % noise + cable", "b")]:
    im = ax.imshow(100*CM, cmap="viridis", vmin=0, vmax=100)
    for i in range(K):
        for j in range(K):
            v = 100*CM[i, j]; ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6, color="white" if v < 55 else "black")
    ax.set_xticks(range(K)); ax.set_xticklabels(short, rotation=60, ha="right"); ax.set_yticks(range(K)); ax.set_yticklabels(short)
    ax.set_xlabel("predicted circuit"); ax.set_ylabel("true circuit"); ax.set_title(ttl, loc="left"); panel_letter(ax, let, dx=-0.32, dy=1.04)
cb = fig.colorbar(im, ax=axs, shrink=0.8); cb.set_label("row percentage (%)")
# Shows: Confusion matrices, QuantumScape test (n=1864), true circuit down, predicted circuit across; noise-free (diagonal 50-100 %) and noisy (23-92 %); errors concentrate among nested RCPE and L-R-RCPE classes.
# Changed: English labels for the manuscript (same data as QS_matriks_kebingungan.png).
# Methods:
# 1. Official QuantumScape/AutoECM test split, 1864 labelled synthetic spectra (one dropped for a negative real part).
# 2. Panel a: earlier system (ResNet trained without noise, 2 seeds) fused with CNLS/BIC of all 9 circuits, on the original noise-free spectra.
# 3. Panel b: ResNet trained with 0.2-2 % noise and cable artefacts (5 seeds) fused with CNLS/BIC, on test copies with the same kind of noise.
# 4. Fusion weights chosen on half of a held-out calibration split; each row is normalised to 100 % of that true class.
fig.savefig("fig2_confusion.png"); check_figure(fig, "fig2_confusion.png", final_width_in=7.2, min_pt=6); plt.close(fig)

EX = dict(i_abs=850, i_wrong=1863)
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2), layout="constrained")
for ax, i, ttl, let, loc in [(axs[0], EX["i_abs"], "Rejected (abstained)", "a", "upper left"), (axs[1], EX["i_wrong"], "Wrong but confident", "b", "lower center")]:
    r = te2.iloc[i]; z = Zt_raw[i]; top2 = np.argsort(-pf[i])[:2]
    ax.plot(z.real, -z.imag, "o", ms=2.5, color="0.35", label=f"data (true: {short[yte[i]]})")
    for t, ls, col in zip(top2, ["-", "--"], ["#1b6ca8", "#d1495b"]):
        v = FITS["test"][i][1][t]; zm = qs.zq(CL[t], qsfit.tod(CL[t], v), r.freq)
        ax.plot(zm.real, -zm.imag, ls, lw=1.2, color=col, label=f"fit {short[t]} (p = {pf[i,t]:.2f})")
    ax.set_xlabel("Z' (Ω)"); ax.set_ylabel("−Z'' (Ω)"); ax.set_title(ttl, loc="left"); ax.legend(frameon=False, fontsize=7, loc=loc); ax.margins(0.04)
    panel_letter(ax, let)
# Shows: Two noisy test spectra, Nyquist plot, Z' across, -Z'' up; data with CNLS fits of the two most probable circuits. a: true 3RCPE, top probabilities 0.18 and 0.17, rejected; b: true L-R-2RCPE, chosen L-R-3RCPE with p = 1.00.
# Changed: English labels for the manuscript (same data as QS_contoh_gagal.png).
# Methods:
# 1. Noisy copies of QuantumScape test spectra (0.2-2 % noise, cable artefacts with probability 0.5).
# 2. Probabilities from the fused ResNet (5 seeds) and CNLS/BIC posterior; lines are CNLS fits started from the ResNet estimates.
# 3. a: the lowest-confidence true 3RCPE spectrum below the abstention threshold (guaranteed risk 20 %, real calibration); b: the most confident wrong answer above it.
fig.savefig("fig3_failures.png"); check_figure(fig, "fig3_failures.png", final_width_in=7.2, min_pt=6); plt.close(fig)

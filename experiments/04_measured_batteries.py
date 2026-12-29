# 04_measured_batteries: code as it was run, cell by cell (see README).
# Cells that raised an error are left out. 'NEW KERNEL' marks where variables were reset.


# %% [python] Inspect the LiPo battery dataset structure
import os, glob, collections, pandas as pd, numpy as np
D = os.environ["CS_WORKDIR"] + "/.cache/opendata/"
L = D + "lipo/LiPo Battery LP-503562-IS-3 EIS, Capacity, ECM Data/"
for c in sorted(os.listdir(L)):
    sub = collections.Counter(os.path.relpath(os.path.dirname(f), L+c) for f in glob.glob(L+c+"/**/*", recursive=True) if os.path.isfile(f))
    print(c, dict(sub))
eis = sorted(glob.glob(L+"LiPO_1/**/*", recursive=True))
eis = [f for f in eis if "EIS" in f or "eis" in f.lower()][:3]
print(eis)
fit = L+"LiPO_1_fit/model_fit_cycle_0.csv"; print(open(fit).read()[:1500])
print(open(L+"LiPO_1_fit/model_fit_err_cycle_0.csv").read()[:600])

# %% [python] Look at the EIS file formats of the LiPo and TUM datasets
e1 = sorted(glob.glob(L+"LiPO_1/EIS_Charge_discharge/EIS_0/*"))
print([os.path.basename(f) for f in e1])
print(open(e1[0]).read()[:800])
top = sorted(glob.glob(L+"LiPO_1/EIS_Charge_discharge/*.csv"))[:5]; print([os.path.basename(f) for f in top]); print(open(top[0]).read()[:500])
T = D+"tum/m1838532/Impedance_data/"
for f in ["Impedance_data_with_ECM_A.txt","Impedance_data_with_ECM_B.txt"]:
    with open(T+f) as fh: head=[next(fh) for _ in range(6)]
    print("==",f); print("".join(l[:400] for l in head))

# %% [python] Check which MATLAB format the LiBforSecUse file uses
print(open(D+"LCT_Data.mat","rb").read(116))
try:
    m = scipy.io.loadmat(D+"LCT_Data.mat"); print("scipy keys", {k:type(v).__name__ for k,v in m.items() if not k.startswith("__")})
except Exception as e: print("scipy:", type(e).__name__, str(e)[:160])

# %% [python] Count the LiPo EIS spectra and their fitted-circuit rows
rows=[]
for c in range(1,6):
    for d in glob.glob(L+f"LiPO_{c}/EIS_Charge_*/EIS_*"):
        if not os.path.isdir(d): continue
        cyc=int(d.rsplit("_",1)[1]); fs=glob.glob(d+"/*_EIS.csv")
        fitf=L+f"LiPO_{c}_fit/model_fit_cycle_{cyc}.csv"
        nfit=len(pd.read_csv(fitf)) if os.path.exists(fitf) else 0
        z=np.loadtxt(fs[0]); rows.append(dict(cell=c,cycle=cyc,n_eis=len(fs),n_fit_rows=nfit,npts=len(z),fmin=z[:,0].min(),fmax=z[:,0].max()))
S=pd.DataFrame(rows); print(S.groupby("cell").agg(checkpoints=("cycle","count"),spectra=("n_eis","sum"),fit_rows=("n_fit_rows","sum"),npts=("npts","median"),fmin=("fmin","min"),fmax=("fmax","max")))
print("total spectra", S.n_eis.sum(), "with fit rows", S.n_fit_rows.sum())

# %% [python] Check which impedance formula reproduces the TUM authors' fitted spectra
import os, numpy as np, pandas as pd
D = os.environ["CS_WORKDIR"] + "/.cache/opendata/"; T = D+"tum/m1838532/Impedance_data/"
A = pd.read_csv(T+"Impedance_data_with_ECM_A.txt", sep=r"\s+"); B = pd.read_csv(T+"Impedance_data_with_ECM_B.txt", sep=r"\s+")
K = ["Cell","Temperature","loop","SoC"]
def rq(R,Q,n,w): return R/(1+R*Q*(1j*w)**n)
def wo(R,tau,w): s=np.sqrt(1j*w*tau); return R/(s*np.tanh(s))
def variants(r,w,model):
    arcs = [(r.Rsei,r.CPEsei_0,r.CPEsei_1),(r.Rct,r.CPEdl_0,r.CPEdl_1)] if model==1 else [(r.Rmulti,r.CPEmulti_0,r.CPEmulti_1)]
    base = 1j*w*r.L0 + r.R0 + sum(rq(R,Q,n,w) for R,Q,n in arcs)
    W = wo(r.Wo1,r.Wo2,w); C = 1/(1j*w*r.C2)
    return {"series C + Wo": base+W+C, "C || Wo": base+1/(1/W+1j*w*r.C2), "Wo only": base+W, "C only": base+C}
def check(X, model, n=400, seed=0):
    g = X.groupby(K); keys = list(g.groups); rng=np.random.default_rng(seed)
    errs = {}
    for i in rng.choice(len(keys), min(n,len(keys)), replace=False):
        s = g.get_group(keys[i]); w = 2*np.pi*s.frequency.values; z = s.Re.values+1j*s.Im.values; r = s.iloc[0]
        for k,zm in variants(r,w,model).items():
            for sign,zz in [("Im as given", z), ("Im flipped", z.real-1j*z.imag)]:
                errs.setdefault((k,sign),[]).append(np.median(np.abs(zm-zz)/np.abs(zz)))
    return pd.Series({k:np.median(v) for k,v in errs.items()}).sort_values()
print("model 1 (file A), median over spectra of median |Zfit-Zmeas|/|Zmeas|:\n", check(A,1).round(4).to_string())
print("model 3 (file B):\n", check(B,3).round(4).to_string())

# %% [python] Tabulate the TUM structure labels by cell, temperature and SoC
lab = pd.concat([A.drop_duplicates(K)[K+["model"]], B.drop_duplicates(K)[K+["model"]]], ignore_index=True)
ct = pd.crosstab(lab.Cell, lab.model); ct["share_1arc"] = (ct[3]/(ct[1]+ct[3])).round(3); print(ct.to_string())
print(pd.crosstab(lab.Temperature, lab.model)); print(pd.crosstab(lab.SoC, lab.model).T.to_string())

# %% [python] Build per-spectrum TUM records with labels, check the module's formula, assign the cell split
import sys, importlib; sys.path.insert(0, os.environ["CS_WORKDIR"]); os.chdir(os.environ["CS_WORKDIR"])
import bat; importlib.reload(bat)
fr = A.groupby(K).frequency.apply(lambda s: tuple(np.round(s.values,6))); fr2 = B.groupby(K).frequency.apply(lambda s: tuple(np.round(s.values,6)))
print("distinct frequency axes:", len(set(fr)|set(fr2)))
F = np.array(next(iter(set(fr))))[::-1] if fr.iloc[0][0] > fr.iloc[0][-1] else np.array(fr.iloc[0]); print(F[[0,-1]], len(F))
# one record per spectrum, both files, with label (0 = 1 arc, 1 = 2 arcs) and params in bat fitting units
def recs(X, model):
    out=[]
    for key, s in X.groupby(K, sort=False):
        s = s.sort_values("frequency"); r = s.iloc[0]
        if model==1: v=[r.L0,r.R0,r.Rsei,r.CPEsei_0,r.CPEsei_1,r.Rct,r.CPEdl_0,r.CPEdl_1,r.C2,r.Wo1,r.Wo2]; k=1
        else: v=[r.L0,r.R0,r.Rmulti,r.CPEmulti_0,r.CPEmulti_1,r.C2,r.Wo1,r.Wo2]; k=0
        v=np.array(v,float); u=np.where(bat.LIN[k,:bat.NP[k]], v, np.log10(np.abs(v)+1e-30))
        out.append(dict(Cell=key[0],Temp=key[1],loop=key[2],SoC=key[3],y=k,f=s.frequency.values,Z=s.Re.values+1j*s.Im.values,p=u,pos=(v>0).all()))
    return out
R = recs(A,1)+recs(B,3); df = pd.DataFrame(R)
print(len(df), df.y.value_counts().to_dict(), "non-positive params:", (~df.pos).sum())
# check bat.zfrom reproduces authors' fits (same as step 1, now through the module)
e=[np.median(np.abs(bat.zfrom(r.y, bat.sort_arcs(r.y, r.p[None]), r.f)[0]-r.Z)/np.abs(r.Z)) for r in df.sample(300,random_state=0).itertuples()]
print("bat.zfrom vs measured, median rel. error:", round(float(np.median(e)),4))
split = {"tune":["a1","b1","d1"],"cal":["a2","b2","c1"],"test":["a3","a4","b3","b4","c2","d2"]}
df["set"] = df.Cell.map({c:s for s,cs in split.items() for c in cs}); print(pd.crosstab(df.set, df.y))
df.to_pickle(".cache/opendata/tum_records.pkl")

# %% [python] Simulate 60,000 training spectra for the three battery circuit classes from tuning-cell fits
import torch, time, json
torch.set_num_threads(2)
rng = np.random.default_rng(2028)
# reference grid = the most common frequency axis
axes = df.f.apply(lambda a: tuple(np.round(a,6))); Fref = np.array(axes.value_counts().index[0]); print("ref grid", Fref[[0,-1]], len(Fref), "share on it", round((axes==tuple(Fref)).mean(),3))
def to_ref(f, Z):
    o=np.argsort(f); f,Z=f[o],Z[o]; lf=np.log10(Fref)
    m=np.interp(lf,np.log10(f),np.log10(np.abs(Z))); ph=np.interp(lf,np.log10(f),np.unwrap(np.angle(Z)))
    return 10**m*np.exp(1j*ph)
# parameter pools from TUNING cells only (fitting units, arcs sorted by time constant)
tune = df[df.set=="tune"]
pool = {k: bat.sort_arcs(k, np.stack(tune[tune.y==k].p.values)) for k in (0,1)}
LO = np.zeros((bat.K,bat.MAXP)); HI = np.ones((bat.K,bat.MAXP))
for k in (0,1):
    lo, hi = pool[k].min(0), pool[k].max(0); lin = bat.LIN[k,:bat.NP[k]]
    LO[k,:bat.NP[k]] = np.where(lin, np.maximum(lo-0.05,0.3), lo-0.5); HI[k,:bat.NP[k]] = np.where(lin, np.minimum(hi+0.05,1.0), hi+0.5)
# 3-arc class: bounds = 2-arc bounds with the arc block repeated
arc_lo = np.minimum(LO[1,2:5], LO[1,5:8]); arc_hi = np.maximum(HI[1,2:5], HI[1,5:8])
LO[2,:bat.NP[2]] = np.r_[LO[1,:2], arc_lo, arc_lo, arc_lo, LO[1,8:11]]; HI[2,:bat.NP[2]] = np.r_[HI[1,:2], arc_hi, arc_hi, arc_hi, HI[1,8:11]]
def sample(k, n):
    if k < 2:
        b = pool[k][rng.integers(0, len(pool[k]), n)]
        jit = np.where(bat.LIN[k,:bat.NP[k]], rng.normal(0,0.03,b.shape), rng.normal(0,0.3,b.shape))
        v = np.clip(b+jit, LO[k,:bat.NP[k]], HI[k,:bat.NP[k]])
    else:  # take a 2-arc vector and insert a third arc with its time constant 0.1-10x outside/between existing ones
        b = sample(1, n); taus = np.stack([(b[:,2+3*a]+b[:,3+3*a])/b[:,4+3*a] for a in range(2)],1)
        n3 = rng.uniform(arc_lo[2], arc_hi[2], n); R3 = rng.uniform(arc_lo[0], arc_hi[0], n)
        t3 = rng.uniform(taus.min(1)-1, taus.max(1)+1)                 # log10 tau of the new arc
        Q3 = n3*t3 - R3                                                  # log10 Q = n*log10(tau) - log10(R)
        v = np.c_[b[:,:8], R3, np.clip(Q3, arc_lo[1], arc_hi[1]), n3, b[:,8:]]
    return bat.sort_arcs(k, v)
N_PER = 20000; Xs, ys, Ts = [], [], []
t0=time.time()
for k in range(bat.K):
    v = sample(k, N_PER); Z = bat.zfrom(k, v, Fref)
    import qsml
    Z = qsml.corrupt(Z, 2*np.pi*Fref, rng, smin=1e-3, smax=1e-2)
    good = np.isfinite(Z).all(1) & (np.abs(Z)>0).all(1)
    Xs.append(bat.feat(Z[good])); ys.append(np.full(good.sum(),k)); T=np.zeros((good.sum(),bat.MAXP)); T[:,:bat.NP[k]]=v[good]; Ts.append(T)
Xs, ys, Ts = np.concatenate(Xs), np.concatenate(ys), np.concatenate(Ts)
print("simulated", np.bincount(ys), f"{time.time()-t0:.0f}s")
pm = np.zeros((bat.K,bat.MAXP)); ps = np.ones((bat.K,bat.MAXP))
for k in range(bat.K):
    pm[k,:bat.NP[k]] = Ts[ys==k,:bat.NP[k]].mean(0); ps[k,:bat.NP[k]] = Ts[ys==k,:bat.NP[k]].std(0)+1e-6
# real spectra on the reference grid
Zr = np.array([to_ref(f,z) for f,z in zip(df.f, df.Z)]); Xr = bat.feat(Zr)
np.savez_compressed(".cache/opendata/tum_train.npz", Xs=Xs, ys=ys, Ts=Ts, pm=pm, ps=ps, LO=LO, HI=HI, Fref=Fref, Xr=Xr)
# sanity: does a simulated spectrum look like the real ones? compare feature ranges
print("feature mean |phase| sim vs real:", np.abs(Xs[:,1]).mean().round(3), np.abs(Xr[:,1]).mean().round(3))

# %% [python] Train three ResNet-1D seeds on the simulated battery spectra and predict all TUM spectra
P = {}
for seed in (1,2,3):
    t0=time.time()
    net = bat.train(Xs, ys, Ts, pm, ps, seed, epochs=12, w=48, lr=1e-3, drop=0.1)
    torch.save(net.state_dict(), f".cache/opendata/tum_net_{seed}.pt")
    p, r = bat.predict(net, Xr, pm, ps); P[seed] = (p, r)
    np.savez_compressed(f".cache/opendata/tum_pred_{seed}.npz", p=p, r=r)
    acc_tune = (p[df.set.values=="tune"].argmax(1)==df.y.values[df.set.values=="tune"]).mean()
    print(f"seed {seed}: {time.time()-t0:.0f}s; ResNet agreement on tuning cells {acc_tune:.3f}; share predicted 3arc {np.mean(p.argmax(1)==2):.3f}", flush=True)

# %% [python] Time the CNLS fitting of three candidate circuits on 40 TUM spectra
from multiprocessing import Pool
pe = np.mean([P[s][0] for s in (1,2,3)],0); re_ = np.mean([P[s][1] for s in (1,2,3)],0)
np.savez_compressed(".cache/opendata/tum_pred_ens.npz", p=pe, r=re_)
# CNLS bounds: tuning-range bounds widened by a further 1 decade (exponents 0.3-1)
LOf = np.where(bat.LIN, np.maximum(LO-0.1,0.3), LO-1.0); HIf = np.where(bat.LIN, np.minimum(HI+0.1,1.0), HI+1.0)
jobs = [(f, z, np.clip(re_[i], LOf+1e-6, HIf-1e-6), LOf, HIf) for i,(f,z) in enumerate(zip(df.f, df.Z))]
t0=time.time()
with Pool(2) as pool: test = pool.map(bat.all_job, jobs[:40], chunksize=4)
dt=(time.time()-t0)/40; print(f"{dt:.2f} s per spectrum (2 workers) -> full run about {dt*len(jobs)/60:.0f} min")
print("BIC pick vs label on these 40:", np.mean([np.argmin(b) == y for (b,_,_),y in zip(test, df.y.values[:40])]))

# %% [python] Fit three candidate circuits by CNLS to all 10,130 TUM spectra from ResNet starts
import pickle
t0=time.time(); FT=[]
with Pool(2) as pool:
    for i, res in enumerate(pool.imap(bat.all_job, jobs, chunksize=8)):
        FT.append(res)
        if (i+1) % 2000 == 0:
            pickle.dump(FT, open(".cache/opendata/tum_fits.pkl","wb")); print(f"{i+1} fitted, {(time.time()-t0)/60:.1f} min", flush=True)
pickle.dump(FT, open(".cache/opendata/tum_fits.pkl","wb")); print("done", len(FT), f"{(time.time()-t0)/60:.1f} min")

# %% [python] Tune fusion on tuning cells and measure agreement with author labels on test cells
from scipy.stats import beta
Bm = np.array([b for b,_,_ in FT]); RSS = np.array([r for _,_,r in FT]); y = df.y.values; S = df.set.values
def fuse(p, B, a, T):
    d = B - B.min(1, keepdims=True); lq = a*np.log(np.clip(p,1e-12,1)) - d/(2*T); lq -= lq.max(1, keepdims=True); q = np.exp(lq); return q/q.sum(1, keepdims=True)
tu = S=="tune"; best=None
for a in [0, 0.25, 0.5, 1, 2]:
    for T in [1, 3, 10, 30, 100, 300, 1000, 3000, 1e4]:
        q = fuse(pe[tu], Bm[tu], a, T); ll = -np.mean(np.log(np.clip(q[np.arange(tu.sum()), y[tu]],1e-12,1)))
        if best is None or ll < best[0]: best = (ll, a, T)
_, A_, T_ = best; print("fusion weights tuned on tuning cells: a =", A_, "T =", T_, "log-loss", round(best[0],3))
Q = fuse(pe, Bm, A_, T_)
methods = {"ResNet-1D only": pe, "CNLS + BIC only": np.eye(3)[Bm.argmin(1)], "Fused (ours)": Q}
te = S=="test"; cells = df.Cell.values
rng_b = np.random.default_rng(0); tcells = np.unique(cells[te])
def cluster_ci(v, mask, nb=2000):
    """bootstrap over test cells: resample cells with replacement, pool their spectra"""
    idx = {c: np.where(mask & (cells==c))[0] for c in tcells}; out=[]
    for _ in range(nb):
        cs = rng_b.choice(tcells, len(tcells)); ii = np.concatenate([idx[c] for c in cs]); out.append(v[ii].mean())
    return np.percentile(out,[2.5,97.5])
rows=[]
for nm, M in methods.items():
    ok = (M.argmax(1)==y).astype(float); lo,hi = cluster_ci(ok, te)
    per = [ok[te & (cells==c)].mean() for c in tcells]
    rows.append(dict(method=nm, set="test cells (6)", agreement=ok[te].mean(), ci_low=lo, ci_high=hi, per_cell_min=min(per), per_cell_max=max(per),
                     predicted_3arc=(M[te].argmax(1)==2).mean()))
T1 = pd.DataFrame(rows); print(T1.round(3).to_string(index=False))
print("confusion (fused, test): rows true 1arc/2arc, cols pred 1/2/3arc\n", pd.crosstab(y[te], Q[te].argmax(1)))

# %% [python] Calibrate guaranteed-risk abstention and conformal sets on calibration cells, evaluate on test cells
ok01 = (Bm[:,:2].argmin(1)==y)
print("CNLS+BIC restricted to 1 vs 2 arcs, test agreement:", ok01[te].mean().round(3))
d12 = Bm[:,0]-Bm[:,1]; print("median BIC(1arc)-BIC(2arc) on test, label 1arc:", np.median(d12[te&(y==0)]).round(1), "| label 2arc:", np.median(d12[te&(y==1)]).round(1))
# ---- guaranteed-risk abstention (Geifman & El-Yaniv), calibrated on the 3 calibration cells ----
def sgr(conf, ok, rstar, delta=0.05):
    o = np.argsort(-conf); okc = ok[o]; m = len(o); kq = int(np.ceil(np.log2(m))); d = delta/kq; lo_, hi_ = 0, m-1; out=None
    for _ in range(kq):
        mid = (lo_+hi_+1)//2; n_ = mid+1; e = n_-okc[:n_].sum(); b = beta.ppf(1-d, e+1, n_-e) if e<n_ else 1.0
        if b < rstar: out=(conf[o][mid], n_/m, b); lo_=mid
        else: hi_=mid-1
        if lo_>=hi_: break
    return out
ca = S=="cal"; rows=[]
for nm in ["ResNet-1D only","Fused (ours)"]:
    M = methods[nm]; c = M.max(1); ok = (M.argmax(1)==y).astype(float)
    for r in [0.02, 0.05, 0.10, 0.20]:
        t = sgr(c[ca], ok[ca], r)
        if t is None: rows.append(dict(method=nm, risk_target=r, answered_test=0.0)); continue
        ans = te & (c>=t[0]); err = 1-ok[ans].mean() if ans.any() else np.nan
        # cluster-bootstrap upper bound of the test error among answered
        idx = {cc: np.where(ans & (cells==cc))[0] for cc in tcells}; bs=[]
        for _ in range(2000):
            cs = rng_b.choice(tcells, len(tcells)); ii=np.concatenate([idx[x] for x in cs]); bs.append(1-ok[ii].mean() if len(ii) else np.nan)
        rows.append(dict(method=nm, risk_target=r, threshold=t[0], answered_cal=t[1], cal_upper_bound=t[2], answered_test=ans.sum()/te.sum(),
                         error_test=err, error_test_ci_high=np.nanpercentile(bs,97.5), guarantee_held=bool(err<=r)))
T2 = pd.DataFrame(rows); print(T2.round(3).to_string(index=False))
# ---- conformal sets (alpha = 0.10): standard and class-conditional (Mondrian); classes 0/1 only occur as labels ----
rows=[]
for nm in ["ResNet-1D only","Fused (ours)"]:
    M = methods[nm]; sc = 1-M[ca][np.arange(ca.sum()), y[ca]]
    m_ = len(sc); q = np.quantile(sc, min(1,np.ceil((m_+1)*0.9)/m_), method="higher"); Sset = (1-M[te])<=q
    qk = {k: np.quantile(sc[y[ca]==k], min(1,np.ceil(((y[ca]==k).sum()+1)*0.9)/(y[ca]==k).sum()), method="higher") for k in (0,1)}
    Smon = np.stack([(1-M[te][:,k])<=qk.get(k, q) for k in range(3)],1)
    for kind, SS in [("standard", Sset), ("Mondrian", Smon)]:
        cov = SS[np.arange(te.sum()), y[te]]
        rows.append(dict(method=nm, conformal=kind, coverage=cov.mean(), coverage_1arc=cov[y[te]==0].mean(), coverage_2arc=cov[y[te]==1].mean(),
                         mean_set_size=SS.sum(1).mean(), singleton_share=(SS.sum(1)==1).mean()))
T3 = pd.DataFrame(rows); print(T3.round(3).to_string(index=False))

# %% [python] Risk-coverage comparison and per-temperature/SoC breakdown; save the TUM result tables
# risk-coverage on test: error among the most confident x% (ranking quality, no calibration involved)
rc=[]
for nm in ["ResNet-1D only","Fused (ours)"]:
    M=methods[nm]; c=M.max(1)[te]; ok=(M.argmax(1)==y)[te]; o=np.argsort(-c)
    for cov in [0.25,0.5,0.75,0.9,1.0]:
        n_=int(round(cov*len(o))); rc.append(dict(method=nm, coverage=cov, error=1-ok[o[:n_]].mean()))
RC = pd.DataFrame(rc).pivot(index="coverage", columns="method", values="error"); print("test error among the most confident share:\n", RC.round(3))
# breakdown by temperature and SoC for the fused system at the 10 % guarantee
thr10 = T2[(T2.method=="Fused (ours)")&(T2.risk_target==0.10)].threshold.iloc[0]
cq = Q.max(1); okq = (Q.argmax(1)==y)
sub = df[te].assign(ok=okq[te], ans=(cq>=thr10)[te], okr=(methods["ResNet-1D only"].argmax(1)==y)[te])
rows=[]
for by in ["Temp","SoC"]:
    for v,g in sub.groupby(by):
        rows.append(dict(group=by, value=v, n=len(g), share_1arc_label=(g.y==0).mean(), agreement_fused=g.ok.mean(), answered_at_10pct=g.ans.mean(),
                         error_among_answered=1-g.ok[g.ans].mean() if g.ans.any() else np.nan))
T4 = pd.DataFrame(rows); print(T4[T4.group=="Temp"].round(3).to_string(index=False)); print(T4[T4.group=="SoC"].round(3).to_string(index=False))
os.makedirs("results", exist_ok=True)
pd.concat([T1.assign(table="agreement"), T2.assign(table="guaranteed_risk"), T3.assign(table="conformal")]).to_csv("results/TUM_validasi.csv", index=False)
T4.to_csv("results/TUM_per_SoC_suhu.csv", index=False)
np.savez_compressed(".cache/opendata/tum_eval.npz", Q=Q, pe=pe, Bm=Bm, A=A_, T=T_, thr10=thr10)

# %% [python] Load LiPo and Keysight spectra, check the LiPo authors' circuit, and fit three candidates by multistart CNLS
import glob
# ---- LiPo: spectra + authors' fits (row i of model_fit_cycle_N.csv <-> i_EIS.csv) ----
Lrows=[]
for c in range(1,6):
    for d in glob.glob(L+f"LiPO_{c}/EIS_Charge_*/EIS_*"):
        if not os.path.isdir(d): continue
        cyc=int(d.rsplit("_",1)[1]); fit=pd.read_csv(L+f"LiPO_{c}_fit/model_fit_cycle_{cyc}.csv")
        for i in range(len(fit)):
            z=np.loadtxt(f"{d}/{i}_EIS.csv"); o=np.argsort(z[:,0])
            Lrows.append(dict(cell=c,cycle=cyc,i=i,f=z[o,0],Z=z[o,1]+1j*z[o,2],**fit.iloc[i].to_dict()))
LP = pd.DataFrame(Lrows); print("LiPo spectra", len(LP))
def lipo_author(r, f, variant):
    w=2*np.pi*f; z=1j*w*r.L+r.RO+r.R1/(1+r.R1*r.Q1*(1j*w)**r.a1)+r.R2/(1+r.R2*r.Q2*(1j*w)**r.a2)
    return z+1/(1j*w*r.Q) if variant=="series C" else z
for v in ["series C","no tail"]:
    e=[np.median(np.abs(lipo_author(r,r.f,v)-r.Z)/np.abs(r.Z)) for r in LP.sample(100,random_state=0).itertuples()]
    print(f"LiPo authors' circuit ({v}) vs measured, median rel. error {np.median(e):.4f}")
# ---- Keysight 21700 cells ----
KS=[]
for fpath in sorted(glob.glob("data/keysight/ID[0-9][0-9].csv") or glob.glob("data/uploads/*-ID[0-9][0-9].csv")):  # data/keysight: from download_data.py (54 cells; the manuscript used 53, without ID34)
    t=pd.read_csv(fpath); o=np.argsort(t.Frequency_Hz.values)
    KS.append(dict(cell=os.path.basename(fpath).split("-")[-1][:-4], f=t.Frequency_Hz.values[o], Z=(t.Real_Ohm.values+1j*t.Imag_Ohm.values)[o]))
KS=pd.DataFrame(KS); print("Keysight cells", len(KS), "points", len(KS.f[0]), KS.f[0][[0,-1]])
# broad bounds (log10 except exponents), same for every class
bl = dict(L0=(-9,-5), R0=(-4,0), R=(-5,0), Q=(-3,3), n=(0.3,1.0), C2=(-2,4), Wr=(-5,0), Wt=(-2,4))
BLO=np.zeros((bat.K,bat.MAXP)); BHI=np.ones((bat.K,bat.MAXP))
for k in range(bat.K):
    for j,nm in enumerate(bat.names(k)):
        key = nm if nm in bl else nm[0]; BLO[k,j],BHI[k,j]=bl[key]
jobs2 = [(r.f, r.Z, BLO, BHI, 5, i) for i,r in enumerate(LP.itertuples())] + [(r.f, r.Z, BLO, BHI, 5, 10000+i) for i,r in enumerate(KS.itertuples())]
t0=time.time()
with Pool(2) as pool: F2 = pool.map(bat.multistart_job, jobs2, chunksize=4)
pickle.dump(dict(F2=F2), open(".cache/opendata/lipo_keysight_fits.pkl","wb")); print(f"fitted {len(F2)} spectra in {(time.time()-t0)/60:.1f} min")

# %% [python] Summarise structure choice and parameter agreement for LiPo and Keysight cells
B2 = np.array([b for b,_,_ in F2]); P2 = [p for _,p,_ in F2]; nL = len(LP)
def summarise(Bx, name):
    pick = Bx.argmin(1); sb = np.sort(Bx,1); gap = sb[:,1]-sb[:,0]; ans = gap > 10
    pick12 = Bx[:,:2].argmin(1)
    return dict(dataset=name, n=len(Bx), share_1arc=np.mean(pick==0), share_2arc=np.mean(pick==1), share_3arc=np.mean(pick==2),
                answered_bic_gap10=ans.mean(), share_2arc_among_answered=np.mean(pick[ans]==1) if ans.any() else np.nan,
                share_2arc_1v2_only=np.mean(pick12==1), median_bic_1arc_minus_2arc=np.median(Bx[:,0]-Bx[:,1]))
S1 = pd.DataFrame([summarise(B2[:nL],"LiPo (5 cells)"), summarise(B2[nL:],"Keysight 21700 (53 cells)")]); print(S1.round(3).to_string(index=False))
# LiPo parameter agreement: our 2-arc fit vs the authors' fit (arcs ordered by time constant in both)
rel = {"R0":[], "R_fast":[], "R_slow":[]}; fitq=[]
for i,r in enumerate(LP.itertuples()):
    v = bat.sort_arcs(1, P2[i][1][None])[0]; R0o, Ra, Rb = 10**v[1], 10**v[2], 10**v[5]
    ta = (np.log10(r.R1*r.Q1))/r.a1; tb = (np.log10(r.R2*r.Q2))/r.a2; Rf, Rs = (r.R1, r.R2) if ta<tb else (r.R2, r.R1)
    rel["R0"].append(R0o/r.RO-1); rel["R_fast"].append(Ra/Rf-1); rel["R_slow"].append(Rb/Rs-1)
    fitq.append(np.median(np.abs(bat.zfrom(1, P2[i][1][None], r.f)[0]-r.Z)/np.abs(r.Z)))
LPrel = pd.DataFrame(rel)
print("LiPo, our 2-arc fit vs authors: median |relative difference|:", LPrel.abs().median().round(3).to_dict(), "| share within 10%:", (LPrel.abs()<0.1).mean().round(3).to_dict())
print("LiPo, our 2-arc fit median rel. residual:", np.median(fitq).round(4), "(authors' circuit: 0.0047)")
LPc = LP[["cell"]].assign(pick=B2[:nL].argmin(1), R0=LPrel.R0, Rf=LPrel.R_fast, Rs=LPrel.R_slow)
per_cell = LPc.groupby("cell").agg(n=("pick","size"), share_2arc=("pick", lambda s: np.mean(s==1)), share_3arc=("pick", lambda s: np.mean(s==2)),
                                    med_absdiff_R0=("R0", lambda s: np.median(np.abs(s))), med_absdiff_Rfast=("Rf", lambda s: np.median(np.abs(s))), med_absdiff_Rslow=("Rs", lambda s: np.median(np.abs(s))))
print(per_cell.round(3).to_string())
# Keysight: consistency across nominally identical cells
pk = B2[nL:].argmin(1); vals, cnt = np.unique(pk, return_counts=True); print("Keysight picks:", dict(zip([bat.CLASSES[v] for v in vals], cnt)))
R0k = np.array([10**P2[nL+i][pk[i]][1] for i in range(len(KS))]); print("Keysight R0 (mOhm): median", np.median(R0k*1e3).round(2), "CV", (R0k.std()/R0k.mean()).round(3))
out = pd.concat([S1.assign(table="structure"), per_cell.reset_index().assign(dataset="LiPo", table="LiPo per cell")])
out.to_csv("results/LiPo_validasi.csv", index=False)
pd.DataFrame(dict(cell=KS.cell, pick=[bat.CLASSES[v] for v in pk], R0_mOhm=R0k*1e3, bic_1arc=B2[nL:,0], bic_2arc=B2[nL:,1], bic_3arc=B2[nL:,2])).to_csv("results/Keysight_konsistensi.csv", index=False)

# %% [python] Check kernel state and the per-SoC table before drawing figures
import numpy as np, pandas as pd
print([k for k in ['df','Q','pe','Bm','re_','methods','P'] if k in globals()])
ev = np.load(".cache/opendata/tum_eval.npz", allow_pickle=True); print({k: ev[k].shape for k in ev.files}, float(ev['thr10']))
print(df.columns.tolist(), df.set.value_counts().to_dict())
print(pd.read_csv("results/TUM_per_SoC_suhu.csv").head(20).to_string())

# %% [python] Compute agreement per SoC with cell-bootstrap intervals on the test cells
import pickle
FT = pickle.load(open(".cache/opendata/tum_fits.pkl","rb")); print(type(FT), len(FT), type(FT[0]), [type(x) for x in FT[0]][:3])
te = (df.set=="test").values; conf = Q.max(1); predQ = Q.argmax(1); ans = conf >= float(ev['thr10'])
y = df.y.values
print("test answered", ans[te].mean().round(3), "error among answered", (predQ[te&ans]!=y[te&ans]).mean().round(3))
# cluster bootstrap over the six test cells, per SoC
rng = np.random.default_rng(0); cells = df.Cell[te].unique(); dte = df[te].assign(ok=(predQ[te]==y[te]), ans=ans[te])
soc = np.sort(dte.SoC.unique()); g = {c: dte[dte.Cell==c] for c in cells}
B=[]
for b in range(2000):
    d = pd.concat([g[c] for c in rng.choice(cells, len(cells))]); B.append(d.groupby("SoC").ok.mean().reindex(soc).values)
B=np.array(B); lo,hi = np.nanpercentile(B,[2.5,97.5],0); est = dte.groupby("SoC").ok.mean().reindex(soc).values
ansS = dte.groupby("SoC").ans.mean().reindex(soc).values
SOC = pd.DataFrame(dict(SoC=soc, agreement=est, ci_lo=lo, ci_hi=hi, answered=ansS)); print(SOC.round(3).to_string(index=False))

# %% [python] Draw example Nyquist plots for answered, abstained and disagreeing test spectra
import os
try:
    exec(open(os.environ["CS_PLUGINS"] + "/claude-science/skills/sci-core-figure-style/kernel.py", "rb").read())
except (KeyError, OSError):
    print("figure helpers not loaded")
    apply_figure_style = set_frame = panel_letter = goodness_arrow = check_figure = render_check = panel_crops = lambda *a, **k: {}
import matplotlib.pyplot as plt, bat
apply_figure_style(sizes=(9, 8, 7))
idx = np.where(te)[0]
groups = {"Answered, agrees": idx[ans[idx] & (predQ[idx]==y[idx])],
          "Abstained": idx[~ans[idx]],
          "Answered, disagrees": idx[ans[idx] & (predQ[idx]!=y[idx])]}
pick = {}
for k, ii in groups.items():
    m = np.median(conf[ii]); pick[k] = ii[np.argmin(np.abs(conf[ii]-m))]
    i = pick[k]; print(k, "n =", len(ii), "| example cell", df.Cell.iat[i], df.Temp.iat[i], "C SoC", df.SoC.iat[i], "| label", bat.CLASSES[y[i]], "pred", bat.CLASSES[predQ[i]], "conf", conf[i].round(3), "| q", Q[i].round(3))
# Shows: Example test-cell spectra: Nyquist plots (Re Z across, -Im Z up) for an answered-agreeing, an abstained and an answered-disagreeing spectrum, measured points with the chosen circuit's CNLS fit.
# Methods: TUM_nyquist_examples.png
# 1. Test cells only (a3, a4, b3, b4, c2, d2); fused ResNet + CNLS/BIC class probabilities per spectrum.
# 2. A spectrum is answered when its top fused probability reaches the threshold set on the calibration cells for a guaranteed 10% risk (delta 0.05); else abstained.
# 3. Agreement means the chosen circuit matches the circuit the dataset's authors fitted (1 or 2 arcs).
# 4. In each group, the example shown is the spectrum whose top probability is closest to the group median.
# 5. Lines: impedance of the chosen circuit (L0-R0-n(R||CPE)-(C2||open Warburg)) at its CNLS parameters, on a dense frequency grid within the measured range.
fig, axs = plt.subplots(1, 3, figsize=(7.08, 2.5), layout="constrained")
for ax, (k, i), L in zip(axs, pick.items(), "abc"):
    f = df.f.iat[i]; Z = df.Z.iat[i]; c = predQ[i]
    fd = np.logspace(np.log10(f.min()), np.log10(f.max()), 300)
    Zf = bat.zfrom(c, np.asarray(FT[i][1][c])[None], fd)[0]
    ax.plot(Z.real*1e3, -Z.imag*1e3, "o", ms=3.5, mfc="none", mec="#333333", label="measured")
    ax.plot(Zf.real*1e3, -Zf.imag*1e3, "-", color="#1f5fa8", lw=1.3, label=f"fit, {bat.CLASSES[c].replace('arc',' arc')}{'s' if c>0 else ''}")
    ax.set_aspect("equal", adjustable="datalim"); ax.margins(0.06)
    ax.set_xlabel("Re Z (mΩ)"); ax.set_ylabel("−Im Z (mΩ)" if L=="a" else "")
    ax.set_title(f"{k}\nlabel {y[i]+1} arc{'s' if y[i] else ''}, top p = {conf[i]:.2f}", loc="left")
    ax.legend(loc="upper left", fontsize=7, handlelength=1.2)
    panel_letter(ax, L)
fig.savefig("results/TUM_nyquist_examples.png"); check_figure(fig, "results/TUM_nyquist_examples.png", final_width_in=7.2, min_pt=7); plt.close(fig)

# %% [python] Draw agreement and answered share against state of charge
print(SOC.loc[SOC.agreement.idxmin()].round(3).to_dict(), SOC.loc[SOC.agreement.idxmax()].round(3).to_dict())
SOC.to_csv("results/TUM_agreement_vs_SoC.csv", index=False)
# Shows: Agreement vs state of charge: line plot, SoC across, share up, fused agreement with authors' circuit (95% cell-bootstrap band) and share answered at 10% risk. Agreement lowest at SoC 65 (0.643), highest at 100 (0.993).
# Methods: TUM_agreement_vs_SoC.png
# 1. Test cells only (six cells, 4,950 spectra); fused ResNet + CNLS/BIC prediction per spectrum.
# 2. Agreement = share of spectra whose chosen circuit (1, 2 or 3 arcs) matches the authors' fitted circuit, per SoC step of 5%.
# 3. Band: 95% percentile interval from 2,000 bootstrap resamples of whole cells.
# 4. Answered = share whose top fused probability reaches the calibration-cell threshold for a guaranteed 10% risk.
fig, ax = plt.subplots(figsize=(3.5, 2.5), layout="constrained")
ax.fill_between(SOC.SoC, SOC.ci_lo, SOC.ci_hi, color="#1f5fa8", alpha=0.18, lw=0)
ax.plot(SOC.SoC, SOC.agreement, "o-", color="#1f5fa8", ms=3, lw=1.3, label="agreement (95% CI)")
ax.plot(SOC.SoC, SOC.answered, "s--", color="#6B6B6B", ms=3, lw=1.0, mfc="white", label="answered at 10% risk")
ax.set_xlabel("State of charge (%)"); ax.set_ylabel("Share of test spectra"); ax.set_ylim(0.5, 1.02); ax.set_xticks(range(0,101,20))
ax.grid(axis="y", lw=0.4, alpha=0.4); ax.margins(x=0.03)
fig.legend(loc="outside lower center", ncols=2, fontsize=7)
fig.savefig("results/TUM_agreement_vs_SoC.png"); check_figure(fig, "results/TUM_agreement_vs_SoC.png", final_width_in=3.5, min_pt=7); plt.close(fig)

# %% [python] Show the TUM validation table to quote in the draft
V = pd.read_csv("results/TUM_validasi.csv"); print(V.to_string())

# %% [python] Write the report and the draft manuscript subsection with its table
tex = r"""% DRAFT Subsection 4.8 -- not yet inserted into main.tex
\subsection{Validation on measured battery spectra}\label{sec:measured}

\paragraph{Data and protocol.} We tested the system on two public sets of measured lithium-ion spectra that were not used in Sections~4.1--4.7. The first (TUM) holds 10\,130 spectra from 12 cells at 10, 25 and 40\,\textdegree C and 0--100\,\% state of charge (SoC), 30 points from 9.3\,mHz to 936\,Hz, each with the equivalent circuit that the data's authors fitted: one or two $R\|\mathrm{CPE}$ arcs between a series $L_0$--$R_0$ and a $C_2\|W_\mathrm{o}$ diffusion tail. Recomputing the impedance from the authors' parameters reproduced the measurements with a median relative error of 0.16\,\% (two arcs) and 0.30\,\% (one arc), which fixes the circuit convention. We treat the authors' choice as an expert label, so we report \emph{agreement} with it rather than accuracy. Cells were split before any fitting: three for tuning (parameter ranges, fusion weights $a=0.5$, $T=10^4$), three for calibration (selective risk and conformal sets) and six for testing (4\,950 spectra). The ResNet-1D was trained only on 60\,000 simulated spectra of three candidates (one, two and three arcs, the last as a distractor) on the TUM frequency grid; CNLS fits of all three candidates gave the BIC term. The label is strongly tied to temperature: one arc accounts for 2.8\,\% of test spectra at 10\,\textdegree C and 70.9\,\% at 40\,\textdegree C.

\paragraph{Agreement and guaranteed risk.} On the test cells the fused system agreed with the authors' circuit on 84.4\,\% of spectra (95\,\% cell-bootstrap CI 81.8--86.1\,\%; per cell 78.4--87.3\,\%), the same as the network alone (84.5\,\%). CNLS with BIC alone agreed on only 55.4\,\%, because it chose the three-arc distractor for 32.1\,\% of spectra. Fusion changed what the system was confident about rather than how often it was right: among the most confident quarter of test spectra the error was 2.7\,\% for the fused system against 4.9\,\% for the network. With thresholds set on the calibration cells for a guaranteed risk of 10\,\% ($\delta=0.05$), the fused system answered 83.7\,\% of test spectra with an error of 7.2\,\% among them, whereas the network alone could answer only 29.4\,\% at the same guarantee (Table~\ref{tab:measured}). The guarantee held at all four target levels for both methods. Agreement varied with SoC (Fig.~\ref{fig:soc}): it was highest at 100\,\% (99.3\,\%) and lowest at 60--70\,\% SoC (64--71\,\%), where the authors switched between one and two arcs; there the system also answered fewer spectra. Mondrian conformal sets at $\alpha=0.10$ reached 92.1\,\% coverage (93.1\,\% for one-arc and 91.6\,\% for two-arc labels) with 1.83 circuits per set, whereas standard sets covered one-arc spectra only 67.3\,\% of the time.

\paragraph{Parameter agreement and consistency.} The second set (LiPo; 549 spectra, 5 cells, 0.2\,Hz--5\,kHz) has no structure labels, but each spectrum has the authors' two-arc fit. Restricted to one versus two arcs, BIC chose two arcs for every spectrum; with the three-arc candidate available, it preferred three arcs for 63.9\,\%. Our two-arc CNLS fit reproduced $R_0$ of the authors' fit within a median of 1.2\,\%, but the two arc resistances only within about 20\,\% (median 22.9\,\% and 19.4\,\%), while its median residual was 0.05\,\% against 0.47\,\% for the authors' circuit, which ends in a series CPE instead of $C_2\|W_\mathrm{o}$. Arc resistances are therefore less identifiable than $R_0$ on these spectra, and depend on the tail model. Across 53 nominally identical 21700 cells measured at 30\,\% SoC (Keysight), BIC chose two arcs for 44 cells (83\,\%), and $R_0$ varied with a coefficient of variation of 1.7\,\%.

\begin{table}[t]
\caption{Measured TUM spectra, six test cells (4\,950 spectra). Agreement with the authors' fitted circuit; selective rows use thresholds set on three separate calibration cells ($\delta=0.05$).}\label{tab:measured}
\begin{tabular}{lccc}
\toprule
 & ResNet-1D & CNLS+BIC & Fused \\
\midrule
Agreement (\%) & 84.5 & 55.4 & 84.4 \\
\quad 95\,\% CI (cell bootstrap) & 82.0--86.2 & 52.1--57.9 & 81.8--86.1 \\
Predicted three arcs (\%) & 4.2 & 32.1 & 4.3 \\
Answered at 10\,\% guaranteed risk (\%) & 29.4 & -- & 83.7 \\
\quad error among answered (\%) & 6.2 & -- & 7.2 \\
Answered at 5\,\% guaranteed risk (\%) & 19.3 & -- & 21.8 \\
\quad error among answered (\%) & 3.0 & -- & 2.7 \\
Mondrian conformal coverage, $\alpha=0.10$ (\%) & 91.9 & -- & 92.1 \\
\quad mean set size & 1.85 & -- & 1.83 \\
\bottomrule
\end{tabular}
\end{table}

% Figures: results/TUM_agreement_vs_SoC.png (\label{fig:soc}); results/TUM_nyquist_examples.png
"""
open("results/section_4_8_draft.tex","w").write(tex)
rep = """# Validasi pada spektrum baterai terukur (TUM, LiPo, Keysight)

Semua angka di bawah berasal dari sel uji/berkas di folder ini; label penulis dilaporkan sebagai **kecocokan dengan fit pakar**, bukan akurasi.

## TUM (10.130 spektrum, 12 sel; uji = 6 sel, 4.950 spektrum)

| Metode | Kecocokan | CI 95% (bootstrap sel) | Dijawab @ risiko terjamin 10% | Galat di antara yang dijawab |
|---|---|---|---|---|
| ResNet-1D saja | 84,5% | 82,0–86,2% | 29,4% | 6,2% |
| CNLS + BIC saja | 55,4% | 52,1–57,9% | – | – |
| Fusi (kami) | 84,4% | 81,8–86,1% | 83,7% | 7,2% |

Jaminan risiko terpenuhi pada keempat level (2, 5, 10, 20%) untuk ResNet dan fusi. BIC saja memilih rangkaian pengecoh 3 busur pada 32,1% spektrum. Conformal Mondrian (α = 0,10): cakupan 92,1% (1 busur 93,1%, 2 busur 91,6%), 1,83 rangkaian per set; conformal standar hanya 67,3% untuk spektrum berlabel 1 busur.

`TUM_validasi.csv`, `TUM_per_SoC_suhu.csv`

![Kecocokan terhadap SoC](TUM_agreement_vs_SoC.png)

Kecocokan fusi dengan rangkaian penulis (pita: CI 95% bootstrap per sel) dan porsi spektrum yang dijawab pada risiko terjamin 10%, per SoC pada sel uji. Terendah pada SoC 65% (64,3%), tertinggi pada SoC 100% (99,3%); di SoC 60–70% penulis berganti antara 1 dan 2 busur.

`TUM_agreement_vs_SoC.csv`

![Contoh Nyquist](TUM_nyquist_examples.png)

Contoh spektrum uji (titik: terukur; garis: fit CNLS rangkaian terpilih), masing-masing yang probabilitas puncaknya paling dekat median kelompoknya: (a) dijawab dan cocok (3.846 spektrum), (b) abstain (805), (c) dijawab tetapi berbeda dari penulis (299). Contoh (c) menunjukkan bahwa 'salah' di sini sering berupa dua pilihan rangkaian yang sama-sama memadai.

## LiPo (549 spektrum, 5 sel) dan Keysight (53 sel 21700)

| Data | 1 busur | 2 busur | 3 busur | Dijawab (selisih BIC > 10) | 2 busur jika hanya 1 vs 2 |
|---|---|---|---|---|---|
| LiPo | 0% | 36,1% | 63,9% | 67,2% | 100% |
| Keysight | 5,7% | 83,0% | 11,3% | 73,6% | 83,0% |

LiPo, fit 2 busur kami vs fit penulis: median selisih relatif R0 1,2% (100% dalam 10%), R busur cepat 22,9%, R busur lambat 19,4% (34% dalam 10%). Residu median fit kami 0,05% vs 0,47% untuk rangkaian penulis (ekor CPE seri, bukan C2‖Wo), jadi selisih R busur sebagian karena model ekor berbeda. Keysight: R0 median 13,61 mΩ, CV 1,7%.

`LiPo_validasi.csv`, `Keysight_konsistensi.csv`

## Draf naskah

Draf Subbagian 4.8 dan Tabel (LaTeX) ada di `section_4_8_draft.tex`; belum dimasukkan ke `main.tex`.

## Keterbatasan

- Label TUM adalah pilihan fitting penulis, bukan kebenaran; kecocokan sangat bergantung suhu dan SoC.
- LiPo dan Keysight tidak punya label struktur; hanya kecocokan parameter dan konsistensi yang diuji. Jaringan tidak dipakai di sana (grid frekuensi berbeda), hanya CNLS+BIC.
- Dilewati: LiBforSecUse (.mat berisi tabel MATLAB yang tak terbaca), Zhu EIS-Data (tanpa frekuensi), log dioda MOST Wiedzy.
"""
open("results/REPORT.md","w").write(rep); print("ok")

# %% [python] Check where cells now start
import os; print(os.getcwd()); print(os.listdir("."))

# %% [python] Reload TUM results and check the guaranteed-risk threshold is reproduced
import numpy as np, pandas as pd, pickle, os, sys
from scipy.stats import beta
W = os.environ.get("CS_WORKDIR","."); C = W + "/.cache/opendata/"
sys.path.insert(0, W)
df = pickle.load(open(C+"tum_records.pkl","rb"))
ev = np.load(C+"tum_eval.npz", allow_pickle=True); Q = ev["Q"]; thr10=float(ev["thr10"])
y = df.y.values; conf = Q.max(1); pred = Q.argmax(1); err = (pred!=y)
cal = (df.set=="cal").values; te=(df.set=="test").values
def sgr(c, e, r, delta=0.05):
    o = np.argsort(-c); c, e = c[o], e[o]; m=len(c); k=int(np.ceil(np.log2(m))); d=delta/k
    lo, hi = 0, m-1; best=None
    while lo<=hi:
        mid=(lo+hi)//2; n=mid+1; ne=int(e[:n].sum())
        ub = 1.0 if ne==n else beta.ppf(1-d, ne+1, n-ne)
        if ub < r: best=c[mid]; lo=mid+1
        else: hi=mid-1
    return best
t = sgr(conf[cal], err[cal], 0.10); print("reproduced threshold", t, "saved", thr10, "test answered", (conf[te]>=t).mean().round(3))

# %% [python] Measure how many calibration spectra a 5% or 10% guarantee needs
rng=np.random.default_rng(1); ci=np.where(cal)[0]; rows=[]
for n in [100,250,500,1000,2476]:
    for r in [0.05,0.10]:
        R=[]
        for b in range(1 if n==len(ci) else 300):
            s = ci if n==len(ci) else rng.choice(ci,n,replace=False)
            t=sgr(conf[s],err[s],r)
            if t is None: R.append((0,0.0,np.nan)); continue
            a=conf[te]>=t; R.append((1,a.mean(),err[te][a].mean()))
        R=np.array(R); ok=R[:,0]==1
        rows.append(dict(cal_spectra=n, risk=r, share_certified=ok.mean(), answered_median=np.median(R[ok,1]) if ok.any() else 0, answered_q10=np.quantile(R[:,1],0.1),
                         test_error_median=np.nanmedian(R[ok,2]) if ok.any() else np.nan, share_test_error_above_target=np.mean(R[ok,2]>r) if ok.any() else np.nan))
# one calibration cell at a time
for cc in df.Cell[cal].unique():
    s=np.where(cal&(df.Cell==cc).values)[0]
    for r in [0.05,0.10]:
        t=sgr(conf[s],err[s],r); a=conf[te]>=t if t is not None else np.zeros(te.sum(),bool)
        rows.append(dict(cal_spectra=len(s), risk=r, calib_cell=cc, share_certified=float(t is not None), answered_median=a.mean(), test_error_median=err[te][a].mean() if a.any() else np.nan))
CS=pd.DataFrame(rows); print(CS.round(3).to_string(index=False))
CS.to_csv("TUM_calibration_size.csv", index=False)

# %% [python] Time network inference per spectrum with the trained weights
net = bat.ResNet1D(Xr.shape[2]); net.load_state_dict(obj); net.eval(); torch.set_num_threads(2)
Xb = Xr[:2000].astype(np.float32); bat.predict(net, Xb[:10], pm, ps)
t0=time.time(); out = bat.predict(net, Xb, pm, ps); dt=time.time()-t0
print("ResNet inference, one seed:", round(dt/len(Xb)*1e3,3), "ms per spectrum; parameters", sum(p.numel() for p in net.parameters()))
t0=time.time()
for i in range(20): bat.predict(net, Xb[i:i+1], pm, ps)
print("one spectrum at a time:", round((time.time()-t0)/20*1e3,2), "ms")

# %% [python] Find the stored network starting values for CNLS
pe_ = np.load(C+"tum_pred_ens.npz", allow_pickle=True); print(pe_.files)
LO, HI = tr["LO"], tr["HI"]
init = pe_[[k for k in pe_.files if k not in ("P","p","prob")][0]] if "init" not in pe_.files else pe_["init"]
print({k: pe_[k].shape for k in pe_.files})

# %% [python] Time CNLS of the three candidates per measured spectrum on one core
rr = pe_["r"]; idx = np.random.default_rng(3).choice(np.where(te)[0], 60, replace=False)
lo_ = LO if LO.ndim==2 else np.tile(LO,(3,1)); hi_ = HI if HI.ndim==2 else np.tile(HI,(3,1)); print(LO.shape)
t0=time.time()
for i in idx: bat.all_job((df.f.iat[i], df.Z.iat[i], rr[i], lo_, hi_))
dt=(time.time()-t0)/len(idx); print("CNLS, three candidates, one core:", round(dt,3), "s per spectrum")
print("whole-set wall clock reported earlier: 34.9 min / 10130 =", round(34.9*60/10130,3), "s per spectrum")

# %% [python] Save the measured computing costs as a table
pd.DataFrame([dict(item="ResNet-1D inference, one seed, batched", value=0.609, unit="ms per spectrum", note="2 CPU threads, 2000 measured spectra"),
 dict(item="ResNet-1D inference, one seed, one spectrum at a time", value=5.88, unit="ms per spectrum", note="2 CPU threads"),
 dict(item="ResNet-1D parameters", value=1352589, unit="count", note="TUM network"),
 dict(item="CNLS, three candidates, network start", value=0.438, unit="s per spectrum", note="one core, 60 random test spectra"),
 dict(item="CNLS, all 10,130 spectra, three candidates", value=34.9, unit="min", note="two cores, earlier run"),
 dict(item="ResNet-1D training, one seed, 60,000 simulated spectra", value=8.5, unit="min", note="two cores, earlier run")]).to_csv("TUM_compute_cost.csv", index=False); print("ok")

# %% [python] Trial Bayesian NUTS + WAIC evaluation on three test spectra to measure time
import os, sys, time, pickle, numpy as np, pandas as pd
os.environ["XLA_FLAGS"]="--xla_force_host_platform_device_count=1"
import jax, jax.numpy as jnp, numpyro, numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
from numpyro.infer.util import log_likelihood
jax.config.update("jax_enable_x64", True)
W = "."; C = W + "/.cache/opendata/"; sys.path.insert(0, W)
import bat
df = pickle.load(open(C+"tum_records.pkl","rb")); FT = pickle.load(open(C+"tum_fits.pkl","rb"))
ev = np.load(C+"tum_eval.npz", allow_pickle=True); Q = ev["Q"]; thr10=float(ev["thr10"])
tr = np.load(C+"tum_train.npz", allow_pickle=True); LO, HI = tr["LO"], tr["HI"]

def zj(k, v, w):
    nm = bat.names(k); p = {x: (v[j] if bat.LIN[k, j] else 10.0**v[j]) for j, x in enumerate(nm)}
    jw = 1j*w; z = jw*p["L0"] + p["R0"]
    for a in range(bat.NARC[k]):
        R, Qe, n = p[f"R{a+1}"], p[f"Q{a+1}"], p[f"n{a+1}"]
        z = z + R/(1 + R*Qe*jnp.exp(n*jnp.log(jw)))
    s = jnp.sqrt(jw*p["Wt"]); Wz = p["Wr"]/(s*jnp.tanh(s))
    return z + 1/(1/Wz + jw*p["C2"])

def model(k, w, zr, zi, az, x0, lo, hi):
    npk = bat.NP[k]; vs=[]
    for j in range(npk):
        if bat.LIN[k, j]:
            vs.append(numpyro.sample(f"p{j}", dist.TruncatedNormal(x0[j], 0.1, low=lo[j], high=hi[j])))
        else:
            vs.append(numpyro.sample(f"p{j}", dist.Normal(x0[j], 0.5)))
    sig = numpyro.sample("sig", dist.HalfNormal(0.05))
    z = zj(k, vs, w)
    numpyro.sample("obs_r", dist.Normal(z.real/az, sig), obs=zr/az)
    numpyro.sample("obs_i", dist.Normal(z.imag/az, sig), obs=zi/az)

def waic(ll):  # ll: (S, N)
    lppd = jax.scipy.special.logsumexp(ll, 0) - np.log(ll.shape[0]); pw = ll.var(0)
    return float(-2*(lppd.sum() - pw.sum())), float(pw.sum())

def bayes_one(i, k, warm=500, samp=500, seed=0):
    f = df.f.iat[i]; z = df.Z.iat[i]; w = 2*np.pi*np.asarray(f)
    x0 = np.asarray(FT[i][1][k], float); lo, hi = LO[k][:bat.NP[k]], HI[k][:bat.NP[k]]
    args = (k, w, z.real, z.imag, np.abs(z), x0, lo, hi)
    mc = MCMC(NUTS(model, target_accept_prob=0.9), num_warmup=warm, num_samples=samp, progress_bar=False)
    mc.run(jax.random.PRNGKey(seed), *args)
    ll = log_likelihood(model, mc.get_samples(), *args)
    L = np.concatenate([np.asarray(ll["obs_r"]), np.asarray(ll["obs_i"])], 1)
    wa, pw = waic(L); div = int(mc.get_extra_fields()["diverging"].sum())
    return wa, pw, div

te = np.where((df.set=="test").values)[0]; rng = np.random.default_rng(42); sub = rng.choice(te, 200, replace=False)
t0=time.time(); out=[]
for i in sub[:3]:
    for k in range(3):
        t1=time.time(); out.append((i,k)+bayes_one(i,k)+(time.time()-t1,))
print(pd.DataFrame(out, columns=["i","k","waic","p_waic","div","sec"]).round(2).to_string(index=False)); print("labels", df.y.values[sub[:3]])

# %% [python] Write the Bayesian evaluation script and save the 200-spectrum subset
script = r'''
import os, sys, time, pickle, json, numpy as np
os.environ["XLA_FLAGS"]="--xla_force_host_platform_device_count=1"
import jax, jax.numpy as jnp, numpyro, numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
from numpyro.infer.util import log_likelihood
jax.config.update("jax_enable_x64", True)
W = "."; C = W + "/.cache/opendata/"; sys.path.insert(0, W)
import bat
part, nparts = int(sys.argv[1]), int(sys.argv[2])
df = pickle.load(open(C+"tum_records.pkl","rb")); FT = pickle.load(open(C+"tum_fits.pkl","rb"))
tr = np.load(C+"tum_train.npz", allow_pickle=True); LO, HI = tr["LO"], tr["HI"]
sub = np.load(C+"bayes_subset.npy")[part::nparts]
def zj(k, v, w):
    nm = bat.names(k); p = {x: (v[j] if bat.LIN[k, j] else 10.0**v[j]) for j, x in enumerate(nm)}
    jw = 1j*w; z = jw*p["L0"] + p["R0"]
    for a in range(bat.NARC[k]):
        R, Qe, n = p[f"R{a+1}"], p[f"Q{a+1}"], p[f"n{a+1}"]
        z = z + R/(1 + R*Qe*jnp.exp(n*jnp.log(jw)))
    s = jnp.sqrt(jw*p["Wt"]); Wz = p["Wr"]/(s*jnp.tanh(s))
    return z + 1/(1/Wz + jw*p["C2"])
def model(k, w, zr, zi, az, x0, lo, hi):
    vs=[]
    for j in range(bat.NP[k]):
        if bat.LIN[k, j]: vs.append(numpyro.sample(f"p{j}", dist.TruncatedNormal(x0[j], 0.1, low=lo[j], high=hi[j])))
        else: vs.append(numpyro.sample(f"p{j}", dist.Normal(x0[j], 0.5)))
    sig = numpyro.sample("sig", dist.HalfNormal(0.05)); z = zj(k, vs, w)
    numpyro.sample("obs_r", dist.Normal(z.real/az, sig), obs=zr/az)
    numpyro.sample("obs_i", dist.Normal(z.imag/az, sig), obs=zi/az)
out = open(C+f"bayes_waic_part{part}.jsonl","a")
done = set()
try:
    for l in open(C+f"bayes_waic_part{part}.jsonl"): done.add(json.loads(l)["i"])
except Exception: pass
for i in sub:
    if int(i) in done: continue
    f = df.f.iat[i]; z = df.Z.iat[i]; w = 2*np.pi*np.asarray(f); rec={"i":int(i)}
    for k in range(3):
        t1=time.time(); x0=np.asarray(FT[i][1][k], float); lo,hi=LO[k][:bat.NP[k]],HI[k][:bat.NP[k]]
        args=(k, w, z.real, z.imag, np.abs(z), x0, lo, hi)
        mc = MCMC(NUTS(model, target_accept_prob=0.9), num_warmup=500, num_samples=500, progress_bar=False)
        mc.run(jax.random.PRNGKey(int(i)*3+k), *args)
        ll = log_likelihood(model, mc.get_samples(), *args)
        L = np.concatenate([np.asarray(ll["obs_r"]), np.asarray(ll["obs_i"])], 1)
        lppd = jax.scipy.special.logsumexp(L,0)-np.log(L.shape[0]); pw = L.var(0)
        rec[f"waic{k}"]=float(-2*(lppd.sum()-pw.sum())); rec[f"pwaic{k}"]=float(pw.sum())
        rec[f"div{k}"]=int(mc.get_extra_fields()["diverging"].sum()); rec[f"sec{k}"]=time.time()-t1
    out.write(json.dumps(rec)+"\n"); out.flush()
'''
open(W+"/.cache/bayes_waic.py","w").write(script)
np.save(C+"bayes_subset.npy", sub); print(len(sub), np.bincount(df.y.values[sub]))

# ======================================================================
# NEW KERNEL: A separate Bash from here: the variables above aren't in it.
# ======================================================================

# %% [bash] Run Bayesian NUTS + WAIC on 200 test spectra in two parallel processes
# cd .cache
# python -I bayes_waic.py 0 2 > bayes0.log 2>&1 &
# python -I bayes_waic.py 1 2 > bayes1.log 2>&1 &
# wait
# wc -l opendata/bayes_waic_part*.jsonl; tail -3 bayes0.log bayes1.log

# %% [python] Interim comparison of WAIC choice against the fused system on finished spectra
import json, glob
def load_b():
    R=[json.loads(l) for f in sorted(glob.glob(C+"bayes_waic_part*.jsonl")) for l in open(f)]
    return pd.DataFrame(R).drop_duplicates("i").set_index("i")
B=load_b(); ii=B.index.values
Wm=B[["waic0","waic1","waic2"]].values; pick_w=Wm.argmin(1); pick_w12=Wm[:,:2].argmin(1)
yy=df.y.values[ii]; pr=pe_ = np.load(C+"tum_pred_ens.npz")["p"]
print(len(B), "WAIC agreement", (pick_w==yy).mean().round(3), "1v2 only", (pick_w12==yy).mean().round(3), "3arc share", (pick_w==2).mean().round(3))
print("fused", (Q[ii].argmax(1)==yy).mean().round(3), "ResNet", (pr[ii].argmax(1)==yy).mean().round(3), "BIC", (ev["Bm"][ii].argmin(1)==yy).mean().round(3))
print("divergences per fit, median", np.median(B[["div0","div1","div2"]].values), "sec per spectrum", B[["sec0","sec1","sec2"]].sum(1).median().round(1))

# ======================================================================
# NEW KERNEL: A separate Bash from here: the variables above aren't in it.
# ======================================================================

# %% [bash] Resume the Bayesian run for the 20 remaining spectra
# cd .cache
# python -I bayes_waic.py 0 2 > bayes0b.log 2>&1; echo exit $?
# wc -l opendata/bayes_waic_part*.jsonl

# ======================================================================
# NEW KERNEL: A separate Python from here: the variables above aren't in it.
# ======================================================================

# %% [python] Compare WAIC-based selection with the fused system on the 200 test spectra
import numpy as np, pandas as pd, pickle, json, glob
W = "."; C = W + "/.cache/opendata/"
df = pickle.load(open(C+"tum_records.pkl","rb")); ev = np.load(C+"tum_eval.npz", allow_pickle=True); Q=ev["Q"]; thr10=float(ev["thr10"])
pr = np.load(C+"tum_pred_ens.npz")["p"]
R=[json.loads(l) for f in sorted(glob.glob(C+"bayes_waic_part*.jsonl")) for l in open(f)]
B=pd.DataFrame(R).drop_duplicates("i").set_index("i"); ii=B.index.values; yy=df.y.values[ii]; cells=df.Cell.values[ii]
Wm=B[["waic0","waic1","waic2"]].values; pw=Wm.argmin(1); pw12=Wm[:,:2].argmin(1)
pF=Q[ii].argmax(1); pR=pr[ii].argmax(1); pB=ev["Bm"][ii].argmin(1); pB12=ev["Bm"][ii][:,:2].argmin(1)
ansF = Q[ii].max(1)>=thr10
rng=np.random.default_rng(0); uc=np.unique(cells)
def ci(ok):
    bs=[]
    for b in range(2000):
        s=np.concatenate([np.where(cells==c)[0] for c in rng.choice(uc,len(uc))]); bs.append(ok[s].mean())
    return np.percentile(bs,[2.5,97.5])
rows=[]
for name,p in [("Bayesian NUTS + WAIC (AutoEIS evaluation stage)",pw),("Bayesian WAIC, 1 vs 2 arcs only",pw12),("CNLS + BIC",pB),("CNLS + BIC, 1 vs 2 arcs only",pB12),("ResNet-1D",pR),("Fused (ours)",pF)]:
    ok=(p==yy); lo,hi=ci(ok); rows.append(dict(method=name, n=len(ii), agreement=ok.mean(), ci_low=lo, ci_high=hi, three_arc_share=(p==2).mean()))
rows.append(dict(method="Fused (ours), answered at 10% guaranteed risk", n=int(ansF.sum()), agreement=(pF[ansF]==yy[ansF]).mean(), answered=ansF.mean()))
sec = B[["sec0","sec1","sec2"]].sum(axis=1)
T=pd.DataFrame(rows); print(T.round(3).to_string(index=False))
print("labels 1arc/2arc", np.bincount(yy)); print(pd.crosstab(yy, pw))
print("Bayesian s per spectrum (3 candidates, 1 core): median", sec.median().round(1), "IQR", np.percentile(sec,[25,75]).round(1))
print("fits with any divergent transition", (B[["div0","div1","div2"]].values>0).mean().round(3))
print("median WAIC(2arc)-WAIC(3arc)", np.median(Wm[:,1]-Wm[:,2]).round(1), "| median p_waic", B[["pwaic0","pwaic1","pwaic2"]].median().round(1).to_dict())
print("cells", dict(zip(*np.unique(cells, return_counts=True))))
T.to_csv("TUM_vs_Bayesian_WAIC.csv", index=False)

# %% [python] Compare abstention scores on TUM test cells by AURC and guaranteed-risk coverage
import numpy as np, pandas as pd, pickle, json, glob, sys
from scipy.stats import beta
W = "."; C = W + "/.cache/opendata/"; sys.path.insert(0, W)
df = pickle.load(open(C+"tum_records.pkl","rb")); ev = np.load(C+"tum_eval.npz", allow_pickle=True); Q=ev["Q"]; Bm=ev["Bm"]
y=df.y.values; cal=(df.set=="cal").values; te=(df.set=="test").values
P=[np.load(C+f"tum_pred_{s}.npz")["p"] for s in (1,2,3)]; Pm=np.mean(P,0)
def sgr(c, e, r, delta=0.05):
    o=np.argsort(-c); c,e=c[o],e[o]; m=len(c); k=int(np.ceil(np.log2(m))); d=delta/k; lo,hi=0,m-1; best=None
    while lo<=hi:
        mid=(lo+hi)//2; n=mid+1; ne=int(e[:n].sum()); ub=1.0 if ne==n else beta.ppf(1-d,ne+1,n-ne)
        if ub<r: best=c[mid]; lo=mid+1
        else: hi=mid-1
    return best
def aurc(c,e):
    o=np.argsort(-c); e=e[o]; return np.mean(np.cumsum(e)/np.arange(1,len(e)+1))
ent=lambda p: -(p*np.log(p+1e-12)).sum(1)
mi = ent(Pm) - np.mean([ent(p) for p in P],0)   # ensemble mutual information
sb=np.sort(Bm,1); bicgap=sb[:,1]-sb[:,0]
predR=Pm.argmax(1); predB=Bm.argmin(1); predF=Q.argmax(1)
scores = {"ResNet softmax (max prob.)":(Pm.max(1),predR), "ResNet ensemble disagreement (−MI)":(-mi,predR),
          "ResNet softmax entropy (−H)":(-ent(Pm),predR), "CNLS+BIC gap to runner-up":(bicgap,predB), "Fused (ours)":(Q.max(1),predF)}
rows=[]
for name,(c,p) in scores.items():
    e=(p!=y)
    row=dict(score=name, test_agreement=1-e[te].mean(), AURC=aurc(c[te],e[te]))
    for r in (0.05,0.10):
        t=sgr(c[cal],e[cal],r)
        a=c[te]>=t if t is not None else np.zeros(te.sum(),bool)
        row[f"answered_{int(r*100)}"]=a.mean(); row[f"error_{int(r*100)}"]=e[te][a].mean() if a.any() else np.nan
    rows.append(row)
# naive fixed threshold without guarantee
for th in (0.8,0.9):
    a=Q[te].max(1)>=th; rows.append(dict(score=f"Fused, fixed threshold {th} (no guarantee)", answered_10=a.mean(), error_10=(predF[te]!=y[te])[a].mean()))
    a=Pm[te].max(1)>=th; rows.append(dict(score=f"ResNet, fixed threshold {th} (no guarantee)", answered_10=a.mean(), error_10=(predR[te]!=y[te])[a].mean()))
A=pd.DataFrame(rows); print(A.round(3).to_string(index=False)); A.to_csv("TUM_abstention_baselines.csv", index=False)

# %% [python] Select the abstention score on tuning cells and check it on test cells
tu=(df.set=="tune").values
from scipy.stats import rankdata
def comb(mask_fit):
    pass
cand = {"ResNet max prob": (Pm.max(1), predR), "ResNet −MI": (-mi, predR), "Fused max prob": (Q.max(1), predF),
        "Fused pred, −MI score": (-mi, predF),
        "Fused pred, Q·exp(−MI/s)": None}
# fused prediction with confidence = Q_max * exp(-MI/s); s tuned on tune cells by AURC
best=None
for s_ in [0.005,0.01,0.02,0.05,0.1,0.2,0.5]:
    c = Q.max(1)*np.exp(-mi/s_); a=aurc(c[tu], (predF!=y)[tu])
    if best is None or a<best[1]: best=(s_,a)
print("tuned s", best)
cand["Fused pred, Q·exp(−MI/s)"] = (Q.max(1)*np.exp(-mi/best[0]), predF)
rows=[]
for name,(c,p) in cand.items():
    e=(p!=y); row=dict(score=name, AURC_tune=aurc(c[tu],e[tu]), AURC_cal=aurc(c[cal],e[cal]), AURC_test=aurc(c[te],e[te]), test_agreement=1-e[te].mean())
    for r in (0.05,0.10):
        t=sgr(c[cal],e[cal],r); a=c[te]>=t if t is not None else np.zeros(te.sum(),bool)
        row[f"answered_{int(r*100)}"]=a.mean(); row[f"error_{int(r*100)}"]=e[te][a].mean() if a.any() else np.nan
    rows.append(row)
S=pd.DataFrame(rows); print(S.round(3).to_string(index=False))

# %% [python] Fit regularised DRT and tune a peak-count rule on 600 tuning-cell spectra
import time
from scipy.optimize import nnls
from scipy.signal import find_peaks
def drt(f, Z, lam, ntau=60, ext=1.0):
    w=2*np.pi*np.asarray(f); tmin=np.log10(1/(2*np.pi*f.max()))-ext; tmax=np.log10(1/(2*np.pi*f.min()))+ext
    lt=np.linspace(tmin,tmax,ntau); tau=10**lt; d=np.log(10)*(lt[1]-lt[0])
    K=1/(1+1j*w[:,None]*tau[None,:])*d
    az=np.abs(Z)[:,None]
    # columns: R0, L (as +/-: L>=0 only), g_j, 1/C series
    Acols=np.hstack([np.ones((len(w),1)), 1j*w[:,None], K, -1j/w[:,None]])
    A=np.vstack([(Acols/az).real, (Acols/az).imag]); b=np.r_[(Z/az[:,0]).real,(Z/az[:,0]).imag]
    D=np.zeros((ntau-2, Acols.shape[1]))
    for j in range(ntau-2): D[j,2+j:2+j+3]=[1,-2,1]
    sc=np.abs(Z).mean()
    A2=np.vstack([A, np.sqrt(lam)*D/sc]); b2=np.r_[b, np.zeros(ntau-2)]
    x,_=nnls(A2,b2,maxiter=2000); return lt, x[2:2+ntau]
def npeaks(lt, g, f, prom, cut):
    lo=np.log10(1/(2*np.pi*f.max())); hi=np.log10(1/(2*np.pi*f.min()))-cut
    pk,_=find_peaks(np.r_[0,g,0], prominence=prom*g.max()); pk=pk-1
    return int(np.sum((lt[pk]>=lo)&(lt[pk]<=hi)))
t0=time.time()
tu_i=np.where(tu)[0]; rng=np.random.default_rng(0); tsub=rng.choice(tu_i, 600, replace=False)
G={}
for lam in [1e-3,1e-2,1e-1,1.0]:
    G[lam]=[drt(df.f.iat[i], df.Z.iat[i], lam) for i in tsub]
print("DRT time per spectrum", round((time.time()-t0)/(4*len(tsub)),4),"s")
best=None
for lam,gs in G.items():
    for prom in [0.02,0.05,0.1,0.2,0.3]:
        for cut in [0,0.5,1.0,1.5]:
            n=np.array([npeaks(lt,g,df.f.iat[i],prom,cut) for (lt,g),i in zip(gs,tsub)])
            pred=np.clip(n,1,3)-1; acc=(pred==y[tsub]).mean()
            if best is None or acc>best[0]: best=(acc,lam,prom,cut, np.bincount(np.clip(n,0,4),minlength=5))
print("best on tuning cells: agreement, lambda, prominence, cut, peak-count histogram", best)

# %% [python] Evaluate the tuned DRT peak-count rule on the six test cells
_,lam,prom,cut,_=best
te_i=np.where(te)[0]; t0=time.time()
nte=np.array([npeaks(*drt(df.f.iat[i], df.Z.iat[i], lam), df.f.iat[i], prom, cut) for i in te_i]); dt=(time.time()-t0)/len(te_i)
pD=np.clip(nte,1,3)-1; okD=(pD==y[te_i])
cells_te=df.Cell.values[te_i]; uc=np.unique(cells_te); rng=np.random.default_rng(0)
def cib(ok):
    bs=[ok[np.concatenate([np.where(cells_te==c)[0] for c in rng.choice(uc,len(uc))])].mean() for _ in range(2000)]; return np.percentile(bs,[2.5,97.5])
print("DRT peak count on test cells: agreement", okD.mean().round(3), cib(okD).round(3), "| 3-arc share", (pD==2).mean().round(3), "| s/spectrum", round(dt,4))
print(pd.crosstab(y[te_i], pD))
print("per temperature:", {T: okD[df.Temp.values[te_i]==T].mean().round(3) for T in (10,25,40)})
print("fused per temperature:", {T: (predF[te_i]==y[te_i])[df.Temp.values[te_i]==T].mean().round(3) for T in (10,25,40)})
np.save(C+"drt_pred_test.npy", np.c_[te_i, nte])

# %% [python] Train classical classifiers on the simulated library and test them on measured cells
tr=np.load(C+"tum_train.npz", allow_pickle=True); Xs=tr["Xs"].reshape(len(tr["Xs"]),-1); ys=tr["ys"]; Xr=tr["Xr"].reshape(len(tr["Xr"]),-1)
try:
    import xgboost; print("xgboost", xgboost.__version__)
except Exception as e: print("no xgboost")
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
models={"Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)),
        "Random forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=2, random_state=0),
        "Gradient boosting (HistGB)": HistGradientBoostingClassifier(max_iter=400, learning_rate=0.1, random_state=0)}
res=[]
for name,m in models.items():
    t0=time.time(); m.fit(Xs, ys); tt=time.time()-t0
    p=m.predict(Xr); ok=(p[te_i]==y[te_i]); okt=(p[tu]==y[tu]).mean()
    lo,hi=cib(ok); res.append(dict(method=name, agreement_tune=okt, agreement_test=ok.mean(), ci_low=lo, ci_high=hi, three_arc_share=(p[te_i]==2).mean(), train_min=tt/60))
    print(name, round(okt,3), round(ok.mean(),3), round(tt/60,1),"min")
okD_t=None
Cl=pd.DataFrame(res); print(Cl.round(3).to_string(index=False))

# %% [python] Fuse gradient-boosting probabilities with BIC and evaluate abstention on test cells
hgb = models["Gradient boosting (HistGB)"]; Ph = hgb.predict_proba(Xr)
# extra uncertainty: 5 HistGB with different seeds and 80% subsamples -> ensemble disagreement
Ens=[]
for s_ in range(5):
    r_=np.random.default_rng(s_); idx=r_.choice(len(ys), int(0.8*len(ys)), replace=False)
    m=HistGradientBoostingClassifier(max_iter=400, learning_rate=0.1, random_state=s_).fit(Xs[idx], ys[idx]); Ens.append(m.predict_proba(Xr))
PhE=np.mean(Ens,0); miH = ent(PhE) - np.mean([ent(p) for p in Ens],0)
def fuse(p, a, T):
    d = Bm - Bm.min(1, keepdims=True); lq = a*np.log(p+1e-12) - d/(2*T); lq -= lq.max(1, keepdims=True); q=np.exp(lq); return q/q.sum(1,keepdims=True)
best=None
for a in [0.25,0.5,1,2]:
    for T in [10,30,100,300,1e3,1e4,1e5]:
        q=fuse(PhE,a,T); ll=-np.log(q[tu, y[tu]]+1e-12).mean()
        if best is None or ll<best[0]: best=(ll,a,T)
print("HistGB fusion tuned on tuning cells: logloss, a, T =", best)
QH = fuse(PhE, best[1], best[2]); pFH=QH.argmax(1)
rows=[]
for name,(c,p) in {"HistGB ensemble max prob":(PhE.max(1),PhE.argmax(1)), "HistGB ensemble −MI":(-miH,PhE.argmax(1)),
                   "Fused HistGB+BIC max prob":(QH.max(1),pFH), "ResNet −MI (best ResNet score)":(-mi,predR), "Fused ResNet+BIC (paper)":(Q.max(1),predF)}.items():
    e=(p!=y); okk=~e[te_i]; lo,hi=cib(okk)
    row=dict(system=name, agreement_tune=1-e[tu].mean(), agreement_test=okk.mean(), ci_low=lo, ci_high=hi, AURC_test=aurc(c[te],e[te]))
    for r in (0.02,0.05,0.10):
        t=sgr(c[cal],e[cal],r); a_=c[te]>=t if t is not None else np.zeros(te.sum(),bool)
        row[f"answered_{int(r*100)}"]=a_.mean(); row[f"error_{int(r*100)}"]=e[te][a_].mean() if a_.any() else np.nan
    rows.append(row)
H=pd.DataFrame(rows); print(H.round(3).to_string(index=False))

# %% [python] Apply AutoEIS-style plausibility filters to the WAIC ranking and save all baseline tables
import bat
FT = pickle.load(open(C+"tum_fits.pkl","rb")); LO,HI=tr["LO"],tr["HI"]
R_=[json.loads(l) for f in sorted(glob.glob(C+"bayes_waic_part*.jsonl")) for l in open(f)]
Bw=pd.DataFrame(R_).drop_duplicates("i").set_index("i"); ii=Bw.index.values; yy=y[ii]
def plausible(i,k):
    v=np.asarray(FT[i][1][k],float); npk=bat.NP[k]; lo,hi=LO[k][:npk],HI[k][:npk]
    if np.any(np.minimum(v-lo, hi-v) < 0.01*(hi-lo)): return False          # parameter at a bound
    arcs=[v[2+3*a:5+3*a] for a in range(bat.NARC[k])]
    R=np.array([10**a_[0] for a_ in arcs]); lt=np.array([(a_[0]+a_[1])/a_[2] for a_ in arcs]); n=np.array([a_[2] for a_ in arcs])
    if np.any(R < 0.01*R.sum()): return False                                 # negligible arc
    if np.any(n < 0.4): return False                                          # not an arc
    if len(lt)>1 and np.min(np.diff(np.sort(lt))) < 0.3: return False         # overlapping time constants
    return True
Pl=np.array([[plausible(i,k) for k in range(3)] for i in ii])
Wm=Bw[["waic0","waic1","waic2"]].values.copy(); Wf=np.where(Pl, Wm, np.inf); pwf=Wf.argmin(1)
print("plausible share per candidate", Pl.mean(0).round(3), "| no plausible candidate", (~Pl.any(1)).mean().round(3))
okf=(pwf==yy); print("WAIC + plausibility filter: agreement", okf.mean().round(3), "3-arc share", (pwf==2).mean().round(3))
cells_s=df.Cell.values[ii]; ucs=np.unique(cells_s); rng=np.random.default_rng(0)
bs=[okf[np.concatenate([np.where(cells_s==c)[0] for c in rng.choice(ucs,len(ucs))])].mean() for _ in range(2000)]; print("CI", np.percentile(bs,[2.5,97.5]).round(3))
# same 200 spectra, the new baselines
pH=PhE.argmax(1); print("on these 200: HistGB ens", (pH[ii]==yy).mean().round(3), "DRT", None)
# save everything
H.to_csv("TUM_learner_and_abstention_comparison.csv", index=False)
Cl.to_csv("TUM_classical_classifiers.csv", index=False)
pd.DataFrame([dict(method="DRT peak count (lambda, prominence, cut tuned on 600 tuning spectra)", lam=lam, prominence=prom, cut_decades=cut, agreement_tune=best_drt if (best_drt:=None) else None, agreement_test=okD.mean(), ci_low=cib(okD)[0], ci_high=cib(okD)[1], three_arc_share=(pD==2).mean())]).to_csv("TUM_DRT_baseline.csv", index=False)
pd.DataFrame([dict(method="Bayesian WAIC + plausibility filter", n=len(ii), agreement=okf.mean(), ci_low=np.percentile(bs,2.5), ci_high=np.percentile(bs,97.5), three_arc_share=(pwf==2).mean(), no_plausible=(~Pl.any(1)).mean())]).to_csv("TUM_WAIC_plausibility.csv", index=False)

# ======================================================================
# NEW KERNEL: A separate Python from here: the variables above aren't in it.
# ======================================================================

# %% [python] Retrain the five gradient-boosting models and save their probabilities
import numpy as np, pandas as pd, pickle, json, glob, sys, time
from scipy.stats import beta
from sklearn.ensemble import HistGradientBoostingClassifier
W = "."; C = W + "/.cache/opendata/"; sys.path.insert(0, W)
df = pickle.load(open(C+"tum_records.pkl","rb")); ev = np.load(C+"tum_eval.npz", allow_pickle=True); Q=ev["Q"]; Bm=ev["Bm"]
y=df.y.values; cal=(df.set=="cal").values; te=(df.set=="test").values; tu=(df.set=="tune").values
tr=np.load(C+"tum_train.npz", allow_pickle=True); Xs=tr["Xs"].reshape(len(tr["Xs"]),-1); ys=tr["ys"]; Xr=tr["Xr"].reshape(len(tr["Xr"]),-1)
t0=time.time(); Ens=[]
for s_ in range(5):
    r_=np.random.default_rng(s_); idx=r_.choice(len(ys), int(0.8*len(ys)), replace=False)
    Ens.append(HistGradientBoostingClassifier(max_iter=400, learning_rate=0.1, random_state=s_).fit(Xs[idx], ys[idx]).predict_proba(Xr))
print("5 boosting models trained in", round((time.time()-t0)/60,1), "min")
Ens=np.array(Ens); np.save(C+"tum_hgb_ens_proba.npy", Ens)
PhE=Ens.mean(0); print("tune/test agreement", (PhE[tu].argmax(1)==y[tu]).mean().round(3), (PhE[te].argmax(1)==y[te]).mean().round(3))

# %% [python] Choose learner and fusion on tuning cells by risk–coverage area
import numpy as np, pandas as pd, pickle, sys
from scipy.stats import beta
W = "."; C = W + "/.cache/opendata/"
df = pickle.load(open(C+"tum_records.pkl","rb")); ev = np.load(C+"tum_eval.npz", allow_pickle=True); Q=ev["Q"]; Bm=ev["Bm"]
y=df.y.values; cal=(df.set=="cal").values; te=(df.set=="test").values; tu=(df.set=="tune").values
Ens=np.load(C+"tum_hgb_ens_proba.npy"); PhE=Ens.mean(0)
Pr=np.mean([np.load(C+f"tum_pred_{s}.npz")["p"] for s in (1,2,3)],0)
ent=lambda p: -(p*np.log(p+1e-12)).sum(1)
def sgr(c, e, r, delta=0.05):
    o=np.argsort(-c); c,e=c[o],e[o]; m=len(c); k=int(np.ceil(np.log2(m))); d=delta/k; lo,hi=0,m-1; best=None
    while lo<=hi:
        mid=(lo+hi)//2; n=mid+1; ne=int(e[:n].sum()); ub=1.0 if ne==n else beta.ppf(1-d,ne+1,n-ne)
        if ub<r: best=c[mid]; lo=mid+1
        else: hi=mid-1
    return best
def aurc(c,e): o=np.argsort(-c); e=e[o]; return np.mean(np.cumsum(e)/np.arange(1,len(e)+1))
def fuse(p,a,T):
    d=Bm-Bm.min(1,keepdims=True); lq=a*np.log(p+1e-12)-d/(2*T); lq-=lq.max(1,keepdims=True); q=np.exp(lq); return q/q.sum(1,keepdims=True)
best=None
for a in [0.25,0.5,1,2]:
    for T in [10,30,100,300,1e3,1e4,1e5]:
        q=fuse(PhE,a,T); ll=-np.log(q[tu,y[tu]]+1e-12).mean()
        if best is None or ll<best[0]: best=(ll,a,T)
QH=fuse(PhE,best[1],best[2])
cands={"Boosting ensemble":PhE, "Boosting + BIC fusion":QH, "ResNet ensemble":Pr, "ResNet + BIC fusion":Q}
sel=pd.DataFrame([dict(system=k, agreement_tune=(v[tu].argmax(1)==y[tu]).mean(), AURC_tune=aurc(v[tu].max(1),(v[tu].argmax(1)!=y[tu]))) for k,v in cands.items()])
print("fusion weights for boosting (tuned):", best[1:]); print(sel.round(4).to_string(index=False))
chosen = sel.sort_values(["AURC_tune"]).system.iloc[0]; print("chosen on tuning cells by AURC:", chosen)
pickle.dump(dict(cands=cands, chosen=chosen, fusion_ab=best[1:]), open(C+"tum_selected.pkl","wb"))
sel.to_csv("TUM_learner_selection_tuning.csv", index=False)

# %% [python] Evaluate the four candidate systems on test cells: agreement, guaranteed risk, conformal sets
te_i=np.where(te)[0]; cells=df.Cell.values; uc=np.unique(cells[te_i]); rng=np.random.default_rng(0)
boot_idx=[np.concatenate([te_i[cells[te_i]==c] for c in rng.choice(uc,len(uc))]) for _ in range(2000)]
def conformal(p, mondrian):
    s_cal=1-p[cal, y[cal]]; a=0.10
    if mondrian:
        th={k: np.quantile(s_cal[y[cal]==k], min(1,np.ceil((np.sum(y[cal]==k)+1)*(1-a))/np.sum(y[cal]==k)), method="higher") for k in range(3) if np.any(y[cal]==k)}
        th[2]=max(th.values())
        sets=np.stack([(1-p[te_i,k])<=th[k] for k in range(3)],1)
    else:
        m=cal.sum(); t=np.quantile(s_cal, np.ceil((m+1)*(1-a))/m, method="higher"); sets=(1-p[te_i])<=t
    cov=sets[np.arange(len(te_i)), y[te_i]]
    return cov.mean(), cov[y[te_i]==0].mean(), cov[y[te_i]==1].mean(), sets.sum(1).mean()
R=[]; Gr=[]
for name,p in cands.items():
    pred=p.argmax(1); e=(pred!=y); c=p.max(1)
    bs=[1-e[b].mean() for b in boot_idx]
    percell=[1-e[te_i][cells[te_i]==cc].mean() for cc in uc]
    o=np.argsort(-c[te]); q25=e[te][o][:len(o)//4].mean()
    row=dict(system=name, agreement=1-e[te].mean(), ci_low=np.percentile(bs,2.5), ci_high=np.percentile(bs,97.5), per_cell_min=min(percell), per_cell_max=max(percell),
             three_arc_share=(pred[te]==2).mean(), AURC=aurc(c[te],e[te]), error_top_quarter=q25)
    for r in (0.02,0.05,0.10,0.20):
        t=sgr(c[cal],e[cal],r); a_=c[te]>=t if t is not None else np.zeros(te.sum(),bool)
        n=a_.sum(); k=int(e[te][a_].sum())
        row[f"ans_{int(r*100)}"]=a_.mean(); row[f"err_{int(r*100)}"]=k/n if n else np.nan
        row[f"err_ub_{int(r*100)}"]=beta.ppf(0.95,k+1,n-k) if n and k<n else np.nan
        row[f"held_{int(r*100)}"]=(k/n<=r) if n else True
    for mond in (False,True):
        cv=conformal(p,mond); tag="mond" if mond else "std"
        row.update({f"cov_{tag}":cv[0], f"cov1_{tag}":cv[1], f"cov2_{tag}":cv[2], f"size_{tag}":cv[3]})
    R.append(row)
E=pd.DataFrame(R); pd.set_option("display.width",250); print(E.round(3).T.to_string())
E.to_csv("TUM_selected_system_eval.csv", index=False)

# %% [python] Recompute class-conditional conformal sets, using the pooled threshold for the unlabelled class
def conformal2(p):
    s_cal=1-p[cal, y[cal]]; a=0.10; m=cal.sum(); t_all=np.quantile(s_cal, np.ceil((m+1)*(1-a))/m, method="higher")
    th={}
    for k in range(3):
        mk=np.sum(y[cal]==k)
        th[k]=np.quantile(s_cal[y[cal]==k], min(1,np.ceil((mk+1)*(1-a))/mk), method="higher") if mk else t_all
    sets=np.stack([(1-p[te_i,k])<=th[k] for k in range(3)],1); cov=sets[np.arange(len(te_i)), y[te_i]]
    return cov.mean(), cov[y[te_i]==0].mean(), cov[y[te_i]==1].mean(), sets.sum(1).mean()
for name,p in cands.items():
    cv=conformal2(p); E.loc[E.system==name, ["cov_mond","cov1_mond","cov2_mond","size_mond"]]=cv; print(name, np.round(cv,3))
E.to_csv("TUM_selected_system_eval.csv", index=False)

# %% [python] Break down the selected system by temperature and SoC, and redo the calibration-size study
pB=PhE.argmax(1); cB=PhE.max(1); eB=(pB!=y); pF=Q.argmax(1); eF=(pF!=y)
t5=sgr(cB[cal],eB[cal],0.05); aB=cB>=t5
rows=[]
for g,col in (("Temp","Temp"),("SoC","SoC")):
    for v in sorted(df[col][te].unique()):
        m=te&(df[col].values==v)
        bs=[]
        for b in boot_idx[:1000]:
            bb=b[df[col].values[b]==v]; bs.append(1-eB[bb].mean() if len(bb) else np.nan)
        rows.append(dict(group=g, value=v, n=m.sum(), share_1arc=(y[m]==0).mean(), agreement_boosting=1-eB[m].mean(), ci_low=np.nanpercentile(bs,2.5), ci_high=np.nanpercentile(bs,97.5),
                         answered_5pct=aB[m].mean(), error_answered_5pct=eB[m&aB].mean() if (m&aB).any() else np.nan, agreement_resnet_fused=1-eF[m].mean()))
PS=pd.DataFrame(rows); print(PS.round(3).to_string(index=False)); PS.to_csv("TUM_per_SoC_temp_selected.csv", index=False)
# calibration size, boosting
ci_=np.where(cal)[0]; rr=np.random.default_rng(1); rows=[]
for n in [100,250,500,1000,2476]:
    for r in (0.05,0.10):
        Rr=[]
        for b in range(1 if n==len(ci_) else 300):
            s=ci_ if n==len(ci_) else rr.choice(ci_,n,replace=False); t=sgr(cB[s],eB[s],r)
            if t is None: Rr.append((0,0,np.nan)); continue
            a_=cB[te]>=t; Rr.append((1,a_.mean(),eB[te][a_].mean()))
        Rr=np.array(Rr); ok=Rr[:,0]==1
        rows.append(dict(cal_spectra=n, risk=r, share_certified=ok.mean(), answered_median=np.median(Rr[ok,1]) if ok.any() else 0, test_error_median=np.nanmedian(Rr[ok,2]) if ok.any() else np.nan, share_violating=np.mean(Rr[ok,2]>r) if ok.any() else np.nan))
for cc in df.Cell[cal].unique():
    s=np.where(cal&(df.Cell.values==cc))[0]
    for r in (0.05,0.10):
        t=sgr(cB[s],eB[s],r); a_=cB[te]>=t if t is not None else np.zeros(te.sum(),bool)
        rows.append(dict(cal_spectra=len(s), risk=r, calib_cell=cc, share_certified=float(t is not None), answered_median=a_.mean(), test_error_median=eB[te][a_].mean() if a_.any() else np.nan))
CSB=pd.DataFrame(rows); print(CSB.round(3).to_string(index=False)); CSB.to_csv("TUM_calibration_size_selected.csv", index=False)

# %% [python] Redraw agreement versus state of charge for the selected and the deep-learning system
import os, sys
sys.path.insert(0, W); import bat
try:
    exec(open(os.environ["CS_PLUGINS"] + "/claude-science/skills/sci-core-figure-style/kernel.py", "rb").read())
except (KeyError, OSError):
    print("figure helpers not loaded")
    apply_figure_style = set_frame = panel_letter = goodness_arrow = check_figure = render_check = panel_crops = lambda *a, **k: {}
import matplotlib.pyplot as plt
apply_figure_style(sizes=(9, 8, 7))
S=PS[PS.group=="SoC"]
print("min/max boosting agreement by SoC:", S.loc[S.agreement_boosting.idxmin(),["value","agreement_boosting"]].tolist(), S.loc[S.agreement_boosting.idxmax(),["value","agreement_boosting"]].tolist())
# Shows: Agreement vs state of charge: line plot, SoC across, share up; boosting ensemble (95% cell-bootstrap band), ResNet+BIC fusion, and share answered by boosting at 5% guaranteed risk. Boosting lowest at SoC 70 (0.884), ResNet+BIC lowest at SoC 65 (0.643).
# Methods: TUM_agreement_vs_SoC.png
# 1. Six test cells (4,950 measured spectra); circuits chosen by the dataset's authors used as reference.
# 2. Boosting ensemble: five gradient-boosting classifiers trained on simulated spectra only, probabilities averaged; selected on tuning cells.
# 3. Agreement per SoC step of 5%; band = 95% percentile interval from 1,000 bootstrap resamples of whole test cells.
# 4. ResNet+BIC fusion line: the deep-learning system, same cells, for comparison.
# 5. Answered = share whose top boosting probability reaches the calibration-cell threshold for a guaranteed 5% risk (delta 0.05).
# Changed: boosting ensemble added as the selected system; answered share now at 5% risk for the boosting ensemble.
fig, ax = plt.subplots(figsize=(3.5, 2.6), layout="constrained")
ax.fill_between(S.value, S.ci_low, S.ci_high, color="#1f5fa8", alpha=0.18, lw=0)
ax.plot(S.value, S.agreement_boosting, "o-", color="#1f5fa8", ms=3, lw=1.3, label="boosting, agreement (95% CI)")
ax.plot(S.value, S.agreement_resnet_fused, "^-", color="#c0392b", ms=3, lw=1.0, label="ResNet + BIC, agreement")
ax.plot(S.value, S.answered_5pct, "s--", color="#6B6B6B", ms=3, lw=1.0, mfc="white", label="boosting, answered at 5% risk")
ax.set_xlabel("State of charge (%)"); ax.set_ylabel("Share of test spectra"); ax.set_ylim(0.55, 1.02); ax.set_xticks(range(0,101,20))
ax.grid(axis="y", lw=0.4, alpha=0.4); ax.margins(x=0.03)
fig.legend(loc="outside lower center", ncols=2, fontsize=7)
fig.savefig("TUM_agreement_vs_SoC.png"); check_figure(fig, "TUM_agreement_vs_SoC.png", final_width_in=3.5, min_pt=7); plt.close(fig)

# %% [python] Fit the SoC figure to one column and redraw Nyquist examples for the selected system
FT = pickle.load(open(C+"tum_fits.pkl","rb"))
# Shows: Agreement vs state of charge: line plot, SoC across, share up; boosting ensemble (95% cell-bootstrap band), ResNet+BIC fusion, and share answered by boosting at 5% guaranteed risk. Boosting lowest at SoC 70 (0.884), ResNet+BIC lowest at SoC 65 (0.643).
# Changed: legend in one column so the figure fits one journal column.
# Methods: TUM_agreement_vs_SoC.png
# 1. Six test cells (4,950 measured spectra); circuits chosen by the dataset's authors used as reference.
# 2. Boosting ensemble: five gradient-boosting classifiers trained on simulated spectra only, probabilities averaged; selected on tuning cells.
# 3. Agreement per SoC step of 5%; band = 95% percentile interval from 1,000 bootstrap resamples of whole test cells.
# 4. ResNet+BIC fusion line: the deep-learning system, same cells, for comparison.
# 5. Answered = share whose top boosting probability reaches the calibration-cell threshold for a guaranteed 5% risk (delta 0.05).
fig, ax = plt.subplots(figsize=(3.4, 3.0), layout="constrained")
ax.fill_between(S.value, S.ci_low, S.ci_high, color="#1f5fa8", alpha=0.18, lw=0)
ax.plot(S.value, S.agreement_boosting, "o-", color="#1f5fa8", ms=3, lw=1.3, label="boosting: agreement (95% CI)")
ax.plot(S.value, S.agreement_resnet_fused, "^-", color="#c0392b", ms=3, lw=1.0, label="ResNet + BIC: agreement")
ax.plot(S.value, S.answered_5pct, "s--", color="#6B6B6B", ms=3, lw=1.0, mfc="white", label="boosting: answered at 5% risk")
ax.set_xlabel("State of charge (%)"); ax.set_ylabel("Share of test spectra"); ax.set_ylim(0.55, 1.02); ax.set_xticks(range(0,101,20))
ax.grid(axis="y", lw=0.4, alpha=0.4); ax.margins(x=0.03)
fig.legend(loc="outside lower center", ncols=1, fontsize=7)
fig.savefig("TUM_agreement_vs_SoC.png"); check_figure(fig, "TUM_agreement_vs_SoC.png", final_width_in=3.5, min_pt=7); plt.close(fig)
idx=np.where(te)[0]
groups={"Answered, agrees": idx[aB[idx]&(pB[idx]==y[idx])], "Abstained": idx[~aB[idx]], "Answered, disagrees": idx[aB[idx]&(pB[idx]!=y[idx])]}
pick={}
for k,ii in groups.items():
    m=np.median(cB[ii]); pick[k]=ii[np.argmin(np.abs(cB[ii]-m))]; i=pick[k]
    print(k, "n =", len(ii), "| cell", df.Cell.iat[i], df.Temp.iat[i], "C SoC", df.SoC.iat[i], "| label", bat.CLASSES[y[i]], "pred", bat.CLASSES[pB[i]], "p", cB[i].round(3))
# Shows: Example measured test spectra: Nyquist plots (Re Z across, -Im Z up) for an answered-agreeing, an abstained and an answered-disagreeing spectrum of the boosting system, measured points with the chosen circuit's CNLS fit.
# Changed: examples now chosen for the selected boosting system at 5% guaranteed risk (were the ResNet+BIC system at 10%).
# Methods: TUM_nyquist_examples.png
# 1. Test cells only; boosting ensemble (five gradient-boosting classifiers on simulated spectra) gives circuit probabilities.
# 2. Answered when the top probability reaches the calibration-cell threshold for a guaranteed 5% risk (delta 0.05); else abstained.
# 3. Agreement = chosen circuit matches the circuit fitted by the dataset's authors.
# 4. Each panel shows the spectrum whose top probability is closest to its group's median.
# 5. Lines: chosen circuit (L0-R0-n(R||CPE)-(C2||open Warburg)) at its CNLS parameters on a dense grid within the measured range.
fig, axs = plt.subplots(1, 3, figsize=(7.08, 2.5), layout="constrained")
for ax,(k,i),L in zip(axs, pick.items(), "abc"):
    f=df.f.iat[i]; Z=df.Z.iat[i]; c=pB[i]; fd=np.logspace(np.log10(f.min()), np.log10(f.max()), 300)
    Zf=bat.zfrom(c, np.asarray(FT[i][1][c])[None], fd)[0]
    ax.plot(Z.real*1e3, -Z.imag*1e3, "o", ms=3.5, mfc="none", mec="#333333", label="measured")
    ax.plot(Zf.real*1e3, -Zf.imag*1e3, "-", color="#1f5fa8", lw=1.3, label=f"fit, {c+1} arc{'s' if c else ''}")
    ax.set_aspect("equal", adjustable="datalim"); ax.margins(0.06)
    ax.set_xlabel("Re Z (mΩ)"); ax.set_ylabel("−Im Z (mΩ)" if L=="a" else "")
    ax.set_title(f"{k}\nlabel {y[i]+1} arc{'s' if y[i] else ''}, top p = {cB[i]:.2f}", loc="left")
    ax.legend(loc="upper left", fontsize=7, handlelength=1.2); panel_letter(ax, L)
fig.savefig("TUM_nyquist_examples.png"); check_figure(fig, "TUM_nyquist_examples.png", final_width_in=7.2, min_pt=7); plt.close(fig)

# %% [python] Score the selected system on the WAIC subsample and time the boosting models
import json, glob, time
from sklearn.ensemble import HistGradientBoostingClassifier
sub=np.load(C+"bayes_subset.npy"); print("on WAIC subset (200): boosting", (pB[sub]==y[sub]).mean().round(3), "ResNet+BIC", (pF[sub]==y[sub]).mean().round(3))
tr=np.load(C+"tum_train.npz", allow_pickle=True); Xs=tr["Xs"].reshape(len(tr["Xs"]),-1); ys=tr["ys"]; Xr=tr["Xr"].reshape(len(tr["Xr"]),-1)
t0=time.time(); m=HistGradientBoostingClassifier(max_iter=400, learning_rate=0.1, random_state=0).fit(Xs[:48000], ys[:48000]); tt=time.time()-t0
t0=time.time(); m.predict_proba(Xr[:2000]); tb=(time.time()-t0)/2000
t0=time.time(); [m.predict_proba(Xr[i:i+1]) for i in range(50)]; t1=(time.time()-t0)/50
print("one boosting model: train", round(tt,1), "s; inference batched", round(tb*1e3,3), "ms, single", round(t1*1e3,2), "ms")
print("drt csv:", pd.read_csv("TUM_DRT_baseline.csv").round(3).to_dict("records"))

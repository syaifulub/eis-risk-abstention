# 01_simulated_benchmark: code as it was run, cell by cell (see README).
# Cells that raised an error are left out. 'NEW KERNEL' marks where variables were reset.


# %% [python] Simulate spectra from five circuits and check torch
import os, time, numpy as np, torch
torch.set_num_threads(2); print('torch',torch.__version__,'cpus',os.cpu_count())
W=os.environ['CS_WORKDIR']; os.makedirs(W+'/.cache/eisdl',exist_ok=True)
f=np.logspace(0,5,50); w=2*np.pi*f; jw=1j*w
NAMES=['R-C','R-(R||C)','R-(R||CPE)','Randles-Warburg','R-(R||C)-(R||C)']
PN=[['Rs','C'],['Rs','R','C'],['Rs','R','Q','n'],['Rs','Rct','Q','n','sigma'],['Rs','R1','C1','R2','C2']]
def lu(rng,a,b,N): return 10**rng.uniform(np.log10(a),np.log10(b),N)
def sample(k,N,rng):
    Rs=lu(rng,10,1e3,N)
    if k==0: return np.c_[Rs,lu(rng,1e-8,1e-4,N)]
    if k==1: return np.c_[Rs,lu(rng,1e2,1e5,N),lu(rng,1e-8,1e-4,N)]
    if k==2: return np.c_[Rs,lu(rng,1e2,1e5,N),lu(rng,1e-7,1e-4,N),rng.uniform(0.6,0.92,N)]
    if k==3: return np.c_[Rs,lu(rng,1e2,1e5,N),lu(rng,1e-7,1e-4,N),rng.uniform(0.75,1.0,N),lu(rng,1e2,1e4,N)]
    t1=lu(rng,3e-6,1e-3,N); t2=t1*lu(rng,20,1e3,N); R1=lu(rng,1e2,3e4,N); R2=R1*lu(rng,0.3,3,N)
    return np.c_[Rs,R1,t1/R1,R2,t2/R2]
def Z(k,p,w_=w):
    p=np.atleast_2d(p); jw_=1j*w_; c=lambda i:p[:,i:i+1]
    if k==0: return c(0)+1/(jw_*c(1))
    if k==1: return c(0)+1/(1/c(1)+jw_*c(2))
    if k==2: return c(0)+1/(1/c(1)+c(2)*jw_**c(3))
    if k==3: return c(0)+1/(c(2)*jw_**c(3)+1/(c(1)+c(4)*(1-1j)/np.sqrt(w_)))
    return c(0)+1/(1/c(1)+jw_*c(2))+1/(1/c(3)+jw_*c(4))
def noisy(z,rng):
    lev=10**rng.uniform(np.log10(0.001),np.log10(0.02),(len(z),1))
    z=z*(1+lev*(rng.standard_normal(z.shape)+1j*rng.standard_normal(z.shape))/np.sqrt(2))
    return z+jw*10**rng.uniform(-8,-6,(len(z),1)), lev[:,0]
def features(z): return np.stack([np.log10(np.abs(z)),np.angle(z)/(np.pi/2),np.log10(np.abs(z.real)+1e-3),np.log10(np.abs(z.imag)+1e-3)],1).astype(np.float32)
def make(N,seed):
    rng=np.random.default_rng(seed); X=[];Y=[];P=[];Zs=[]
    for k in range(5):
        p=sample(k,N,rng); z,_=noisy(Z(k,p),rng); X.append(features(z)); Y+= [k]*N; P.append(np.pad(p,((0,0),(0,5-p.shape[1])))); Zs.append(z)
    return np.concatenate(X),np.array(Y),np.concatenate(P),np.concatenate(Zs)
tr=make(30000,1); va=make(3000,2); te=make(3000,3)
for n_,d in [('train',tr),('val',va),('test',te)]: np.savez(W+f'/.cache/eisdl/{n_}.npz',X=d[0],y=d[1],P=d[2],Z=d[3])
print([len(d[1]) for d in (tr,va,te)])

# %% [python] Train the 1D CNN for circuit class and parameters
import os, time, numpy as np, torch, torch.nn as nn
torch.set_num_threads(2); torch.manual_seed(0); W=os.environ['CS_WORKDIR']; D=W+'/.cache/eisdl'
def load(n): return dict(np.load(f'{D}/{n}.npz'))
tr,va,te=load('train'),load('val'),load('test')
NP=[2,3,4,5,5]; LOGCOL=[[1,1],[1,1,1],[1,1,1,0],[1,1,1,0,1],[1,1,1,1,1]]
def tparams(P,y):
    T=np.zeros((len(y),5),np.float32)
    for k in range(5):
        m=y==k; q=P[m,:NP[k]].copy(); lg=np.array(LOGCOL[k],bool); q[:,lg]=np.log10(q[:,lg]); T[np.ix_(m,range(NP[k]))]=q
    return T
Ttr=tparams(tr['P'],tr['y'])
pm=np.zeros((5,5),np.float32); ps=np.ones((5,5),np.float32)
for k in range(5):
    q=Ttr[tr['y']==k][:,:NP[k]]; pm[k,:NP[k]]=q.mean(0); ps[k,:NP[k]]=q.std(0)
xm=tr['X'].mean((0,2),keepdims=True); xs=tr['X'].std((0,2),keepdims=True)
def block(i,o): return nn.Sequential(nn.Conv1d(i,o,5,padding=2),nn.BatchNorm1d(o),nn.GELU(),nn.MaxPool1d(2))
class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.body=nn.Sequential(block(4,32),block(32,64),block(64,96),nn.Flatten(),nn.Linear(96*6,192),nn.GELU())
        s.cls=nn.Linear(192,5); s.reg=nn.Sequential(nn.Linear(192,128),nn.GELU(),nn.Linear(128,25))
    def forward(s,x): h=s.body(x); return s.cls(h), s.reg(h).view(-1,5,5)
def prep(d): return torch.from_numpy((d['X']-xm)/xs)
Xtr,ytr=prep(tr),torch.from_numpy(tr['y']); Ptr=torch.from_numpy((Ttr-pm[tr['y']])/ps[tr['y']]).float()
Xva,yva=prep(va),torch.from_numpy(va['y']); Pva=torch.from_numpy((tparams(va['P'],va['y'])-pm[va['y']])/ps[va['y']]).float()
M=torch.zeros(5,5); [M[k,:NP[k]].fill_(1) for k in range(5)]
def loss_fn(c,r,y,p):
    idx=torch.arange(len(y)); m=M[y]; return nn.functional.cross_entropy(c,y), ((r[idx,y]-p).abs()*m).sum()/m.sum()
net=Net(); E=24; bs=256
opt=torch.optim.AdamW(net.parameters(),lr=2e-3,weight_decay=1e-2); sch=torch.optim.lr_scheduler.OneCycleLR(opt,3e-3,epochs=E,steps_per_epoch=len(ytr)//bs)
hist=[]; best=1e9; t0=time.time()
for ep in range(E):
    net.train(); perm=torch.randperm(len(ytr))
    for b in range(len(ytr)//bs):
        i=perm[b*bs:(b+1)*bs]; c,r=net(Xtr[i]); a,q=loss_fn(c,r,ytr[i],Ptr[i]); opt.zero_grad(); (a+q).backward(); opt.step(); sch.step()
    net.eval()
    with torch.no_grad(): c,r=net(Xva); a,q=loss_fn(c,r,yva,Pva); acc=(c.argmax(1)==yva).float().mean().item()
    hist.append((ep,float(a),float(q),acc)); print('epoch %d val ce %.3f param %.3f acc %.3f t %.0f s'%(ep,a,q,acc,time.time()-t0),flush=True)
    if a+q<best: best=float(a+q); torch.save(dict(state=net.state_dict(),pm=pm,ps=ps,xm=xm,xs=xs,hist=hist),D+'/net.pt')

# %% [python] Evaluate CNN against random forest and least-squares fitting
import pandas as pd
from scipy.optimize import least_squares
from sklearn.ensemble import RandomForestClassifier
ck=torch.load(D+'/net.pt',weights_only=False); net.load_state_dict(ck['state']); net.eval()
with torch.no_grad(): c,r=net(prep(te)); pr_=torch.softmax(c,1).numpy(); R=r.numpy()
y=te['y']; yhat=pr_.argmax(1); P=te['P']; Zt=te['Z']
print('CNN test accuracy %.2f percent (n=%d)'%((yhat==y).mean()*100,len(y)))
cm=np.zeros((5,5)); [np.add.at(cm,(y,yhat),1)]; cm=cm/cm.sum(1,keepdims=True)*100; print(np.round(cm,1))
for th in [0.9,0.99]:
    m=pr_.max(1)>=th; print('confidence>=%.2f: keeps %.1f percent, accuracy %.2f percent'%(th,m.mean()*100,(yhat[m]==y[m]).mean()*100))
rf=RandomForestClassifier(300,n_jobs=2,random_state=0,min_samples_leaf=2).fit(tr['X'][::3].reshape(len(tr['y'][::3]),-1),tr['y'][::3])
rfp=rf.predict(te['X'].reshape(len(y),-1)); print('random forest accuracy %.2f percent (trained on %d)'%((rfp==y).mean()*100,len(tr['y'][::3])))
def cnn_params(i,k):
    q=R[i,k,:NP[k]]*ps[k,:NP[k]]+pm[k,:NP[k]]; lg=np.array(LOGCOL[k],bool); q=q.astype(float); q[lg]=10**q[lg]; return q
BD=[[(10,1e3),(1e-8,1e-4)],[(10,1e3),(1e2,1e5),(1e-8,1e-4)],[(10,1e3),(1e2,1e5),(1e-7,1e-4),(0.6,0.92)],[(10,1e3),(1e2,1e5),(1e-7,1e-4),(0.75,1.0),(1e2,1e4)],[(10,1e3),(1e2,3e4),(1e-10,1e-1),(30,1e5),(1e-10,1e-1)]]
def fit(k,z,x0):
    lg=np.array(LOGCOL[k],bool)
    lo=np.array([b[0] for b in BD[k]],float); hi=np.array([b[1] for b in BD[k]],float); lo[lg]=np.log10(lo[lg])-0.7; hi[lg]=np.log10(hi[lg])+0.7
    if (~lg).any(): lo[~lg]=0.5; hi[~lg]=1.0
    def res(x):
        p=np.where(lg,10.0**np.where(lg,x,0),x); d=(Z(k,p)[0]-z)/np.abs(z); return np.r_[d.real,d.imag]
    t=np.array(x0,float); t[lg]=np.log10(np.maximum(t[lg],1e-15)); s=least_squares(res,np.clip(t,lo+1e-9,hi-1e-9),bounds=(lo,hi),max_nfev=200)
    x=s.x.copy(); x[lg]=10**x[lg]; return x,float((s.fun**2).sum())
def rand0(k,rng): return sample(k,1,rng)[0]
rng=np.random.default_rng(7); sub=np.concatenate([np.where(y==k)[0][:100] for k in range(5)])
rows=[]; bic_pred=[]; t0=time.time(); timing={'CNLS 1 awal':0,'CNLS 5 awal':0,'CNN+CNLS':0}
def relerr(k,est,true):
    lg=np.array(LOGCOL[k],bool); e=np.where(lg,np.abs(est/true-1)*100,np.abs(est-true)*100)
    if k==4:  # order the two time constants before comparing
        if est[1]*est[2]>est[3]*est[4]: e=np.abs(est[[0,3,4,1,2]]/true-1)*100
    return e
for n_,i in enumerate(sub):
    k=int(y[i]); z=Zt[i]; true=P[i,:NP[k]]
    q=cnn_params(i,k); t1=time.time(); h=fit(k,z,q); timing['CNN+CNLS']+=time.time()-t1
    fits=[]; 
    t1=time.time(); fits.append(fit(k,z,rand0(k,rng))); timing['CNLS 1 awal']+=time.time()-t1
    for _ in range(4): fits.append(fit(k,z,rand0(k,rng)))
    timing['CNLS 5 awal']+=time.time()-t1
    for name,est in [('CNN saja',q),('CNLS 1 awal acak',fits[0][0]),('CNLS 5 awal acak',min(fits,key=lambda a:a[1])[0]),('CNN + CNLS',h[0])]:
        e=relerr(k,est,true)
        for j,v in enumerate(e): rows.append((name,k,PN[k][j],i,v))
    # model selection by BIC
    bics=[]
    for kk in range(5):
        b=min(fit(kk,z,rand0(kk,rng))[1] for _ in range(5)); bics.append(100*np.log(b/100)+NP[kk]*np.log(100))
    bic_pred.append(int(np.argmin(bics)))
    if n_%100==99: print(n_+1,'done %.0f s'%(time.time()-t0),flush=True)
bic_pred=np.array(bic_pred)
print('on %d spectra: CNLS+BIC accuracy %.1f percent, CNN accuracy %.1f percent'%(len(sub),(bic_pred==y[sub]).mean()*100,(yhat[sub]==y[sub]).mean()*100))
E_=pd.DataFrame(rows,columns=['metode','k','param','i','galat']); 
G=E_.groupby(['metode','i']).galat.max()
S_=pd.DataFrame({'galat_median_persen':E_.groupby('metode').galat.median(),'gagal_persen_spektrum':G.groupby('metode').apply(lambda v:(v>20).mean()*100)})
S_['ms_per_spektrum']=S_.index.map({'CNLS 1 awal acak':timing['CNLS 1 awal'],'CNLS 5 awal acak':timing['CNLS 5 awal'],'CNN + CNLS':timing['CNN+CNLS']}).astype(float)/len(sub)*1000
print(S_.round(2).to_string()); print(E_.groupby(['metode','k']).galat.median().unstack(0).round(2).to_string())
S_.to_csv('parameter_perbandingan_EIS.csv')
pd.DataFrame(dict(metode=['CNN 1D (15000 uji)','Random forest (15000 uji)','CNN 1D (500 uji)','CNLS + BIC (500 uji)'],akurasi_persen=[(yhat==y).mean()*100,(rfp==y).mean()*100,(yhat[sub]==y[sub]).mean()*100,(bic_pred==y[sub]).mean()*100])).to_csv('klasifikasi_rangkaian_EIS.csv',index=False)
np.savez(D+'/eval.npz',cm=cm,pr=pr_,yhat=yhat); E_.to_pickle(D+'/E.pkl')

# ======================================================================
# NEW KERNEL: A separate Python from here: the variables above aren't in it.
# ======================================================================

# ======================================================================
# NEW KERNEL: Back in the earlier Python, with its variables.
# ======================================================================

# %% [python] Draw confusion matrix and accuracy versus coverage
import os, numpy as np, matplotlib.pyplot as plt
exec(open(os.environ["CS_PLUGINS"] + "/claude-science/skills/sci-core-figure-style/kernel.py","rb").read()); apply_figure_style()
W=os.environ['CS_WORKDIR']; D=W+'/.cache/eisdl'; ev=np.load(D+'/eval.npz'); y=np.load(D+'/test.npz')['y']; cm,pr_,yhat=ev['cm'],ev['pr'],ev['yhat']
lab=['R–C','R–(R‖C)','R–(R‖CPE)','Randles–W','2×(R‖C)']
fig,(a,b)=plt.subplots(1,2,figsize=(7.2,3.2),layout='constrained',gridspec_kw=dict(width_ratios=[1.15,1]))
im=a.imshow(cm,cmap='Blues',vmin=0,vmax=100)
for i in range(5):
    for j in range(5): a.text(j,i,f'{cm[i,j]:.0f}' if cm[i,j]>=0.5 else '0',ha='center',va='center',color='white' if cm[i,j]>50 else 'black',fontsize=8)
a.set_xticks(range(5),lab,rotation=40,ha='right'); a.set_yticks(range(5),lab); a.set_xlabel('Tebakan CNN'); a.set_ylabel('Rangkaian sebenarnya'); a.set_title('Persen per rangkaian')
conf=pr_.max(1); o=np.argsort(-conf); acc=np.cumsum(yhat[o]==y[o])/np.arange(1,len(y)+1)*100; kept=np.arange(1,len(y)+1)/len(y)*100
m=kept>=50; b.plot(kept[m],acc[m],color='#3b6ea8'); b.set_xlabel('Spektrum yang dijawab (%)'); b.set_ylabel('Akurasi (%)'); b.set_title('Menolak kasus ragu menaikkan akurasi'); b.set_ylim(96,100.3)
panel_letter(a,'a'); panel_letter(b,'b')
# Shows: CNN pada 15000 spektrum simulasi: matriks kebingungan lima rangkaian, dan akurasi vs persen spektrum yang dijawab. Akurasi total 97.2%; kekeliruan utama antara R-(R||CPE) dan Randles-Warburg.
# Methods:
# 1. Spektrum simulasi 1 Hz-100 kHz, 50 titik, noise 0.1-2% dan induktansi seri kecil.
# 2. CNN 1D dilatih pada 150000 spektrum, diuji pada 15000 spektrum baru dari simulator yang sama.
# 3. Panel a: persen per baris. Panel b: spektrum diurutkan dari keyakinan tertinggi, yang paling ragu tidak dijawab.
fig.savefig('deeplearning_EIS_simulasi.png'); check_figure(fig,'deeplearning_EIS_simulasi.png',final_width_in=7.2,min_pt=7); plt.close(fig)

# ======================================================================
# NEW KERNEL: A separate Python from here: the variables above aren't in it.
# ======================================================================

# %% [python] Inspect cached data and network layout
import numpy as np, torch
os.chdir(os.environ["CS_WORKDIR"])
print([p for p in glob.glob("*")+glob.glob("*/*") if not p.startswith(".cache/eisdl")][:40])
te = np.load(".cache/eisdl/test.npz"); X,y,P,Z = te["X"],te["y"],te["P"],te["Z"]
print(X.shape, Z.shape, Z.dtype, np.bincount(y), P.shape)
i=0
for c in range(4): print(c, X[i,c,:3].round(4))
print(np.real(Z[i,:3]), np.imag(Z[i,:3]))
for c in range(5): print(c, P[y==c].min(0), P[y==c].max(0))
ck = torch.load(".cache/eisdl/net.pt", weights_only=False)
print({k: tuple(v.shape) for k,v in ck["state"].items()})
print(np.round(ck["xm"],3).ravel()[:8], np.shape(ck["xm"]), np.shape(ck["xs"]), np.round(ck["pm"],2), np.round(ck["ps"],2))
print(ck["hist"][-2:])

# %% [python] Rebuild simulator, verify it and time training
import os, time
os.chdir(os.environ["CS_WORKDIR"]); os.makedirs(".cache/eisdl2", exist_ok=True)
sim = r'''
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
'''
open(".cache/eisdl2/sim.py","w").write(sim); exec(sim)

# check the rewritten circuit equations against the cached first-prototype test spectra
te = np.load(".cache/eisdl/test.npz")
for c in range(5):
    m = te["y"]==c; Z0 = zmodel(c,[te["P"][m,j] for j in range(NPAR[c])])
    r = np.median(np.abs(te["Z"][m]-Z0)/np.abs(Z0)); print(NAMES[c], "median rel. residual %.4f"%r)
print("feature match:", np.abs(feats(te["Z"][:200])-te["X"][:200]).max())

torch.set_num_threads(2)
Z,P,y = make(2000,0); X = torch.tensor(feats(Z)); net = Net(); opt = torch.optim.AdamW(net.parameters(),1e-3)
t=time.time()
for i in range(0,len(y),256):
    lg,rg = net(X[i:i+256]); loss = nn.functional.cross_entropy(lg, torch.tensor(y[i:i+256])) + rg.abs().mean()
    opt.zero_grad(); loss.backward(); opt.step()
print("seconds per 100k spectra per epoch: %.1f"%((time.time()-t)*10))

# %% [python] Train two 3-network ensembles (with and without artefacts)
exec(open(".cache/eisdl2/sim.py").read())
torch.set_num_threads(2)

def mixed(Z,rng):                      # augmented training: half clean, half with known artefacts
    out = base_meas(Z,rng); m = rng.random(len(Z))<0.6
    out[m] = known_artefacts(Z[m],rng); return out

data = {}
for tag,cond,seed in [("plain","clean",11),("aug",mixed,21)]:
    Z,P,y = make(24000,seed,cond); X = feats(Z)
    data[tag] = (X,scaled(P,y),y)
xm = data["plain"][0].mean((0,2),keepdims=True); xs = data["plain"][0].std((0,2),keepdims=True)
# target normalisation per class, from the plain set
pm = np.zeros((5,5)); ps = np.ones((5,5))
for c in range(5):
    T = data["plain"][1][data["plain"][2]==c,:NPAR[c]]; pm[c,:NPAR[c]] = T.mean(0); ps[c,:NPAR[c]] = T.std(0)
np.savez(".cache/eisdl2/norm.npz",xm=xm,xs=xs,pm=pm,ps=ps)

def train(tag,seed,epochs=14,bs=256):
    torch.manual_seed(seed)
    X,T,y = data[tag]
    X = torch.tensor((X-xm)/xs); yt = torch.tensor(y)
    Tn = torch.tensor(((T-pm[y])/ps[y]).astype(np.float32))
    mask = torch.tensor((np.arange(5)[None,:] < np.array(NPAR)[y][:,None]).astype(np.float32))
    net = Net(); opt = torch.optim.AdamW(net.parameters(),2e-3,weight_decay=1e-2)
    steps = len(y)//bs
    sch = torch.optim.lr_scheduler.OneCycleLR(opt,3e-3,total_steps=steps*epochs)
    for ep in range(epochs):
        perm = torch.randperm(len(y)); tot = 0
        net.train()
        for k in range(steps):
            i = perm[k*bs:(k+1)*bs]
            lg,rg = net(X[i]); r = rg[torch.arange(len(i)),yt[i]]
            loss = nn.functional.cross_entropy(lg,yt[i]) + ((r-Tn[i]).abs()*mask[i]).sum()/mask[i].sum()
            opt.zero_grad(); loss.backward(); opt.step(); sch.step(); tot += loss.item()
    net.eval(); torch.save(net.state_dict(),f".cache/eisdl2/net_{tag}_{seed}.pt")
    return tot/steps

t0 = time.time()
for tag in ["plain","aug"]:
    for seed in [1,2,3]:
        if not os.path.exists(f".cache/eisdl2/net_{tag}_{seed}.pt"):
            print(tag,seed,"final loss %.3f"%train(tag,seed),"elapsed %.0f s"%(time.time()-t0), flush=True)

# %% [python] Evaluate accuracy, abstention and close time constants
exec(open(".cache/eisdl2/sim.py").read()); torch.set_num_threads(2)
from scipy.optimize import least_squares
nz = np.load(".cache/eisdl2/norm.npz"); xm,xs,pm,ps = [nz[k] for k in ["xm","xs","pm","ps"]]

def load(tag,seed):
    n = Net(); n.load_state_dict(torch.load(f".cache/eisdl2/net_{tag}_{seed}.pt")); n.eval(); return n
NETS = {tag:[load(tag,s) for s in [1,2,3]] for tag in ["plain","aug"]}
def predict(nets,Z):
    X = torch.tensor((feats(Z)-xm)/xs).float(); pr = 0; rg = 0
    with torch.no_grad():
        for n in nets:
            out = [n(X[i:i+2000]) for i in range(0,len(X),2000)]
            pr = pr + torch.cat([torch.softmax(o[0],1) for o in out]).numpy()
            rg = rg + torch.cat([o[1] for o in out]).numpy()
    return pr/len(nets), rg/len(nets)*ps[None]+pm[None]
MODELS = {"single":NETS["plain"][:1], "ensemble":NETS["plain"], "ensemble_aug":NETS["aug"]}

val = {"clean":make(1500,101,"clean"), "known":make(1500,102,"known")}
Zv = np.concatenate([val[k][0] for k in val]); yv = np.concatenate([val[k][2] for k in val])
THR = {}
for m,nets in MODELS.items():
    THR[m] = {}
    for vs,(Zs,ys) in {"clean":(val["clean"][0],val["clean"][2]), "mixed":(Zv,yv)}.items():
        pr,_ = predict(nets,Zs); conf = pr.max(1); ok = pr.argmax(1)==ys
        o = np.argsort(-conf); acc = np.cumsum(ok[o])/np.arange(1,len(o)+1)
        k = np.where(acc>=0.99)[0].max(); THR[m][vs] = float(conf[o][k])
print("thresholds (target 99% on validation):", {m:{k:round(v,4) for k,v in d.items()} for m,d in THR.items()})

tests = {c:make(3000,s,c) for c,s in [("clean",201),("known",202),("unseen",203)]}
import pandas as pd
rows = []; PRED = {}
for m,nets in MODELS.items():
    thr = THR[m]["mixed" if m=="ensemble_aug" else "clean"]
    for c,(Z,P,y) in tests.items():
        pr,rg = predict(nets,Z); PRED[m,c] = (pr,rg)
        ok = pr.argmax(1)==y; ans = pr.max(1)>=thr
        rows.append(dict(model=m,kondisi=c,akurasi_semua=ok.mean(),dijawab=ans.mean(),akurasi_dijawab=ok[ans].mean() if ans.any() else np.nan))
res = pd.DataFrame(rows); res.to_csv("results/abstensi_model_EIS.csv",index=False)
print(res.round(4).to_string(index=False))

# hardest case: two RC arcs, by time-constant ratio
Z,P,y = tests["clean"]; m4 = y==4
ratio = (P[m4,3]*P[m4,4])/(P[m4,1]*P[m4,2])
edges = [1.2,2,3,5,10,20,100,1000]
pr,_ = PRED["ensemble","clean"]; ok = (pr.argmax(1)==y)[m4]; ans = (pr.max(1)>=THR["ensemble"]["clean"])[m4]
hard = pd.DataFrame([dict(rasio=f"{a:g}-{b:g}", n=int(s.sum()), akurasi_semua=ok[s].mean(), dijawab=ans[s].mean(), akurasi_dijawab=ok[s&ans].mean() if (s&ans).any() else np.nan)
        for a,b in zip(edges[:-1],edges[1:]) for s in [(ratio>=a)&(ratio<b)]])
hard.to_csv("results/dua_busur_vs_rasio.csv",index=False); print(hard.round(3).to_string(index=False))
print("class confusion, ensemble clean (rows=true):"); cm = np.zeros((5,5),int); np.add.at(cm,(y,pr.argmax(1)),1); print(cm)

# %% [python] Compare CNN with least-squares model selection
def model_z(c,v,w=W,extra=False):
    p = [10**v[j] if LOGP[c][j] else v[j] for j in range(NPAR[c])]
    Z = zmodel(c,p,w)
    if extra:                                  # nuisance terms: lead L, stray C, amplifier delay
        L,Cs,fc = 10**v[NPAR[c]:]
        Z = Z + 1j*w*L; Z = Z/(1+1j*w*Cs*Z); Z = Z/(1+1j*w/(2*np.pi*fc))
    return Z
RNG_SIM = [[(10,1e3),(1e-8,1e-4)],[(10,1e3),(1e2,1e5),(1e-8,1e-4)],[(10,1e3),(1e2,1e5),(1e-7,1e-4),(.6,.92)],
           [(10,1e3),(1e2,1e5),(1e-7,1e-4),(.75,1.0),(1e2,1e4)],[(10,1e3),(1e2,3e4),(1e-10,1e-5),(30,9e4),(2e-9,1e1)]]
def bounds(c,extra):                           # ten times wider than the simulation ranges
    lb = [np.log10(a/10) if LOGP[c][j] else .4 for j,(a,b) in enumerate(RNG_SIM[c])]
    ub = [np.log10(b*10) if LOGP[c][j] else 1.0 for j,(a,b) in enumerate(RNG_SIM[c])]
    if extra: lb += [-10,-13,5.5]; ub += [-4.5,-8.5,8.5]
    return np.array(lb,float), np.array(ub,float)
def fit(c,Z,init,extra=False):
    lb,ub = bounds(c,extra)
    v0 = list(init[:NPAR[c]]) + ([-7,-11,6.8] if extra else [])
    v0 = np.clip(v0,lb+1e-6,ub-1e-6)
    res = lambda v: (lambda r: np.concatenate([r.real,r.imag]))((model_z(c,v,extra=extra)-Z)/np.abs(Z))
    s = least_squares(res,v0,bounds=(lb,ub),max_nfev=150,x_scale="jac")
    rss = 2*s.cost
    return s.x, 100*np.log(rss/100)+len(v0)*np.log(100)

def bic_classify(Z,rg):
    bics = np.array([[fit(c,z,r[c])[1] for c in range(5)] for z,r in zip(Z,rg)])
    d = np.sort(bics,1); return bics.argmin(1), d[:,1]-d[:,0]

sub = np.random.default_rng(5).choice(15000,600,replace=False)
hard_idx = np.where(y==4)[0][(ratio<2)]
t0 = time.time(); rows = []; BIC = {}
for name,idx,c in [("600 acak, bersih",sub,"clean"),("600 acak, artefak dikenal",sub,"known"),("dua busur rasio 1,2-2",hard_idx,"clean")]:
    Zs,Ps,ys = tests[c]; pr,rg = PRED["ensemble_aug",c]
    b,gap = bic_classify(Zs[idx],rg[idx]); BIC[name] = (idx,b,gap)
    ans = gap>=10
    rows.append(dict(data=name,n=len(idx),CNN=(pr[idx].argmax(1)==ys[idx]).mean(),CNN_dijawab=(pr[idx].max(1)>=THR["ensemble_aug"]["mixed"]).mean(),
        CNLS_BIC=(b==ys[idx]).mean(),BIC_dijawab=ans.mean(),BIC_akurasi_dijawab=(b==ys[idx])[ans].mean()))
bt = pd.DataFrame(rows); bt.to_csv("results/CNN_vs_BIC.csv",index=False); print(bt.round(3).to_string(index=False))
print("BIC on the hard subset, predicted class counts:", np.bincount(BIC["dua busur rasio 1,2-2"][1],minlength=5), "time %.0f s"%(time.time()-t0))
pr = PRED["ensemble_aug","clean"][0]; print("CNN on hard subset, predicted class counts:", np.bincount(pr[hard_idx].argmax(1),minlength=5))

# %% [python] Test combined rule, label-free adaptation and parameter error
import copy
# 1) combined rule: answer only when the confident CNN and the BIC choice agree
rows = []
for name,(idx,b,gap) in BIC.items():
    c = "known" if "artefak" in name else "clean"; y_ = tests[c][2][idx]; pr = PRED["ensemble_aug",c][0][idx]
    conf = pr.max(1)>=THR["ensemble_aug"]["mixed"]; agree = conf&(b==pr.argmax(1))
    rows.append(dict(data=name,n=len(idx),dijawab=agree.mean(),akurasi_dijawab=(pr.argmax(1)==y_)[agree].mean()))
ag = pd.DataFrame(rows); ag.to_csv("results/aturan_gabungan.csv",index=False); print(ag.round(3).to_string(index=False))

# 2) label-free adaptation (spectrum-reconstruction loss), network trained without artefacts
Wt = torch.tensor(W,dtype=torch.float32); Ft = Wt
def z_torch(c,v):
    p = [(10**v[:,j:j+1]) if LOGP[c][j] else v[:,j:j+1] for j in range(NPAR[c])]; jw = 1j*Wt
    cpe = lambda n: Wt**n*torch.exp(1j*np.pi/2*n)
    if c==0: return p[0] + 1/(jw*p[1])
    if c==1: return p[0] + p[1]/(1+jw*p[1]*p[2])
    if c==2: return p[0] + p[1]/(1+p[1]*p[2]*cpe(p[3]))
    if c==3: return p[0] + 1/(p[2]*cpe(p[3]) + 1/(p[1]+p[4]*(1-1j)/torch.sqrt(Wt)))
    return p[0] + p[1]/(1+jw*p[1]*p[2]) + p[3]/(1+jw*p[3]*p[4])
LB = [torch.tensor(bounds(c,False)[0],dtype=torch.float32) for c in range(5)]; UB = [torch.tensor(bounds(c,False)[1],dtype=torch.float32) for c in range(5)]
pmt,pst = torch.tensor(pm).float(), torch.tensor(ps).float()
Za = make(4000,301,"known")[0]                    # unlabeled "measured" spectra, not used for scoring
Xa = torch.tensor((feats(Za)-xm)/xs).float(); Zat = torch.tensor(Za,dtype=torch.complex64)
torch.manual_seed(0); ad = copy.deepcopy(NETS["plain"][0]); ad.eval()   # batch-norm statistics stay fixed
with torch.no_grad(): cls_a = NETS["plain"][0](Xa)[0].argmax(1)
opt = torch.optim.Adam(ad.parameters(),1e-4)
for ep in range(6):
    perm = torch.randperm(len(Xa)); tot = 0
    for k in range(0,len(Xa),250):
        i = perm[k:k+250]; rg = ad(Xa[i])[1]; loss = 0
        for c in range(5):
            m = cls_a[i]==c
            if not m.any(): continue
            v = rg[m,c,:NPAR[c]]*pst[c,:NPAR[c]]+pmt[c,:NPAR[c]]
            v = torch.minimum(torch.maximum(v,LB[c]),UB[c])
            loss = loss + (torch.abs(z_torch(c,v)-Zat[i][m])/torch.abs(Zat[i][m])).clamp(max=3).mean()*m.float().mean()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(ad.parameters(),1.0); opt.step(); tot += loss.item()
    print("adaptation epoch",ep,"reconstruction loss %.4f"%(tot/(len(Xa)/250)))
torch.save(ad.state_dict(),".cache/eisdl2/net_adapted.pt")

# 3) parameter error, circuit known (600 spectra), with and without artefacts
def truev(c,P_): return np.array([np.log10(P_[j]) if LOGP[c][j] else P_[j] for j in range(NPAR[c])])
def errs(c,v,P_):
    e = [abs(10**v[j]/P_[j]-1) if LOGP[c][j] else abs(v[j]/P_[j]-1) for j in range(NPAR[c])]; return np.array(e)*100
def rec(c,v,z): return np.median(np.abs(model_z(c,v)-z)/np.abs(z))*100
_,rg_ad = predict([ad],tests["known"][0][sub]); _,rg_adc = predict([ad],tests["clean"][0][sub])
par = []
for cnd in ["clean","known"]:
    Zs,Ps,ys = tests[cnd]
    start = {"CNN (dilatih tanpa gangguan)":predict(NETS["plain"][:1],Zs[sub])[1], "CNN + adaptasi tanpa label":rg_ad if cnd=="known" else rg_adc,
             "CNN (dilatih dengan gangguan)":PRED["ensemble_aug",cnd][1][sub]}
    out = {k:[] for k in list(start)+["CNN + fitting biasa","CNN + fitting dengan suku gangguan"]}
    for n,i in enumerate(sub):
        c,z = ys[i],Zs[i]
        for k,rg in start.items():
            v = np.clip(rg[n,c,:NPAR[c]],*bounds(c,False)); out[k].append((errs(c,v,Ps[i]),rec(c,v,z)))
        for k,extra in [("CNN + fitting biasa",False),("CNN + fitting dengan suku gangguan",True)]:
            v = fit(c,z,PRED["ensemble_aug",cnd][1][i][c],extra)[0]
            if c==4 and v[1]+v[2] > v[3]+v[4]: v = v.copy(); v[[1,2,3,4]] = v[[3,4,1,2]]
            fitted = model_z(c,v,extra=extra)
            out[k].append((errs(c,v,Ps[i]),np.median(np.abs(fitted-z)/np.abs(z))*100))
    for k,l in out.items():
        E = [a for a,_ in l]
        par.append(dict(kondisi=cnd,metode=k,median_galat_pct=np.median(np.concatenate(E)),gagal_pct=100*np.mean([(a>20).any() for a in E]),
                        residual_spektrum_pct=np.median([b for _,b in l])))
par = pd.DataFrame(par); par.to_csv("results/galat_parameter_gangguan.csv",index=False); print(par.round(2).to_string(index=False))

# %% [python] Predict what the model will say for the dummy cells
DUM = {"D1: 100 + 1 uF":(0,[100,1e-6],[1,5]),
       "D2: 100 + (10k||1uF)":(1,[100,1e4,1e-6],[1,1,5]),
       "D3: 100 + (1k||100nF) + (1k||10uF)":(4,[100,1e3,1e-7,1e3,1e-5],[1,1,5,1,5]),
       "D4: 100 + (1k||1uF) + (1k||2.2uF)":(4,[100,1e3,1e-6,1e3,2.2e-6],[1,1,5,1,5])}   # third item: tolerance %
rng = np.random.default_rng(9); rows = []
for name,(c,nom,tol) in DUM.items():
    for cnd in ["clean","known"]:
        n = 200; p = [v*(1+rng.uniform(-t,t,n)/100) for v,t in zip(nom,tol)]
        Zs = MEAS[cnd](zmodel(c,p),rng); pr,rg = predict(NETS["aug"],Zs)
        b,gap = bic_classify(Zs,rg); top = pr.argmax(1); conf = pr.max(1)>=THR["ensemble_aug"]["mixed"]; agree = conf&(top==b)
        rows.append(dict(dummy=name,kondisi=cnd,CNN_benar=(top==c).mean(),BIC_benar=(b==c).mean(),
            dijawab_benar=(agree&(top==c)).mean(),dijawab_salah=(agree&(top!=c)).mean(),tidak_dijawab=1-agree.mean()))
dm = pd.DataFrame(rows); dm.to_csv("results/harapan_dummy_cell.csv",index=False); print(dm.round(3).to_string(index=False))

# %% [python] Check a harder dummy cell and collect figure numbers
np.savez_compressed(".cache/eisdl2/pred_ensemble.npz",**{f"{m}_{c}_{k}":a for (m,c),(pr_,rg_) in PRED.items() for k,a in [("pr",pr_),("rg",rg_)]})
# a truly hard dummy cell: smaller second capacitor
rng = np.random.default_rng(10); extra = []
for C2 in [1.5e-6,1.3e-6]:
    for cnd in ["clean","known"]:
        p = [v*(1+rng.uniform(-t,t,200)/100) for v,t in zip([100,1e3,1e-6,1e3,C2],[1,1,5,1,5])]
        Zs = MEAS[cnd](zmodel(4,p),rng); pr,rg = predict(NETS["aug"],Zs); b,gap = bic_classify(Zs,rg); top = pr.argmax(1)
        conf = pr.max(1)>=THR["ensemble_aug"]["mixed"]; agree = conf&(top==b)
        extra.append(dict(C2_uF=C2*1e6,kondisi=cnd,CNN_dijawab=conf.mean(),CNN_salah_tapi_yakin=(conf&(top!=4)).mean(),BIC_benar=(b==4).mean(),
            gabungan_benar=(agree&(top==4)).mean(),gabungan_salah=(agree&(top!=4)).mean(),gabungan_tidak_dijawab=1-agree.mean()))
ex = pd.DataFrame(extra); print(ex.round(3).to_string(index=False))
# numbers for the figure: three answering rules on the three test subsets
def wilson(k,n,z=1.96):
    p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d; h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d; return p,c-h,c+h
rules = []
for name,(idx,b,gap) in BIC.items():
    c = "known" if "artefak" in name else "clean"; y_ = tests[c][2][idx]; pr = PRED["ensemble_aug",c][0][idx]; top = pr.argmax(1)
    conf = pr.max(1)>=THR["ensemble_aug"]["mixed"]
    for r,ans,pred in [("CNN (ambang keyakinan)",conf,top),("Fitting + BIC (selisih ≥10)",gap>=10,b),("Gabungan (keduanya sepakat)",conf&(b==top),top)]:
        rules.append(dict(data=name,aturan=r,n=len(idx),n_dijawab=int(ans.sum()),n_benar=int((pred==y_)[ans].sum())))
rules = pd.DataFrame(rules); rules["porsi_dijawab"]=rules.n_dijawab/rules.n; rules["akurasi_dijawab"]=rules.n_benar/rules.n_dijawab
rules.to_csv("results/perbandingan_aturan.csv",index=False); print(rules.round(3).to_string(index=False))
# panel a uses the augmented ensemble too, so both panels describe the same model
pr = PRED["ensemble_aug","clean"][0]; thr = THR["ensemble_aug"]["mixed"]; y_ = tests["clean"][2]
ok = (pr.argmax(1)==y_)[m4]; ans = (pr.max(1)>=thr)[m4]
bins = []
for a,b_ in zip(edges[:-1],edges[1:]):
    s=(ratio>=a)&(ratio<b_); bins.append(dict(rasio=f"{a:g}–{b_:g}",n=int(s.sum()),dijawab=wilson(ans[s].sum(),s.sum()),benar=wilson(ok[s&ans].sum(),(s&ans).sum())))
pd.DataFrame([dict(rasio=d["rasio"],n=d["n"],porsi_dijawab=d["dijawab"][0],akurasi_dijawab=d["benar"][0]) for d in bins]).to_csv("results/dua_busur_vs_rasio.csv",index=False)
for d in bins: print(d["rasio"],d["n"],round(d["dijawab"][0],3),round(d["benar"][0],3))

# %% [python] Draw the abstention figure and check it
exec(open(os.environ["CS_PLUGINS"]+"/claude-science/skills/sci-core-figure-style/kernel.py","rb").read())
import matplotlib.pyplot as plt
apply_figure_style()
# Shows: Menjawab atau abstain: akurasi dan porsi dijawab menurut rasio konstanta waktu, dan untuk tiga aturan pada tiga set uji. Pada rasio 1,2–2 akurasi CNN yang dijawab 0,764; aturan gabungan 0,898.
# Methods:
# 1. Spektrum simulasi dari 5 rangkaian, 1 Hz–100 kHz, dengan noise 0,1–2% dan induktansi seri.
# 2. Ensemble 3 jaringan CNN 1D, dilatih juga dengan tiruan gangguan alat (induktansi, kapasitansi liar, jeda fase, galat gain).
# 3. Panel a: spektrum uji dua busur RC tanpa gangguan tambahan, dikelompokkan menurut rasio konstanta waktu; menjawab bila keyakinan melewati ambang dari data validasi (target akurasi 99%).
# 4. Panel b dan c: fitting kuadrat terkecil kelima rangkaian dan BIC; aturan gabungan menjawab bila CNN yakin dan BIC memilih rangkaian yang sama.
# 5. Garis galat: selang kepercayaan 95% Wilson atas jumlah spektrum.
fig, ax = plt.subplot_mosaic([["a","a"],["b","c"]], figsize=(7.2,5.6), layout="constrained", gridspec_kw={"height_ratios":[1,1.05]})
x = np.arange(len(bins))
for key,lab,mk,col,off in [("benar","akurasi pada yang dijawab","o","#1f4e9c",-0.06),("dijawab","porsi yang dijawab","s","#c46a1a",0.06)]:
    v = np.array([d[key] for d in bins])
    ax["a"].errorbar(x+off,v[:,0],yerr=[v[:,0]-v[:,1],v[:,2]-v[:,0]],fmt=mk+"-",color=col,capsize=2,ms=5,label=lab)
ax["a"].set_xticks(x,[f"{d['rasio'].replace('.',',')}\n(n={d['n']})" for d in bins]); ax["a"].set_ylim(0.65,1.02)
ax["a"].set_xlabel("Rasio konstanta waktu dua busur (τ₂/τ₁)"); ax["a"].set_ylabel("Fraksi")
ax["a"].set_title("Rasio di bawah 2: CNN masih menjawab, sering keliru"); ax["a"].legend(loc="lower right")
sets = list(BIC); labs = ["acak,\nbersih","acak,\ngangguan alat","dua busur,\nrasio 1,2–2"]
sty = {"CNN (ambang keyakinan)":("o","#8a8a8a",-0.2),"Fitting + BIC (selisih ≥10)":("^","#c46a1a",0.0),"Gabungan (keduanya sepakat)":("D","#1f4e9c",0.2)}
for r,(mk,col,off) in sty.items():
    for key,k_col in [("b","n_benar"),("c","n_dijawab")]:
        for i,s in enumerate(sets):
            q = rules[(rules.data==s)&(rules.aturan==r)].iloc[0]
            p,lo,hi = wilson(q.n_benar,q.n_dijawab) if key=="b" else wilson(q.n_dijawab,q.n)
            ax[key].errorbar(p,i+off,xerr=[[max(p-lo,0)],[max(hi-p,0)]],fmt=mk,color=col,capsize=2,ms=5,label=r if (i==0 and key=="b") else None)
ax["b"].set_yticks(range(3),labs); ax["c"].set_yticks(range(3),[""]*3)
for k in "bc": ax[k].set_ylim(2.5,-0.5); ax[k].grid(axis="x",color="#e4e4e4"); ax[k].set_axisbelow(True)
ax["b"].set_xlim(0.7,1.01); ax["c"].set_xlim(0.5,1.0)
ax["b"].set_xlabel("Akurasi pada yang dijawab"); ax["c"].set_xlabel("Porsi yang dijawab")
ax["b"].set_title("Kesepakatan menekan salah jawab"); ax["c"].set_title("Harganya: lebih banyak abstain")
fig.legend(*ax["b"].get_legend_handles_labels(), loc="outside lower center", ncols=3)
panel_letter(ax["a"],"a",dx=-0.07); panel_letter(ax["b"],"b",dx=-0.3); panel_letter(ax["c"],"c",dx=-0.04)
fig.savefig("results/abstensi_EIS.png"); check_figure(fig,"results/abstensi_EIS.png",final_width_in=7.2,min_pt=7); plt.close(fig)

# %% [python] Confirm the combined rule on newly simulated spectra
# the combined rule was chosen after seeing the results above, so re-test it on newly drawn spectra
rows = []; rng = np.random.default_rng(77)
fresh = {c:make(400,s,c) for c,s in [("clean",401),("known",402),("unseen",403)]}
def apply_rules(label,Z,y_):
    pr,rg = predict(NETS["aug"],Z); b,_ = bic_classify(Z,rg); top = pr.argmax(1); conf = pr.max(1)>=THR["ensemble_aug"]["mixed"]; agree = conf&(b==top)
    rows.append(dict(data=label,n=len(y_),CNN_porsi=conf.mean(),CNN_akurasi=(top==y_)[conf].mean(),gabungan_porsi=agree.mean(),gabungan_akurasi=(top==y_)[agree].mean()))
for c,lab in [("clean","acak, bersih"),("known","acak, gangguan jenis dikenal"),("unseen","acak, gangguan tak dikenal (drift, 50 Hz)")]:
    Z,P,y_ = fresh[c]; i = rng.choice(len(y_),600,replace=False); apply_rules(lab,Z[i],y_[i])
Z,P,y_ = make(2000,404,"clean"); r = (P[:,3]*P[:,4])/np.where(P[:,1]*P[:,2]>0,P[:,1]*P[:,2],1); h = np.where((y_==4)&(r<2))[0]
apply_rules("dua busur, rasio 1,2-2",Z[h],y_[h])
fr = pd.DataFrame(rows); fr.to_csv("results/uji_ulang_aturan_gabungan.csv",index=False); print(fr.round(3).to_string(index=False))

# %% [python] Write the short report with all result tables
def md(df,pct=(),dec=2):
    d = df.copy()
    for c in pct: d[c] = (100*d[c]).map(lambda v: f"{v:.1f}%".replace(".",","))
    for c in d.select_dtypes("float"): d[c] = d[c].map(lambda v: f"{v:.{dec}f}".replace(".",","))
    d = d.astype(str).apply(lambda s: s.str.replace("|","\\|",regex=False))
    d.index = range(len(d))
    return "\n".join(["| "+" | ".join(d.columns)+" |","|"+"---|"*len(d.columns)]+["| "+" | ".join(r)+" |" for r in d.values])
KOND = {"clean":"bersih","known":"gangguan jenis dikenal","unseen":"gangguan tak dikenal"}
MOD = {"single":"1 jaringan","ensemble":"ensemble 3","ensemble_aug":"ensemble 3 + gangguan saat latih"}
t1 = res.assign(model=res.model.map(MOD),kondisi=res.kondisi.map(KOND))
t2 = par.assign(kondisi=par.kondisi.map(KOND))
t3 = dm.assign(kondisi=dm.kondisi.map(KOND)); t4 = ex.assign(kondisi=ex.kondisi.map(KOND))
rep = f"""# Identifikasi rangkaian EIS yang tahu kapan harus abstain (simulasi)

Semua angka berasal dari simulasi. Belum ada pengukuran nyata, dan data Zarkasi tidak dipakai.

## Cara

- Lima rangkaian, 50 frekuensi dari 1 Hz sampai 100 kHz, noise 0,1–2%.
- CNN 1D: 3 jaringan tanpa gangguan alat dan 3 jaringan dengan tiruan gangguan (induktansi kabel, kapasitansi liar, jeda fase penguat, galat gain). Masing-masing 120.000 spektrum latih, 14 epoch.
- Gangguan tak dikenal (tidak pernah dilatihkan): hanyutan frekuensi rendah dan gangguan 50 Hz. Semua besaran gangguan adalah pilihan saya, belum diukur dari alat mana pun.
- Ambang keyakinan CNN dipilih pada data validasi agar akurasi yang dijawab 99%.
- Aturan gabungan: menjawab hanya bila CNN yakin **dan** fitting kuadrat terkecil + BIC memilih rangkaian yang sama.

## Hasil

![Menjawab atau abstain](abstensi_EIS.png)

Gambar 1. (a) Kinerja CNN pada dua busur RC menurut rasio konstanta waktu. (b, c) Akurasi dan porsi jawaban untuk tiga aturan. Garis galat: selang 95% Wilson atas spektrum uji.

### Klasifikasi (15.000 spektrum per kondisi)

{md(t1,pct=["akurasi_semua","dijawab","akurasi_dijawab"])}

### Uji ulang aturan gabungan pada spektrum baru

Aturan ini saya pilih setelah melihat hasil pertama, jadi diuji ulang pada spektrum yang baru dibangkitkan.

{md(fr,pct=["CNN_porsi","CNN_akurasi","gabungan_porsi","gabungan_akurasi"])}

### Galat parameter (600 spektrum, rangkaian dianggap diketahui)

Gagal = ada parameter yang meleset lebih dari 20%. Residual = beda median antara spektrum model dan spektrum ukur.

{md(t2)}

Adaptasi tanpa label memakai 20.000 spektrum berganggu tanpa label (gaya Zulueta: mencocokkan spektrum).

### Perkiraan untuk dummy cell (200 ulangan simulasi)

Toleransi yang diandaikan: resistor 1%, kapasitor 5%.

{md(t3,pct=["CNN_benar","BIC_benar","dijawab_benar","dijawab_salah","tidak_dijawab"])}

Dummy cell yang lebih sulit: 100 Ω + (1 kΩ ‖ 1 µF) + (1 kΩ ‖ C2).

{md(t4,pct=["CNN_dijawab","CNN_salah_tapi_yakin","BIC_benar","gabungan_benar","gabungan_salah","gabungan_tidak_dijawab"],dec=1)}

## Batasan

- Data uji dibuat oleh simulator yang sama dengan data latih, kecuali gangguan tak dikenal. Angka cenderung optimistis.
- Perbandingan dengan fitting memakai 600 spektrum per set.
- Aturan gabungan tidak menjamin benar: pada rasio di bawah 2 masih ada jawaban salah, dan pada C2 = 1,3 µF lebih banyak salah daripada benar.
"""
open("results/REPORT.md","w").write(rep); print(len(rep), rep.count("|"))

# %% [python] Train and score nine classifiers on identical data
import os, time, numpy as np, torch, torch.nn as nn, pandas as pd
os.chdir(os.environ["CS_WORKDIR"]); torch.set_num_threads(2); os.makedirs(".cache/eisdl2/cmp",exist_ok=True)
exec(open(".cache/eisdl2/sim.py").read())
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
import lightgbm as lgb, xgboost as xgb
from catboost import CatBoostClassifier
nz = np.load(".cache/eisdl2/norm.npz"); xm,xs = nz["xm"], nz["xs"]
def mixed(Z,rng):
    out = base_meas(Z,rng); m = rng.random(len(Z))<0.6; out[m] = known_artefacts(Z[m],rng); return out
def pack(Z): return ((feats(Z)-xm)/xs).astype(np.float32)
Z,P,y = make(10000,21,mixed); Xtr = pack(Z); ytr = y; Ptr = P
val = [make(1500,101,"clean"), make(1500,102,"known")]
Xv = pack(np.concatenate([v[0] for v in val])); yv = np.concatenate([v[2] for v in val])
tests = {c:make(3000,s,c) for c,s in [("clean",201),("known",202),("unseen",203)]}
Xt = {c:pack(t[0]) for c,t in tests.items()}; yt = tests["clean"][2]
P4 = tests["clean"][1]; hard = np.where(yt==4)[0]
hard = hard[(P4[hard,3]*P4[hard,4])/(P4[hard,1]*P4[hard,2]) < 2]; print("train",len(ytr),"test per condition",len(yt),"hard",len(hard))
flat = lambda X: X.reshape(len(X),-1)

def train_torch(net,X,y,epochs=14,conv=True):
    torch.manual_seed(1); Xt_ = torch.tensor(X); yt_ = torch.tensor(y)
    opt = torch.optim.AdamW(net.parameters(),2e-3,weight_decay=1e-2); steps = len(y)//256
    sch = torch.optim.lr_scheduler.OneCycleLR(opt,3e-3,total_steps=steps*epochs)
    for ep in range(epochs):
        perm = torch.randperm(len(y))
        for k in range(steps):
            i = perm[k*256:(k+1)*256]; out = net(Xt_[i]); lg = out[0] if conv else out
            loss = nn.functional.cross_entropy(lg,yt_[i]); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    net.eval(); return net
def torch_scores(net,X,conv):
    with torch.no_grad():
        o = [net(torch.tensor(X[i:i+2000])) for i in range(0,len(X),2000)]
    return torch.softmax(torch.cat([a[0] if conv else a for a in o]),1).numpy()

def run(name,build):
    f = f".cache/eisdl2/cmp/{name}.npz"
    if os.path.exists(f): print(name,"cached"); return
    t = time.time(); score = build(); tfit = time.time()-t
    t = time.time(); out = {"val":score(Xv)}; 
    for c in Xt: out[c] = score(Xt[c])
    tpred = (time.time()-t)/(len(Xv)+3*len(yt))*1000
    np.savez_compressed(f,tfit=tfit,tpred=tpred,**out)
    print(f"{name}: fit {tfit:.0f} s, acc clean {(out['clean'].argmax(1)==yt).mean():.4f}",flush=True)

def sk(model,X,y):
    model.fit(X,y); return lambda A: model.predict_proba(flat(A))
def b_cnn():
    torch.manual_seed(1); net = train_torch(Net(),Xtr,ytr); return lambda A: torch_scores(net,A,True)
def b_mlp():
    torch.manual_seed(1)
    net = nn.Sequential(nn.Linear(200,256),nn.GELU(),nn.Linear(256,256),nn.GELU(),nn.Linear(256,5))
    train_torch(net,flat(Xtr),ytr,conv=False); return lambda A: torch_scores(net,flat(A),False)
def b_svm():
    idx = np.random.default_rng(0).choice(len(ytr),20000,replace=False)
    m = SVC(C=10,gamma="scale",decision_function_shape="ovr",cache_size=1000).fit(flat(Xtr)[idx],ytr[idx])
    def score(A):                      # margin between the two best classes drives abstention
        d = m.decision_function(flat(A)); e = np.exp(3*d); return e/e.sum(1,keepdims=True)
    return score
run("CNN 1D", b_cnn)
run("MLP", b_mlp)
run("Regresi logistik", lambda: sk(LogisticRegression(max_iter=300),flat(Xtr),ytr))
run("k-NN (k=15)", lambda: sk(KNeighborsClassifier(15,weights="distance",n_jobs=2),flat(Xtr),ytr))
run("Random forest", lambda: sk(RandomForestClassifier(200,n_jobs=2,random_state=0),flat(Xtr),ytr))
run("LightGBM", lambda: sk(lgb.LGBMClassifier(n_estimators=300,learning_rate=0.05,n_jobs=2,verbose=-1),flat(Xtr),ytr))
run("XGBoost", lambda: sk(xgb.XGBClassifier(n_estimators=300,learning_rate=0.1,max_depth=6,n_jobs=2),flat(Xtr),ytr))
run("CatBoost", lambda: sk(CatBoostClassifier(iterations=500,depth=6,verbose=False,thread_count=2),flat(Xtr),ytr))
run("SVM RBF (20 ribu)", b_svm)

# %% [python] Score classifiers and train parameter regressors
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from scipy.optimize import least_squares
# ---- classification table ----
NAMESM = ["CNN 1D","MLP","XGBoost","LightGBM","CatBoost","Random forest","SVM RBF (20 ribu)","k-NN (k=15)","Regresi logistik"]
R = {n:dict(np.load(f".cache/eisdl2/cmp/{n}.npz")) for n in NAMESM}
def threshold(sc,y,target=0.99):
    conf = sc.max(1); ok = sc.argmax(1)==y
    for t in np.unique(conf):
        m = conf>=t
        if ok[m].mean()>=target: return t
    return np.inf
rows = []
for n in NAMESM:
    r = R[n]; thr = threshold(r["val"],yv)
    d = dict(metode=n)
    for c in ["clean","known","unseen"]: d["akurasi_"+c] = (r[c].argmax(1)==yt).mean()
    d["akurasi_kasus_sulit"] = (r["clean"].argmax(1)==yt)[hard].mean()
    ans = r["clean"].max(1)>=thr
    d["porsi_dijawab_99"] = ans.mean(); d["akurasi_dijawab"] = (r["clean"].argmax(1)==yt)[ans].mean() if ans.any() else np.nan
    d["latih_detik"] = float(r["tfit"]); d["prediksi_ms"] = float(r["tpred"]); rows.append(d)
cl = pd.DataFrame(rows); cl.to_csv("results/perbandingan_ML_klasifikasi.csv",index=False); print(cl.round(4).to_string(index=False))

# ---- parameter estimation, circuit known ----
pm = np.zeros((5,5)); ps = np.ones((5,5)); Ttr = scaled(Ptr,ytr)
for c in range(5):
    T = Ttr[ytr==c,:NPAR[c]]; pm[c,:NPAR[c]] = T.mean(0); ps[c,:NPAR[c]] = T.std(0)
Tn = ((Ttr-pm[ytr])/ps[ytr]).astype(np.float32)
mask = torch.tensor((np.arange(5)[None,:] < np.array(NPAR)[ytr][:,None]).astype(np.float32))
def joint(net,X,head):
    torch.manual_seed(1); Xa = torch.tensor(X); ya = torch.tensor(ytr); Ta = torch.tensor(Tn)
    opt = torch.optim.AdamW(net.parameters(),2e-3,weight_decay=1e-2); steps = len(ytr)//256
    sch = torch.optim.lr_scheduler.OneCycleLR(opt,3e-3,total_steps=steps*14)
    for ep in range(14):
        perm = torch.randperm(len(ytr))
        for k in range(steps):
            i = perm[k*256:(k+1)*256]; lg,rg = head(net(Xa[i])); r = rg[torch.arange(len(i)),ya[i]]
            loss = nn.functional.cross_entropy(lg,ya[i]) + ((r-Ta[i]).abs()*mask[i]).sum()/mask[i].sum()
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    net.eval()
    def pred(A):
        with torch.no_grad(): return torch.cat([head(net(torch.tensor(A[i:i+2000])))[1] for i in range(0,len(A),2000)]).numpy()
    return pred
REG = {}
def per_class(make_model,multi=True):
    models = []
    for c in range(5):
        m = ytr==c; A = flat(Xtr)[m]; T = Tn[m,:NPAR[c]]
        models.append([make_model().fit(A,T)] if multi else [make_model().fit(A,T[:,j]) for j in range(NPAR[c])])
    def pred(X):
        out = np.zeros((len(X),5,5))
        for c in range(5):
            p = [mm.predict(flat(X)) for mm in models[c]]
            out[:,c,:NPAR[c]] = p[0] if multi else np.stack(p,1)
        return out
    return pred
sub = np.random.default_rng(5).choice(15000,600,replace=False); idx_all = np.arange(15000)
def build_cnn(): 
    torch.manual_seed(1); return joint(Net(),Xtr,lambda o:o)
def build_mlp():
    torch.manual_seed(1)
    net = nn.Sequential(nn.Linear(200,256),nn.GELU(),nn.Linear(256,256),nn.GELU(),nn.Linear(256,30))
    p = joint(net,flat(Xtr),lambda o:(o[:,:5],o[:,5:].view(-1,5,5))); return lambda A: p(flat(A))
builders = {"CNN 1D":build_cnn,"MLP":build_mlp,
    "LightGBM":lambda: per_class(lambda: lgb.LGBMRegressor(n_estimators=300,learning_rate=0.05,n_jobs=2,verbose=-1),multi=False),
    "Random forest":lambda: per_class(lambda: RandomForestRegressor(100,max_features=0.3,n_jobs=2,random_state=0)),
    "k-NN (k=10)":lambda: per_class(lambda: KNeighborsRegressor(10,weights="distance")),
    "Regresi ridge":lambda: per_class(lambda: Ridge(1.0))}
for name,b in builders.items():
    f = f".cache/eisdl2/cmp/reg_{name}.npz"
    if os.path.exists(f): continue
    t = time.time(); pred = b(); tfit = time.time()-t
    out = {c:(pred(Xt[c])*ps[None]+pm[None]) for c in ["clean","known"]}
    np.savez_compressed(f,tfit=tfit,**out); print(name,"fit %.0f s"%tfit,flush=True)

# %% [python] List variables and check the parameter transform
print(sorted(k for k,v in globals().items() if not k.startswith("_") and isinstance(v,(np.ndarray,dict)) and k not in ("In","Out")))
print(ytr[:3], Ptr[:3]); print(scaled(Ptr[:3],ytr[:3]))

# %% [python] Find the test-set true parameters
print(type(tests), list(tests.keys()), [type(v).__name__ + str(len(v)) for v in tests.values()])
t = tests["clean"]; print([np.shape(a) for a in t])
print("P", np.shape(P), "P4", np.shape(P4), "T", np.shape(T))

# %% [python] Score parameter estimates and the CNN ensemble reference
lp = np.array([[ (LOGP[c][j] if j<NPAR[c] else 0) for j in range(5)] for c in range(5)],bool)
def errs(pred_q,c):
    Ztrue,Ptrue,y = tests[c]
    q = pred_q[np.arange(len(y)),y]
    est = np.where(lp[y], 10.0**np.clip(q,-15,15), q)
    valid = np.arange(5)[None,:] < np.array(NPAR)[y][:,None]
    e = np.where(valid, np.abs(est-Ptrue)/np.where(Ptrue==0,1,np.abs(Ptrue))*100, np.nan)
    return np.nanmedian(e), 100*(np.nanmax(e,1)>20).mean(), y, np.nanmax(e,1)>20, e
reg_names = ["CNN 1D","MLP","Random forest","LightGBM","k-NN (k=10)","Regresi ridge"]
rows = []
for n in reg_names:
    r = np.load(f".cache/eisdl2/cmp/reg_{n}.npz"); d = dict(metode=n)
    for c,lab in [("clean","bersih"),("known","gangguan_dikenal")]:
        med,fail,*_ = errs(r[c],c); d[f"median_galat_pct_{lab}"]=med; d[f"gagal_pct_{lab}"]=fail
    d["latih_detik"]=float(r["tfit"]); rows.append(d)
pr = pd.DataFrame(rows); pr.to_csv("results/perbandingan_ML_parameter.csv",index=False); print(pr.round(2).to_string(index=False))
# per-circuit median error, clean
for n in reg_names:
    y,e = errs(np.load(f".cache/eisdl2/cmp/reg_{n}.npz")["clean"],"clean")[2::2]
    print(n, [round(float(np.nanmedian(e[y==c])),1) for c in range(5)])

# ---- reference: 3-CNN ensemble with artefact augmentation (120k), same test sets ----
def ens_probs(X):
    s = 0
    for k in (1,2,3):
        net = Net(); net.load_state_dict(torch.load(f".cache/eisdl2/net_aug_{k}.pt")); net.eval()
        with torch.no_grad(): s = s + torch.cat([torch.softmax(net(torch.tensor(X[i:i+2000]))[0],1) for i in range(0,len(X),2000)]).numpy()
    return s/3
E = {c:ens_probs(Xt[c]) for c in Xt}; E["val"] = ens_probs(Xv)

def svm_margin(p):
    q = np.sort(np.log(np.clip(p.astype(float),1e-300,None)),1); return (q[:,-1]-q[:,-2])/3
def coverage(sc_val,sc_test,conf):
    cv = conf(sc_val); ok = sc_val.argmax(1)==yv
    order = np.argsort(-cv,kind="stable"); acc = np.cumsum(ok[order])/np.arange(1,len(yv)+1)
    good = np.where(acc>=0.99)[0]
    if len(good)==0: return 0.0, np.nan
    thr = cv[order][good[-1]]; m = conf(sc_test)>=thr
    return float(m.mean()), float((sc_test.argmax(1)==yt)[m].mean())
mx = lambda p: p.max(1)
for i,row in cl.iterrows():
    n = row.metode; r = R[n]
    a,b = coverage(r["val"],r["clean"], svm_margin if n.startswith("SVM") else mx)
    print(n,"coverage",round(a,4),"acc",round(b,4),"(before",round(row.porsi_dijawab_99,4),")")
    cl.loc[i,"porsi_dijawab_99"]=a; cl.loc[i,"akurasi_dijawab"]=b
a,b = coverage(E["val"],E["clean"],mx)
ref = dict(metode="Ensemble 3 CNN (120 ribu latih)", **{f"akurasi_{c}":(E[c].argmax(1)==yt).mean() for c in Xt},
           akurasi_kasus_sulit=(E["clean"].argmax(1)==yt)[hard].mean(), porsi_dijawab_99=a, akurasi_dijawab=b)
print(ref)
cl_all = pd.concat([cl,pd.DataFrame([ref])],ignore_index=True)
cl_all.to_csv("results/perbandingan_ML_klasifikasi.csv",index=False)
print(cl_all.round(4).to_string(index=False))

# %% [python] Draw the model comparison figure
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
exec(open(os.environ["CS_PLUGINS"]+"/claude-science/skills/sci-core-figure-style/kernel.py","rb").read()); apply_figure_style()
def wilson(p,n=15000,z=1.96):
    c = (p+z*z/(2*n))/(1+z*z/n); h = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n); return p-(c-h), (c+h)-p
order = ["CNN 1D","MLP","XGBoost","LightGBM","CatBoost","Random forest","SVM RBF (20 ribu)","k-NN (k=15)","Regresi logistik"]
C = cl.set_index("metode").loc[order]; Q = pr.set_index("metode")
porder = ["CNN 1D","MLP","LightGBM","Random forest","k-NN (k=10)","Regresi ridge"]
# Shows: Perbandingan model EIS: akurasi rangkaian, porsi dijawab pada akurasi 99%, dan galat parameter. CNN 1D: 95,7% dan 90,6%; median galat terkecil MLP (2,2%), spektrum gagal tersedikit CNN (19%).
# Methods:
# 1. Semua model dilatih pada 50.000 spektrum simulasi yang sama tanpa penyetelan hiperparameter; SVM hanya 20.000.
# 2. Diuji pada 15.000 spektrum simulasi baru tanpa gangguan instrumen.
# 3. a: akurasi jenis rangkaian dengan interval Wilson 95%.
# 4. b: porsi spektrum dijawab bila ambang keyakinan dipilih pada data validasi agar akurasinya minimal 99%.
# 5. c: rangkaian dianggap diketahui; median galat mutlak semua parameter dan persentase spektrum dengan parameter meleset lebih dari 20%.
fig,ax = plt.subplots(1,3,figsize=(7.2,3.0),layout="constrained",gridspec_kw={"width_ratios":[1,1,1.15]})
yy = np.arange(len(order)); col = ["#B5452A" if n=="CNN 1D" else "#5F5F5F" for n in order]
for i,n in enumerate(order):
    p = C.akurasi_clean[n]; lo,hi = wilson(p)
    ax[0].errorbar(100*p,i,xerr=[[100*lo],[100*hi]],fmt="o",ms=4.5,color=col[i],capsize=2)
    ax[1].plot(100*C.porsi_dijawab_99[n],i,"o",ms=4.5,color=col[i])
ax[0].set_yticks(yy,[n.replace(" (20 ribu)"," (20 rb)") for n in order]); ax[1].set_yticks(yy,[""]*len(order))
ax[0].set_xlim(74,100); ax[1].set_xlim(-5,100)
ax[0].set_title("Akurasi rangkaian"); ax[1].set_title("Dijawab (akurasi ≥99%)")
ax[0].set_xlabel("Akurasi (%)"); ax[1].set_xlabel("Spektrum dijawab (%)")
for a in ax[:2]: a.set_ylim(len(order)-0.5,-0.5); a.grid(axis="x",color="#E4E4E4",lw=0.6); a.set_axisbelow(True)
z = ax[2]
off = {"CNN 1D":(6,-8),"MLP":(5,2),"LightGBM":(6,0),"Random forest":(-30,-13),"k-NN (k=10)":(-30,-14),"Regresi ridge":(-52,6)}
for n in porder:
    x,y_ = Q.median_galat_pct_bersih[n], Q.gagal_pct_bersih[n]; cc = "#B5452A" if n=="CNN 1D" else "#5F5F5F"
    z.plot(x,y_,"o",ms=4.5,color=cc); z.annotate(n.split(" (")[0],(x,y_),xytext=off[n],textcoords="offset points",fontsize=7,color=cc)
z.set_xlim(0,11); z.set_ylim(0,72); z.set_title("Estimasi parameter"); z.set_xlabel("Median galat (%)"); z.set_ylabel("Spektrum gagal (%)")
z.grid(color="#E4E4E4",lw=0.6); z.set_axisbelow(True)
for a,l,dx in zip(ax,"abc",(-0.1,-0.06,-0.24)): panel_letter(a,l,dx=dx)
fig.savefig("results/perbandingan_ML.png")
check_figure(fig,"results/perbandingan_ML.png",final_width_in=7.2,min_pt=7); plt.close(fig)

# %% [python] Fix point labels in the comparison figure
cl_all.loc[cl_all.metode.str.startswith("SVM"),["porsi_dijawab_99","akurasi_dijawab"]] = np.nan
cl_all.to_csv("results/perbandingan_ML_klasifikasi.csv",index=False)
# Shows: Perbandingan model EIS: akurasi rangkaian, porsi dijawab pada akurasi 99%, dan galat parameter. CNN 1D: 95,7% dan 90,6%; median galat terkecil MLP (2,2%), spektrum gagal tersedikit CNN (19%).
# Methods:
# 1. Semua model dilatih pada 50.000 spektrum simulasi yang sama tanpa penyetelan hiperparameter; SVM hanya 20.000.
# 2. Diuji pada 15.000 spektrum simulasi baru tanpa gangguan instrumen.
# 3. a: akurasi jenis rangkaian dengan interval Wilson 95%.
# 4. b: porsi spektrum dijawab bila ambang keyakinan dipilih pada data validasi agar akurasinya minimal 99%; SVM tidak dinilai karena skornya bukan ukuran keyakinan yang layak.
# 5. c: rangkaian dianggap diketahui; median galat mutlak semua parameter dan persentase spektrum dengan parameter meleset lebih dari 20%.
fig,ax = plt.subplots(1,3,figsize=(7.2,3.0),layout="constrained",gridspec_kw={"width_ratios":[1,1,1.15]})
for i,n in enumerate(order):
    p = C.akurasi_clean[n]; lo,hi = wilson(p)
    ax[0].errorbar(100*p,i,xerr=[[100*lo],[100*hi]],fmt="o",ms=4.5,color=col[i],capsize=2)
    if n.startswith("SVM"): ax[1].text(2,i,"tidak dinilai",va="center",fontsize=7,color="#5F5F5F")
    else: ax[1].plot(100*C.porsi_dijawab_99[n],i,"o",ms=4.5,color=col[i])
ax[0].set_yticks(yy,[n.replace(" (20 ribu)"," (20 rb)") for n in order]); ax[1].set_yticks(yy,[""]*len(order))
ax[0].set_xlim(74,100); ax[1].set_xlim(-5,100)
ax[0].set_title("Akurasi rangkaian"); ax[1].set_title("Dijawab (akurasi ≥99%)")
ax[0].set_xlabel("Akurasi (%)"); ax[1].set_xlabel("Spektrum dijawab (%)")
for a in ax[:2]: a.set_ylim(len(order)-0.5,-0.5); a.grid(axis="x",color="#E4E4E4",lw=0.6); a.set_axisbelow(True)
z = ax[2]
off = {"CNN 1D":(6,-8),"MLP":(5,2),"LightGBM":(6,-2),"Random forest":(7,-7),"k-NN (k=10)":(-27,1),"Regresi ridge":(-52,6)}
for n in porder:
    x,y_ = Q.median_galat_pct_bersih[n], Q.gagal_pct_bersih[n]; cc = "#B5452A" if n=="CNN 1D" else "#5F5F5F"
    z.plot(x,y_,"o",ms=4.5,color=cc); z.annotate(n.split(" (")[0],(x,y_),xytext=off[n],textcoords="offset points",fontsize=7,color=cc)
z.set_xlim(0,11.5); z.set_ylim(0,72); z.set_title("Estimasi parameter"); z.set_xlabel("Median galat (%)"); z.set_ylabel("Spektrum gagal (%)")
z.grid(color="#E4E4E4",lw=0.6); z.set_axisbelow(True)
for a,l,dx in zip(ax,"abc",(-0.1,-0.12,-0.24)): panel_letter(a,l,dx=dx)
fig.savefig("results/perbandingan_ML.png")
check_figure(fig,"results/perbandingan_ML.png",final_width_in=7.2,min_pt=7); plt.close(fig)

# %% [python] Hyperparameter search: 12 trials per model
import os, time, json, numpy as np, torch, torch.nn as nn, pandas as pd
os.chdir(os.environ["CS_WORKDIR"]); torch.set_num_threads(2)
for d in ["tune","cmp_tuned"]: os.makedirs(".cache/eisdl2/"+d,exist_ok=True)
exec(open(".cache/eisdl2/sim.py").read())
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
import lightgbm as lgb, xgboost as xgb
from catboost import CatBoostClassifier

# ---- data: same train/validation/test seeds as before, plus a separate tuning-validation set ----
nz = np.load(".cache/eisdl2/norm.npz"); xm,xs = nz["xm"], nz["xs"]
def mixed(Z,rng):
    out = base_meas(Z,rng); m = rng.random(len(Z))<0.6; out[m] = known_artefacts(Z[m],rng); return out
def pack(Z): return ((feats(Z)-xm)/xs).astype(np.float32)
flat = lambda X: X.reshape(len(X),-1)
Z,Ptr,ytr = make(10000,21,mixed); Xtr = pack(Z)
val = [make(1500,101,"clean"), make(1500,102,"known")]
Xv = pack(np.concatenate([v[0] for v in val])); yv = np.concatenate([v[2] for v in val])
Z,Ps_,ys = make(1200,111,mixed); Xs = pack(Z)                      # tuning validation
tests = {c:make(3000,s,c) for c,s in [("clean",201),("known",202),("unseen",203)]}
Xt = {c:pack(t[0]) for c,t in tests.items()}; yt = tests["clean"][2]
sub = np.concatenate([np.arange(c*10000,c*10000+4000) for c in range(5)])   # 20 000 for the search
full = np.arange(len(ytr))
pm = np.zeros((5,5)); ps = np.ones((5,5)); Ttr = scaled(Ptr,ytr)
for c in range(5):
    T = Ttr[ytr==c,:NPAR[c]]; pm[c,:NPAR[c]] = T.mean(0); ps[c,:NPAR[c]] = T.std(0)
Tn = ((Ttr-pm[ytr])/ps[ytr]).astype(np.float32)
lp = np.array([[(LOGP[c][j] if j<NPAR[c] else 0) for j in range(5)] for c in range(5)],bool)
def perr(pred_n,Ptrue,y):                       # median abs % error, % spectra with any parameter >20 % off
    q = (pred_n*ps[None]+pm[None])[np.arange(len(y)),y]
    est = np.where(lp[y],10.0**np.clip(q,-15,15),q)
    valid = np.arange(5)[None,:] < np.array(NPAR)[y][:,None]
    e = np.where(valid,np.abs(est-Ptrue)/np.where(Ptrue==0,1,np.abs(Ptrue))*100,np.nan)
    return float(np.nanmedian(e)), float(100*(np.nanmax(e,1)>20).mean())

# ---- neural networks ----
class CNN(nn.Module):
    def __init__(s,w=1.0,k=5,drop=0.0):
        super().__init__()
        c1,c2,c3,h = int(32*w),int(64*w),int(96*w),int(192*w)
        blk = lambda i,o: nn.Sequential(nn.Conv1d(i,o,k,padding=k//2),nn.BatchNorm1d(o),nn.GELU(),nn.MaxPool1d(2))
        s.body = nn.Sequential(blk(4,c1),blk(c1,c2),blk(c2,c3),nn.Flatten(),nn.Linear(c3*6,h),nn.GELU(),nn.Dropout(drop))
        s.cls = nn.Linear(h,5); s.reg = nn.Sequential(nn.Linear(h,128),nn.GELU(),nn.Linear(128,25))
    def forward(s,x):
        z = s.body(x); return s.cls(z), s.reg(z).view(-1,5,5)
class MLP(nn.Module):
    def __init__(s,layers=2,hidden=256,drop=0.0):
        super().__init__(); m = []; i = 200
        for _ in range(layers): m += [nn.Linear(i,hidden),nn.GELU(),nn.Dropout(drop)]; i = hidden
        s.body = nn.Sequential(*m); s.out = nn.Linear(i,30)
    def forward(s,x):
        o = s.out(s.body(x.reshape(len(x),-1))); return o[:,:5], o[:,5:].view(-1,5,5)
def nn_fit(kind,cfg,idx):
    torch.manual_seed(1)
    net = CNN(cfg["width"],cfg["kernel"],cfg["drop"]) if kind=="CNN 1D" else MLP(cfg["layers"],cfg["hidden"],cfg["drop"])
    X = torch.tensor(Xtr[idx]); y = torch.tensor(ytr[idx]); T = torch.tensor(Tn[idx])
    mask = torch.tensor((np.arange(5)[None,:] < np.array(NPAR)[ytr[idx]][:,None]).astype(np.float32))
    B = cfg["batch"]; steps = len(idx)//B
    opt = torch.optim.AdamW(net.parameters(),2e-3,weight_decay=cfg["wd"])
    sch = torch.optim.lr_scheduler.OneCycleLR(opt,cfg["lr"],total_steps=steps*cfg["epochs"])
    for ep in range(cfg["epochs"]):
        perm = torch.randperm(len(idx))
        for k in range(steps):
            i = perm[k*B:(k+1)*B]; lg,rg = net(X[i]); loss = nn.functional.cross_entropy(lg,y[i])
            if cfg["wreg"]>0:
                r = rg[torch.arange(len(i)),y[i]]
                loss = loss + cfg["wreg"]*((r-T[i]).abs()*mask[i]).sum()/mask[i].sum()
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    net.eval()
    def pred(A):
        with torch.no_grad(): o = [net(torch.tensor(A[i:i+2000])) for i in range(0,len(A),2000)]
        return torch.softmax(torch.cat([a[0] for a in o]),1).numpy(), torch.cat([a[1] for a in o]).numpy()
    return pred

# ---- search spaces: first entry = setting used in the previous comparison ----
ch = lambda rng,v: v[int(rng.integers(len(v)))]
def lg(rng,a,b): return float(10**rng.uniform(np.log10(a),np.log10(b)))
def space(name,rng):
    if name in ("CNN 1D","MLP"):
        c = dict(lr=ch(rng,[1e-3,2e-3,3e-3,6e-3]),wd=lg(rng,1e-4,1e-1),batch=ch(rng,[128,256,512]),drop=ch(rng,[0.0,0.1,0.2]),wreg=ch(rng,[0.0,0.3,1.0]))
        if name=="CNN 1D": c.update(epochs=ch(rng,[14,20,30]),width=ch(rng,[0.5,1.0,1.5,2.0]),kernel=ch(rng,[3,5,7]))
        else: c.update(epochs=ch(rng,[14,20,30,40]),layers=ch(rng,[1,2,3,4]),hidden=ch(rng,[128,256,512]))
        return c
    if name=="XGBoost": return dict(n_estimators=ch(rng,[200,300,500,800]),learning_rate=lg(rng,.03,.3),max_depth=ch(rng,[3,4,6,8]),subsample=ch(rng,[.6,.8,1.0]),colsample_bytree=ch(rng,[.3,.6,1.0]),min_child_weight=ch(rng,[1,5,10]),reg_lambda=lg(rng,.1,10))
    if name in ("LightGBM","reg_LightGBM"): return dict(n_estimators=ch(rng,[200,300,500,800]),learning_rate=lg(rng,.02,.2),num_leaves=ch(rng,[15,31,63,127]),min_child_samples=ch(rng,[5,20,50]),colsample_bytree=ch(rng,[.3,.6,1.0]),reg_lambda=lg(rng,.01,10))
    if name=="CatBoost": return dict(iterations=ch(rng,[300,500,800]),learning_rate=lg(rng,.03,.3),depth=ch(rng,[4,6,8]),l2_leaf_reg=lg(rng,1,10))
    if name=="Random forest": return dict(n_estimators=ch(rng,[200,400]),max_features=ch(rng,["sqrt",0.1,0.3]),min_samples_leaf=ch(rng,[1,2,5]),max_depth=ch(rng,[None,20,30]))
    if name=="SVM RBF (20 ribu)": return dict(C=lg(rng,1,1000),gmul=lg(rng,.1,10))
    if name=="k-NN": return dict(n_neighbors=int(rng.integers(1,51)),weights=ch(rng,["uniform","distance"]),p=ch(rng,[1,2]))
    if name=="Regresi logistik": return dict(C=lg(rng,1e-3,1e3))
    if name=="reg_Random forest": return dict(n_estimators=ch(rng,[100,200]),max_features=ch(rng,[0.1,0.3,0.6]),min_samples_leaf=ch(rng,[1,2,5]))
    if name=="reg_k-NN": return dict(n_neighbors=int(rng.integers(1,41)),weights=ch(rng,["uniform","distance"]),p=ch(rng,[1,2]))
    if name=="reg_Regresi ridge": return dict(alpha=lg(rng,1e-4,1e2))
nnbase = dict(lr=3e-3,wd=1e-2,batch=256,drop=0.0,epochs=14)
DEF = {"CNN 1D":[dict(nnbase,width=1.0,kernel=5,wreg=0.0),dict(nnbase,width=1.0,kernel=5,wreg=1.0)],
 "MLP":[dict(nnbase,layers=2,hidden=256,wreg=0.0),dict(nnbase,layers=2,hidden=256,wreg=1.0)],
 "XGBoost":[dict(n_estimators=300,learning_rate=0.1,max_depth=6)],
 "LightGBM":[dict(n_estimators=300,learning_rate=0.05)],
 "CatBoost":[dict(iterations=500,depth=6)],
 "Random forest":[dict(n_estimators=200)],
 "SVM RBF (20 ribu)":[dict(C=10.0,gmul=1.0)],
 "k-NN":[dict(n_neighbors=15,weights="distance",p=2)],
 "Regresi logistik":[dict(C=1.0)],
 "reg_LightGBM":[dict(n_estimators=300,learning_rate=0.05)],
 "reg_Random forest":[dict(n_estimators=100,max_features=0.3,min_samples_leaf=1)],
 "reg_k-NN":[dict(n_neighbors=10,weights="distance",p=2)],
 "reg_Regresi ridge":[dict(alpha=1.0)]}
SEED = {n:i+1 for i,n in enumerate(DEF)}
NTRIAL = 12
def configs(name):
    rng = np.random.default_rng(SEED[name]); out = list(DEF[name])
    while len(out)<NTRIAL: out.append(space(name,rng))
    return out

def clf_fit(name,cfg,idx):
    X = flat(Xtr)[idx]; y = ytr[idx]
    if name=="SVM RBF (20 ribu)":
        return SVC(C=cfg["C"],gamma=cfg["gmul"]/(200*X.var()),cache_size=2000).fit(X,y)
    M = {"XGBoost":lambda: xgb.XGBClassifier(n_jobs=2,**cfg), "LightGBM":lambda: lgb.LGBMClassifier(n_jobs=2,verbose=-1,**cfg),
         "CatBoost":lambda: CatBoostClassifier(verbose=False,thread_count=2,allow_writing_files=False,**cfg),
         "Random forest":lambda: RandomForestClassifier(n_jobs=2,random_state=0,**cfg),
         "k-NN":lambda: KNeighborsClassifier(n_jobs=2,**cfg), "Regresi logistik":lambda: LogisticRegression(max_iter=1000,**cfg)}
    return M[name]().fit(X,y)
def reg_fit(name,cfg,idx):
    make_m = {"reg_LightGBM":lambda: lgb.LGBMRegressor(n_jobs=2,verbose=-1,**cfg), "reg_Random forest":lambda: RandomForestRegressor(n_jobs=2,random_state=0,**cfg),
              "reg_k-NN":lambda: KNeighborsRegressor(n_jobs=2,**cfg), "reg_Regresi ridge":lambda: Ridge(**cfg)}[name]
    models = []
    for c in range(5):
        i = idx[ytr[idx]==c]; A = flat(Xtr)[i]; T = Tn[i,:NPAR[c]]
        models.append([make_m().fit(A,T[:,j]) for j in range(NPAR[c])] if name=="reg_LightGBM" else [make_m().fit(A,T)])
    def pred(X,y):                              # true circuit given
        out = np.zeros((len(X),5,5))
        for c in range(5):
            m = y==c
            p = [mm.predict(flat(X[m])) for mm in models[c]]
            out[m,c,:NPAR[c]] = np.stack(p,1) if name=="reg_LightGBM" else p[0]
        return out
    return pred

T0 = time.time()
ORDER = ["MLP","k-NN","Regresi logistik","reg_Regresi ridge","reg_k-NN","CNN 1D","LightGBM","XGBoost","SVM RBF (20 ribu)","Random forest","CatBoost","reg_LightGBM","reg_Random forest"]
def search(name):
    f = f".cache/eisdl2/tune/{name}.json"
    log = json.load(open(f)) if os.path.exists(f) else []
    for i,cfg in enumerate(configs(name)):
        if i<len(log): continue
        t = time.time(); rec = dict(trial=i,cfg=cfg)
        if name in ("CNN 1D","MLP"):
            pr_,rg = nn_fit(name,cfg,sub)(Xs); rec["acc"] = float((pr_.argmax(1)==ys).mean())
            if cfg["wreg"]>0: rec["med"],rec["fail"] = perr(rg,Ps_,ys)
        elif name.startswith("reg_"):
            rec["med"],rec["fail"] = perr(reg_fit(name,cfg,sub)(Xs,ys),Ps_,ys)
        else:
            rec["acc"] = float((clf_fit(name,cfg,sub).predict(flat(Xs)).ravel()==ys).mean())
        rec["sec"] = time.time()-t; log.append(rec); json.dump(log,open(f,"w"))
        print(f"[{(time.time()-T0)/60:5.1f} min] {name} #{i} acc={rec.get('acc','-')} med={rec.get('med','-')} ({rec['sec']:.0f} s)",flush=True)
    return log
for n in ORDER:
    L = search(n)
    a = [r for r in L if "acc" in r]; m = [r for r in L if "med" in r]
    if a: b = max(a,key=lambda r:r["acc"]); print("BEST acc",n,b["trial"],round(b["acc"],4),"default",round(a[0]["acc"],4),b["cfg"],flush=True)
    if m: b = min(m,key=lambda r:r["med"]); print("BEST med",n,b["trial"],round(b["med"],3),"default",round(m[0]["med"],3),b["cfg"],flush=True)
print("search done in %.0f min"%((time.time()-T0)/60))

# %% [python] Refit tuned models on all 50,000 spectra
def best(name,key):
    L = json.load(open(f".cache/eisdl2/tune/{name}.json")); L = [r for r in L if key in r]
    return (max if key=="acc" else min)(L,key=lambda r:r[key])
def save_cls(name):
    f = f".cache/eisdl2/cmp_tuned/cls_{name}.npz"
    if os.path.exists(f): return
    cfg = best(name,"acc")["cfg"]; t = time.time()
    if name in ("CNN 1D","MLP"):
        p = nn_fit(name,cfg,full); score = lambda A: p(A)[0]
    else:
        idx = np.random.default_rng(0).choice(len(ytr),20000,replace=False) if name.startswith("SVM") else full
        m = clf_fit(name,cfg,idx)
        if name.startswith("SVM"):                # probabilities calibrated on the tuning-validation set
            m = CalibratedClassifierCV(FrozenEstimator(m),method="sigmoid").fit(flat(Xs),ys)
        score = lambda A: m.predict_proba(flat(A))
    tfit = time.time()-t; t = time.time()
    out = {"val":score(Xv)}
    for c in Xt: out[c] = score(Xt[c])
    tpred = (time.time()-t)/(len(Xv)+3*len(yt))*1000
    np.savez_compressed(f,tfit=tfit,tpred=tpred,**out)
    print(f"[{(time.time()-T0)/60:5.1f} min] {name}: fit {tfit:.0f} s, acc clean {(out['clean'].argmax(1)==yt).mean():.4f}",flush=True)
def save_reg(name):
    f = f".cache/eisdl2/cmp_tuned/reg_{name}.npz"
    if os.path.exists(f): return
    key = name if name in ("CNN 1D","MLP") else "reg_"+name
    cfg = best(key,"med")["cfg"]; t = time.time()
    if name in ("CNN 1D","MLP"):
        p = nn_fit(name,cfg,full); pred = lambda A,y: p(A)[1]
    else:
        pred = reg_fit(key,cfg,full)
    tfit = time.time()-t
    out = {c:pred(Xt[c],tests[c][2]) for c in ["clean","known"]}
    np.savez_compressed(f,tfit=tfit,**out)
    med,fail = perr(out["clean"],tests["clean"][1],yt)
    print(f"[{(time.time()-T0)/60:5.1f} min] reg {name}: fit {tfit:.0f} s, median {med:.2f} %, fail {fail:.1f} %",flush=True)
T0 = time.time()
for n in ["CNN 1D","MLP","k-NN","Regresi logistik","SVM RBF (20 ribu)","XGBoost","LightGBM","Random forest","CatBoost"]: save_cls(n)
for n in ["CNN 1D","MLP","k-NN","Regresi ridge","Random forest","LightGBM"]: save_reg(n)
print("refit done in %.0f min"%((time.time()-T0)/60))

# %% [python] Score tuned models against the untuned results
NAMES9 = ["CNN 1D","MLP","SVM RBF (20 ribu)","LightGBM","XGBoost","Random forest","CatBoost","k-NN","Regresi logistik"]
OLDKEY = {"k-NN":"k-NN (k=15)"}
P4 = tests["clean"][1]; hard = np.where(yt==4)[0]
hard = hard[(P4[hard,3]*P4[hard,4])/(P4[hard,1]*P4[hard,2]) < 2]; print("hard n",len(hard))
def coverage(sv,st_):
    cv = sv.max(1); ok = sv.argmax(1)==yv
    order = np.argsort(-cv,kind="stable"); acc = np.cumsum(ok[order])/np.arange(1,len(yv)+1)
    good = np.where(acc>=0.99)[0]
    if len(good)==0: return 0.0, np.nan
    m = st_.max(1)>=cv[order][good[-1]]
    return float(m.mean()), float((st_.argmax(1)==yt)[m].mean())
old = pd.read_csv("results/perbandingan_ML_klasifikasi.csv").set_index("metode")
rows = []
for n in NAMES9:
    r = np.load(f".cache/eisdl2/cmp_tuned/cls_{n}.npz"); o = old.loc[OLDKEY.get(n,n)]
    a,b = coverage(r["val"],r["clean"])
    rows.append(dict(metode=n, akurasi_sebelum=o.akurasi_clean, akurasi_sesudah=(r["clean"].argmax(1)==yt).mean(),
        akurasi_gangguan_dikenal=(r["known"].argmax(1)==yt).mean(), akurasi_gangguan_baru=(r["unseen"].argmax(1)==yt).mean(),
        kasus_sulit_sebelum=o.akurasi_kasus_sulit, kasus_sulit_sesudah=(r["clean"].argmax(1)==yt)[hard].mean(),
        dijawab99_sebelum=o.porsi_dijawab_99, dijawab99_sesudah=a, akurasi_dijawab=b, latih_detik=float(r["tfit"]), prediksi_ms=float(r["tpred"])))
tc = pd.DataFrame(rows); tc.to_csv("results/tuning_klasifikasi.csv",index=False); print(tc.round(4).to_string(index=False))

oldp = pd.read_csv("results/perbandingan_ML_parameter.csv").set_index("metode")
rows = []
for n,o_ in [("CNN 1D","CNN 1D"),("MLP","MLP"),("LightGBM","LightGBM"),("Random forest","Random forest"),("k-NN","k-NN (k=10)"),("Regresi ridge","Regresi ridge")]:
    r = np.load(f".cache/eisdl2/cmp_tuned/reg_{n}.npz"); o = oldp.loc[o_]; d = dict(metode=n)
    for c,lab,ol in [("clean","bersih","bersih"),("known","gangguan_dikenal","gangguan_dikenal")]:
        med,fail = perr(r[c],tests[c][1],tests[c][2])
        d[f"median_{lab}_sebelum"]=o[f"median_galat_pct_{ol}"]; d[f"median_{lab}_sesudah"]=med
        d[f"gagal_{lab}_sebelum"]=o[f"gagal_pct_{ol}"]; d[f"gagal_{lab}_sesudah"]=fail
    rows.append(d)
tp = pd.DataFrame(rows); tp.to_csv("results/tuning_parameter.csv",index=False); print(tp.round(2).to_string(index=False))

rows = []
for key in ORDER:
    for k,obj in [("acc","klasifikasi"),("med","parameter")]:
        L = json.load(open(f".cache/eisdl2/tune/{key}.json"))
        if not any(k in r for r in L): continue
        b = best(key,k); d0 = [r for r in L if k in r][0]
        rows.append(dict(model=key.replace("reg_",""), tugas=obj, percobaan=len([r for r in L if k in r]), skor_awal=d0[k], skor_terbaik=b[k], pengaturan=json.dumps(b["cfg"])))
hp = pd.DataFrame(rows); hp.to_csv("results/tuning_hiperparameter.csv",index=False); print(hp.drop(columns="pengaturan").round(4).to_string(index=False))

# %% [python] Draw before-and-after tuning figure
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
exec(open(os.environ["CS_PLUGINS"]+"/claude-science/skills/sci-core-figure-style/kernel.py","rb").read()); apply_figure_style()
C = tc.set_index("metode"); Q = tp.set_index("metode")
# Shows: Sebelum dan sesudah tuning, empat panel titik: akurasi rangkaian, spektrum dijawab pada akurasi 99%, median galat parameter, spektrum gagal. CNN 1D tetap teratas pada akurasi (95,7%); median galat terkecil kini LightGBM (2,1%).
# Methods:
# 1. Tiap model dicari hiperparameternya dengan 12 percobaan acak pada 20.000 spektrum latih, dinilai pada data validasi tersendiri.
# 2. Pengaturan terbaik dilatih ulang pada 50.000 spektrum (SVM tetap 20.000) dan diuji pada 15.000 spektrum simulasi tanpa gangguan.
# 3. Lingkaran kosong: sebelum tuning; lingkaran penuh: sesudah tuning.
# 4. Dijawab: ambang keyakinan dari data validasi agar akurasi minimal 99%; SVM sebelum tuning tidak dinilai.
# 5. Parameter: rangkaian dianggap diketahui; gagal berarti ada parameter meleset lebih dari 20%.
fig,ax = plt.subplots(2,2,figsize=(7.2,5.0),layout="constrained",gridspec_kw={"height_ratios":[9,6]})
def dumb(a,names,before,after,labels):
    for i,n in enumerate(names):
        col = "#B5452A" if n=="CNN 1D" else "#5F5F5F"; b,s = before[n],after[n]
        if np.isfinite(b):
            a.plot([b,s],[i,i],color=col,lw=1,zorder=1); a.plot(b,i,"o",ms=5,mfc="white",mec=col,zorder=2)
        a.plot(s,i,"o",ms=4,color=col,zorder=3)
    a.set_yticks(range(len(names)),labels); a.set_ylim(len(names)-0.5,-0.5); a.grid(axis="x",color="#E4E4E4",lw=0.6); a.set_axisbelow(True)
lab = [n.replace(" (20 ribu)"," (20 rb)") for n in NAMES9]; pn = ["CNN 1D","MLP","LightGBM","Random forest","k-NN","Regresi ridge"]
dumb(ax[0,0],NAMES9,100*C.akurasi_sebelum,100*C.akurasi_sesudah,lab)
dumb(ax[0,1],NAMES9,100*C.dijawab99_sebelum,100*C.dijawab99_sesudah,[""]*9)
dumb(ax[1,0],pn,Q.median_bersih_sebelum,Q.median_bersih_sesudah,pn)
dumb(ax[1,1],pn,Q.gagal_bersih_sebelum,Q.gagal_bersih_sesudah,[""]*6)
ax[0,0].set_xlim(74,100); ax[0,1].set_xlim(0,100); ax[1,0].set_xlim(0,10); ax[1,1].set_xlim(0,70)
for a,t,x in zip(ax.flat,["Akurasi rangkaian","Dijawab (akurasi ≥99%)","Median galat parameter","Spektrum gagal"],["Akurasi (%)","Spektrum dijawab (%)","Galat (%)","Spektrum gagal (%)"]):
    a.set_title(t); a.set_xlabel(x)
for a,l,dx in zip(ax.flat,"abcd",(-0.12,-0.07,-0.12,-0.07)): panel_letter(a,l,dx=dx)
h = [Line2D([],[],ls="",marker="o",mfc="white",mec="#5F5F5F",ms=5,label="Sebelum tuning"),Line2D([],[],ls="",marker="o",color="#5F5F5F",ms=4,label="Sesudah tuning")]
fig.legend(handles=h,loc="outside lower center",ncols=2,frameon=False)
fig.savefig("results/tuning_ML.png")
check_figure(fig,"results/tuning_ML.png",final_width_in=7.2,min_pt=7); plt.close(fig)

# ======================================================================
# NEW KERNEL: A separate Python from here: the variables above aren't in it.
# ======================================================================

# %% [python] Tune CNN+LSTM with 12 trials
import os, time, json, numpy as np, torch, torch.nn as nn, pandas as pd
os.chdir(os.environ["CS_WORKDIR"]); torch.set_num_threads(2)
exec(open(".cache/eisdl2/sim.py").read())

# ---- same data and seeds as the tuning run ----
nz = np.load(".cache/eisdl2/norm.npz"); xm,xs = nz["xm"], nz["xs"]
def mixed(Z,rng):
    out = base_meas(Z,rng); m = rng.random(len(Z))<0.6; out[m] = known_artefacts(Z[m],rng); return out
def pack(Z): return ((feats(Z)-xm)/xs).astype(np.float32)
Z,Ptr,ytr = make(10000,21,mixed); Xtr = pack(Z)
val = [make(1500,101,"clean"), make(1500,102,"known")]
Xv = pack(np.concatenate([v[0] for v in val])); yv = np.concatenate([v[2] for v in val])
Z,Ps_,ys = make(1200,111,mixed); Xs = pack(Z)
tests = {c:make(3000,s,c) for c,s in [("clean",201),("known",202),("unseen",203)]}
Xt = {c:pack(t[0]) for c,t in tests.items()}; yt = tests["clean"][2]
sub = np.concatenate([np.arange(c*10000,c*10000+4000) for c in range(5)]); full = np.arange(len(ytr))
pm = np.zeros((5,5)); ps = np.ones((5,5)); Ttr = scaled(Ptr,ytr)
for c in range(5):
    T = Ttr[ytr==c,:NPAR[c]]; pm[c,:NPAR[c]] = T.mean(0); ps[c,:NPAR[c]] = T.std(0)
Tn = ((Ttr-pm[ytr])/ps[ytr]).astype(np.float32)
lp = np.array([[(LOGP[c][j] if j<NPAR[c] else 0) for j in range(5)] for c in range(5)],bool)
def perr(pred_n,Ptrue,y):
    q = (pred_n*ps[None]+pm[None])[np.arange(len(y)),y]
    est = np.where(lp[y],10.0**np.clip(q,-15,15),q)
    valid = np.arange(5)[None,:] < np.array(NPAR)[y][:,None]
    e = np.where(valid,np.abs(est-Ptrue)/np.where(Ptrue==0,1,np.abs(Ptrue))*100,np.nan)
    return float(np.nanmedian(e)), float(100*(np.nanmax(e,1)>20).mean())

class CNN(nn.Module):
    def __init__(s,w=1.0,k=5,drop=0.0):
        super().__init__()
        c1,c2,c3,h = int(32*w),int(64*w),int(96*w),int(192*w)
        blk = lambda i,o: nn.Sequential(nn.Conv1d(i,o,k,padding=k//2),nn.BatchNorm1d(o),nn.GELU(),nn.MaxPool1d(2))
        s.body = nn.Sequential(blk(4,c1),blk(c1,c2),blk(c2,c3),nn.Flatten(),nn.Linear(c3*6,h),nn.GELU(),nn.Dropout(drop))
        s.cls = nn.Linear(h,5); s.reg = nn.Sequential(nn.Linear(h,128),nn.GELU(),nn.Linear(128,25))
    def forward(s,x):
        z = s.body(x); return s.cls(z), s.reg(z).view(-1,5,5)
class MLP(nn.Module):
    def __init__(s,layers=2,hidden=256,drop=0.0):
        super().__init__(); m = []; i = 200
        for _ in range(layers): m += [nn.Linear(i,hidden),nn.GELU(),nn.Dropout(drop)]; i = hidden
        s.body = nn.Sequential(*m); s.out = nn.Linear(i,30)
    def forward(s,x):
        o = s.out(s.body(x.reshape(len(x),-1))); return o[:,:5], o[:,5:].view(-1,5,5)
class CRNN(nn.Module):                      # convolutions, then a bidirectional LSTM along frequency
    def __init__(s,width=1.0,kernel=5,drop=0.0,npool=2,hidden=96,layers=1,readout="flat"):
        super().__init__()
        c1,c2 = int(32*width),int(64*width); k = kernel
        s.conv = nn.Sequential(nn.Conv1d(4,c1,k,padding=k//2),nn.BatchNorm1d(c1),nn.GELU(),nn.MaxPool1d(2),
                               nn.Conv1d(c1,c2,k,padding=k//2),nn.BatchNorm1d(c2),nn.GELU(),nn.MaxPool1d(2) if npool==2 else nn.Identity())
        s.lstm = nn.LSTM(c2,hidden,layers,batch_first=True,bidirectional=True); s.readout = readout
        L = 12 if npool==2 else 25
        n = 2*hidden*(L if readout=="flat" else 1)
        s.head = nn.Sequential(nn.Linear(n,192),nn.GELU(),nn.Dropout(drop))
        s.cls = nn.Linear(192,5); s.reg = nn.Sequential(nn.Linear(192,128),nn.GELU(),nn.Linear(128,25))
    def forward(s,x):
        o,(h,_) = s.lstm(s.conv(x).transpose(1,2))
        z = o.flatten(1) if s.readout=="flat" else (torch.cat([h[-2],h[-1]],1) if s.readout=="last" else o.mean(1))
        z = s.head(z); return s.cls(z), s.reg(z).view(-1,5,5)
def build(kind,cfg):
    if kind=="CNN 1D": return CNN(cfg["width"],cfg["kernel"],cfg["drop"])
    if kind=="MLP": return MLP(cfg["layers"],cfg["hidden"],cfg["drop"])
    return CRNN(**{k:cfg[k] for k in ["width","kernel","drop","npool","hidden","layers","readout"]})
def nn_fit(kind,cfg,idx,seed=1):
    torch.manual_seed(seed); net = build(kind,cfg)
    X = torch.tensor(Xtr[idx]); y = torch.tensor(ytr[idx]); T = torch.tensor(Tn[idx])
    mask = torch.tensor((np.arange(5)[None,:] < np.array(NPAR)[ytr[idx]][:,None]).astype(np.float32))
    B = cfg["batch"]; steps = len(idx)//B
    opt = torch.optim.AdamW(net.parameters(),2e-3,weight_decay=cfg["wd"])
    sch = torch.optim.lr_scheduler.OneCycleLR(opt,cfg["lr"],total_steps=steps*cfg["epochs"])
    for ep in range(cfg["epochs"]):
        perm = torch.randperm(len(idx))
        for k in range(steps):
            i = perm[k*B:(k+1)*B]; lg,rg = net(X[i]); loss = nn.functional.cross_entropy(lg,y[i])
            if cfg["wreg"]>0:
                r = rg[torch.arange(len(i)),y[i]]
                loss = loss + cfg["wreg"]*((r-T[i]).abs()*mask[i]).sum()/mask[i].sum()
            opt.zero_grad(); loss.backward()
            if kind=="CNN+LSTM": torch.nn.utils.clip_grad_norm_(net.parameters(),1.0)
            opt.step(); sch.step()
    net.eval()
    def pred(A):
        with torch.no_grad(): o = [net(torch.tensor(A[i:i+2000])) for i in range(0,len(A),2000)]
        return torch.softmax(torch.cat([a[0] for a in o]),1).numpy(), torch.cat([a[1] for a in o]).numpy()
    return pred

# ---- search: 2 default settings + 10 random, same protocol as the other networks ----
ch = lambda rng,v: v[int(rng.integers(len(v)))]
base = dict(lr=3e-3,wd=1e-2,batch=256,drop=0.0,epochs=14,width=1.0,kernel=5,npool=2,hidden=96,layers=1,readout="flat")
rng = np.random.default_rng(77); cfgs = [dict(base,wreg=0.0),dict(base,wreg=1.0)]
while len(cfgs)<12:
    cfgs.append(dict(lr=ch(rng,[1e-3,2e-3,3e-3,6e-3]),wd=float(10**rng.uniform(-4,-1)),batch=ch(rng,[128,256,512]),drop=ch(rng,[0.0,0.1,0.2]),
        wreg=ch(rng,[0.0,0.3,1.0]),epochs=ch(rng,[14,20,30]),width=ch(rng,[0.5,1.0,1.5]),kernel=ch(rng,[3,5,7]),
        npool=ch(rng,[1,2]),hidden=ch(rng,[64,96,128]),layers=ch(rng,[1,2]),readout=ch(rng,["flat","last","mean"])))
f = ".cache/eisdl2/tune/CNN+LSTM.json"
log = json.load(open(f)) if os.path.exists(f) else []
for i,cfg in enumerate(cfgs):
    if i<len(log): continue
    t = time.time(); pr_,rg = nn_fit("CNN+LSTM",cfg,sub)(Xs)
    rec = dict(trial=i,cfg=cfg,acc=float((pr_.argmax(1)==ys).mean()))
    if cfg["wreg"]>0: rec["med"],rec["fail"] = perr(rg,Ps_,ys)
    rec["sec"] = time.time()-t; log.append(rec); json.dump(log,open(f,"w"))
    print(f"#{i} acc={rec['acc']:.4f} med={rec.get('med','-')} ({rec['sec']:.0f} s)",flush=True)
print("search done")

# %% [python] Refit CNN, MLP, CNN+LSTM with three seeds
import shutil
os.makedirs(".cache/eisdl2/seeds",exist_ok=True)
def best(name,key):
    L = json.load(open(f".cache/eisdl2/tune/{name}.json")); L = [r for r in L if key in r]
    return (max if key=="acc" else min)(L,key=lambda r:r[key])
for n in ["CNN 1D","CNN+LSTM","MLP"]:
    for k in ["acc","med"]: b = best(n,k); print(n,k,"trial",b["trial"],round(b[k],4),b["cfg"])
# seed 1 of CNN and MLP was trained in the previous run: reuse it
for n in ["CNN 1D","MLP"]:
    shutil.copy(f".cache/eisdl2/cmp_tuned/cls_{n}.npz",f".cache/eisdl2/seeds/cls_{n}_1.npz")
    shutil.copy(f".cache/eisdl2/cmp_tuned/reg_{n}.npz",f".cache/eisdl2/seeds/reg_{n}_1.npz")
T0 = time.time()
for seed in [1,2,3]:
    for n in ["CNN 1D","MLP","CNN+LSTM"]:
        for task,key in [("cls","acc"),("reg","med")]:
            f = f".cache/eisdl2/seeds/{task}_{n}_{seed}.npz"
            if os.path.exists(f): continue
            t = time.time(); p = nn_fit(n,best(n,key)["cfg"],full,seed); tfit = time.time()-t
            if task=="cls":
                out = {"val":p(Xv)[0], **{c:p(Xt[c])[0] for c in Xt}}
                msg = "acc clean %.4f"%(out["clean"].argmax(1)==yt).mean()
            else:
                out = {c:p(Xt[c])[1] for c in ["clean","known"]}
                msg = "median %.2f %%, fail %.1f %%"%perr(out["clean"],tests["clean"][1],yt)
            np.savez_compressed(f,tfit=tfit,**out)
            print(f"[{(time.time()-T0)/60:5.1f} min] seed {seed} {n} {task}: {msg} (fit {tfit:.0f} s)",flush=True)
print("done")

# %% [python] Compare CNN, CNN+LSTM, MLP across seeds
P4 = tests["clean"][1]; hard = np.where(yt==4)[0]
hard = hard[(P4[hard,3]*P4[hard,4])/(P4[hard,1]*P4[hard,2]) < 2]
def coverage(sv,st_):
    cv = sv.max(1); ok = sv.argmax(1)==yv
    order = np.argsort(-cv,kind="stable"); acc = np.cumsum(ok[order])/np.arange(1,len(yv)+1)
    good = np.where(acc>=0.99)[0]
    if len(good)==0: return 0.0, np.nan
    m = st_.max(1)>=cv[order][good[-1]]
    return float(m.mean()), float((st_.argmax(1)==yt)[m].mean())
rows = []; prob = {}
for n in ["CNN 1D","CNN+LSTM","MLP"]:
    for s in [1,2,3]:
        r = dict(np.load(f".cache/eisdl2/seeds/cls_{n}_{s}.npz")); g = np.load(f".cache/eisdl2/seeds/reg_{n}_{s}.npz"); prob[n,s] = r
        a,b = coverage(r["val"],r["clean"]); med,fail = perr(g["clean"],tests["clean"][1],yt); medk,failk = perr(g["known"],tests["known"][1],tests["known"][2])
        rows.append(dict(metode=n,seed=s,akurasi=100*(r["clean"].argmax(1)==yt).mean(),akurasi_gangguan_dikenal=100*(r["known"].argmax(1)==yt).mean(),
            akurasi_gangguan_baru=100*(r["unseen"].argmax(1)==yt).mean(),kasus_sulit=100*(r["clean"].argmax(1)==yt)[hard].mean(),dijawab99=100*a,akurasi_dijawab=100*b,
            median_galat=med,spektrum_gagal=fail,median_galat_gangguan=medk,spektrum_gagal_gangguan=failk,latih_detik_klasifikasi=float(r["tfit"])))
d = pd.DataFrame(rows); d.to_csv("results/cnn_lstm_per_seed.csv",index=False); print(d.round(2).to_string(index=False))
g = d.drop(columns="seed").groupby("metode",sort=False).agg(["mean","min","max"]); print(g.T.round(2).to_string())
# 3-seed ensembles of each, and CNN combined with CNN+LSTM
def ens(keys): return {c:sum(prob[k][c] for k in keys)/len(keys) for c in ["val","clean"]}
for name,keys in [("ens CNN",[("CNN 1D",s) for s in (1,2,3)]),("ens CNN+LSTM",[("CNN+LSTM",s) for s in (1,2,3)]),("ens keduanya",[(m,s) for m in ("CNN 1D","CNN+LSTM") for s in (1,2,3)])]:
    e = ens(keys); a,b = coverage(e["val"],e["clean"])
    print(name,"acc %.2f hard %.1f answered %.2f at %.2f"%(100*(e["clean"].argmax(1)==yt).mean(),100*(e["clean"].argmax(1)==yt)[hard].mean(),100*a,100*b))
# paired bootstrap over test spectra of the seed-averaged accuracy difference CNN+LSTM - CNN
ok = {n:np.mean([prob[n,s]["clean"].argmax(1)==yt for s in (1,2,3)],0) for n in ["CNN 1D","CNN+LSTM","MLP"]}
rng = np.random.default_rng(0)
for other in ["CNN 1D","MLP"]:
    diff = 100*(ok["CNN+LSTM"]-ok[other]); bs = [diff[rng.integers(0,len(diff),len(diff))].mean() for _ in range(2000)]
    print("CNN+LSTM minus",other,"%.2f points, 95%% CI %.2f to %.2f (test sampling only)"%(diff.mean(),*np.percentile(bs,[2.5,97.5])))
nparam = lambda m: sum(p.numel() for p in m.parameters())
for n in ["CNN 1D","CNN+LSTM","MLP"]:
    net = build(n,best(n,"acc")["cfg"]); net.eval(); x = torch.tensor(Xt["clean"][:3000])
    t = time.time()
    with torch.no_grad(): net(x)
    print(n,"parameters",nparam(net),"inference ms/spectrum %.3f"%((time.time()-t)/3))

# %% [python] Uncertainty of the hard-case difference
diff = 100*(ok["CNN+LSTM"]-ok["CNN 1D"])[hard]
bs = [diff[rng.integers(0,len(diff),len(diff))].mean() for _ in range(5000)]
print("hard cases: CNN+LSTM minus CNN %.2f points, 95%% CI %.2f to %.2f, n=%d"%(diff.mean(),*np.percentile(bs,[2.5,97.5]),len(hard)))
print(pd.read_csv("results/CNN_vs_BIC.csv").to_string(index=False))

# ======================================================================
# NEW KERNEL: A separate Python from here: the variables above aren't in it.
# ======================================================================

# %% [python] Build ResNet, DenseNet, Inception and time them
import os, time, json, numpy as np, torch, torch.nn as nn, pandas as pd
os.chdir(os.environ["CS_WORKDIR"]); torch.set_num_threads(2)
exec(open(".cache/eisdl2/sim.py").read())
nz = np.load(".cache/eisdl2/norm.npz"); xm,xs = nz["xm"], nz["xs"]
def mixed(Z,rng):
    out = base_meas(Z,rng); m = rng.random(len(Z))<0.6; out[m] = known_artefacts(Z[m],rng); return out
def pack(Z): return ((feats(Z)-xm)/xs).astype(np.float32)
Z,Ptr,ytr = make(10000,21,mixed); Xtr = pack(Z)
val = [make(1500,101,"clean"), make(1500,102,"known")]
Xv = pack(np.concatenate([v[0] for v in val])); yv = np.concatenate([v[2] for v in val])
Z,Ps_,ys = make(1200,111,mixed); Xs = pack(Z)
tests = {c:make(3000,s,c) for c,s in [("clean",201),("known",202),("unseen",203)]}
Xt = {c:pack(t[0]) for c,t in tests.items()}; yt = tests["clean"][2]
sub = np.concatenate([np.arange(c*10000,c*10000+4000) for c in range(5)]); full = np.arange(len(ytr))
pm = np.zeros((5,5)); ps = np.ones((5,5)); Ttr = scaled(Ptr,ytr)
for c in range(5):
    T = Ttr[ytr==c,:NPAR[c]]; pm[c,:NPAR[c]] = T.mean(0); ps[c,:NPAR[c]] = T.std(0)
Tn = ((Ttr-pm[ytr])/ps[ytr]).astype(np.float32)
lp = np.array([[(LOGP[c][j] if j<NPAR[c] else 0) for j in range(5)] for c in range(5)],bool)
def perr(pred_n,Ptrue,y):
    q = (pred_n*ps[None]+pm[None])[np.arange(len(y)),y]
    est = np.where(lp[y],10.0**np.clip(q,-15,15),q)
    valid = np.arange(5)[None,:] < np.array(NPAR)[y][:,None]
    e = np.where(valid,np.abs(est-Ptrue)/np.where(Ptrue==0,1,np.abs(Ptrue))*100,np.nan)
    return float(np.nanmedian(e)), float(100*(np.nanmax(e,1)>20).mean())

# ---- 1D versions of ResNet, DenseNet, InceptionTime; same output heads as the other networks ----
class Heads(nn.Module):
    def make_head(s,channels,length,readout,drop):
        s.readout = readout; n = channels*(length if readout=="flat" else 1)
        s.head = nn.Sequential(nn.Linear(n,192),nn.GELU(),nn.Dropout(drop))
        s.cls = nn.Linear(192,5); s.reg = nn.Sequential(nn.Linear(192,128),nn.GELU(),nn.Linear(128,25))
    def out(s,z):
        z = z.flatten(1) if s.readout=="flat" else z.mean(2)
        z = s.head(z); return s.cls(z), s.reg(z).view(-1,5,5)
def cbn(i,o,k,stride=1): return nn.Sequential(nn.Conv1d(i,o,k,stride,padding=k//2,bias=False),nn.BatchNorm1d(o))
class Res(nn.Module):
    def __init__(s,i,o,k,stride):
        super().__init__(); s.a = cbn(i,o,k,stride); s.b = cbn(o,o,k); s.act = nn.GELU()
        s.skip = nn.Identity() if (i==o and stride==1) else cbn(i,o,1,stride)
    def forward(s,x): return s.act(s.b(s.act(s.a(x)))+s.skip(x))
class ResNet1D(Heads):
    def __init__(s,width=32,blocks=2,kernel=5,readout="flat",drop=0.0):
        super().__init__(); m = [cbn(4,width,kernel),nn.GELU()]; i = width
        for st_,o in enumerate([width,2*width,4*width]):
            for b in range(blocks): m.append(Res(i,o,kernel,2 if (b==0 and st_>0) else 1)); i = o
        s.body = nn.Sequential(*m); s.make_head(i,13,readout,drop)
    def forward(s,x): return s.out(s.body(x))
class DenseBlock(nn.Module):
    def __init__(s,i,g,n,k):
        super().__init__()
        s.layers = nn.ModuleList([nn.Sequential(nn.BatchNorm1d(i+j*g),nn.GELU(),nn.Conv1d(i+j*g,g,k,padding=k//2,bias=False)) for j in range(n)])
    def forward(s,x):
        for l in s.layers: x = torch.cat([x,l(x)],1)
        return x
class DenseNet1D(Heads):
    def __init__(s,growth=24,layers=4,kernel=5,readout="flat",drop=0.0):
        super().__init__(); m = [cbn(4,2*growth,kernel),nn.GELU()]; c = 2*growth
        for b in range(3):
            m.append(DenseBlock(c,growth,layers,kernel)); c += layers*growth
            if b<2: m += [nn.BatchNorm1d(c),nn.GELU(),nn.Conv1d(c,c//2,1,bias=False),nn.AvgPool1d(2)]; c //= 2
        m += [nn.BatchNorm1d(c),nn.GELU()]
        s.body = nn.Sequential(*m); s.make_head(c,12,readout,drop)
    def forward(s,x): return s.out(s.body(x))
class Inception(nn.Module):
    def __init__(s,i,f,kernels):
        super().__init__(); s.neck = nn.Conv1d(i,f,1,bias=False) if i>f else nn.Identity(); b = min(i,f)
        s.convs = nn.ModuleList([nn.Conv1d(b,f,k,padding=k//2,bias=False) for k in kernels])
        s.pool = nn.Sequential(nn.MaxPool1d(3,1,1),nn.Conv1d(i,f,1,bias=False))
        s.bn = nn.BatchNorm1d(4*f); s.act = nn.GELU()
    def forward(s,x):
        z = s.neck(x); return s.act(s.bn(torch.cat([c(z) for c in s.convs]+[s.pool(x)],1)))
class Inception1D(Heads):
    def __init__(s,filters=16,depth=6,kernels="3-9-19",readout="flat",drop=0.0):
        super().__init__(); ks = [int(v) for v in kernels.split("-")]; c = 4; s.mods = nn.ModuleList(); s.short = nn.ModuleList(); r = 4
        for d in range(depth):
            s.mods.append(Inception(c,filters,ks)); c = 4*filters
            if d%3==2: s.short.append(cbn(r,c,1)); r = c
        s.pool = nn.AvgPool1d(4); s.make_head(c,12,readout,drop)
    def forward(s,x):
        res = x; j = 0
        for d,m in enumerate(s.mods):
            x = m(x)
            if d%3==2: x = nn.functional.gelu(x+s.short[j](res)); res = x; j += 1
        return s.out(x if s.readout=="avg" else s.pool(x))
ARCH = {"ResNet":(ResNet1D,["width","blocks","kernel","readout","drop"]),
        "DenseNet":(DenseNet1D,["growth","layers","kernel","readout","drop"]),
        "InceptionTime":(Inception1D,["filters","depth","kernels","readout","drop"])}
def build(kind,cfg): C,keys = ARCH[kind]; return C(**{k:cfg[k] for k in keys})
def nn_fit(kind,cfg,idx,seed=1):
    torch.manual_seed(seed); net = build(kind,cfg)
    X = torch.tensor(Xtr[idx]); y = torch.tensor(ytr[idx]); T = torch.tensor(Tn[idx])
    mask = torch.tensor((np.arange(5)[None,:] < np.array(NPAR)[ytr[idx]][:,None]).astype(np.float32))
    B = cfg["batch"]; steps = len(idx)//B
    opt = torch.optim.AdamW(net.parameters(),2e-3,weight_decay=cfg["wd"])
    sch = torch.optim.lr_scheduler.OneCycleLR(opt,cfg["lr"],total_steps=steps*cfg["epochs"])
    for ep in range(cfg["epochs"]):
        perm = torch.randperm(len(idx))
        for k in range(steps):
            i = perm[k*B:(k+1)*B]; lg,rg = net(X[i]); loss = nn.functional.cross_entropy(lg,y[i])
            if cfg["wreg"]>0:
                r = rg[torch.arange(len(i)),y[i]]
                loss = loss + cfg["wreg"]*((r-T[i]).abs()*mask[i]).sum()/mask[i].sum()
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    net.eval()
    def pred(A):
        with torch.no_grad(): o = [net(torch.tensor(A[i:i+2000])) for i in range(0,len(A),2000)]
        return torch.softmax(torch.cat([a[0] for a in o]),1).numpy(), torch.cat([a[1] for a in o]).numpy()
    return pred
DEFARCH = {"ResNet":dict(width=32,blocks=2,kernel=5),"DenseNet":dict(growth=24,layers=4,kernel=5),"InceptionTime":dict(filters=16,depth=6,kernels="3-9-19")}
for n,c in DEFARCH.items():
    net = build(n,dict(c,readout="flat",drop=0.0)); net.train(); x = torch.tensor(Xtr[:256]); net(x)
    t = time.time()
    for i in range(8):
        lg,rg = net(torch.tensor(Xtr[i*256:(i+1)*256])); nn.functional.cross_entropy(lg,torch.tensor(ytr[i*256:(i+1)*256])).backward()
    per = (time.time()-t)/8
    print(f"{n}: {sum(p.numel() for p in net.parameters())} parameters, {per*1000:.0f} ms per batch; 14 epochs on 20k = {per*78*14:.0f} s, on 50k = {per*195*14:.0f} s; output",[tuple(a.shape) for a in net(x)])

# %% [python] Train five network architectures with equal settings
class CNN(nn.Module):
    def __init__(s,w=1.0,k=5,drop=0.0):
        super().__init__()
        c1,c2,c3,h = int(32*w),int(64*w),int(96*w),int(192*w)
        blk = lambda i,o: nn.Sequential(nn.Conv1d(i,o,k,padding=k//2),nn.BatchNorm1d(o),nn.GELU(),nn.MaxPool1d(2))
        s.body = nn.Sequential(blk(4,c1),blk(c1,c2),blk(c2,c3),nn.Flatten(),nn.Linear(c3*6,h),nn.GELU(),nn.Dropout(drop))
        s.cls = nn.Linear(h,5); s.reg = nn.Sequential(nn.Linear(h,128),nn.GELU(),nn.Linear(128,25))
    def forward(s,x):
        z = s.body(x); return s.cls(z), s.reg(z).view(-1,5,5)
class CRNN(nn.Module):
    def __init__(s,hidden=96):
        super().__init__()
        s.conv = nn.Sequential(nn.Conv1d(4,32,5,padding=2),nn.BatchNorm1d(32),nn.GELU(),nn.MaxPool1d(2),
                               nn.Conv1d(32,64,5,padding=2),nn.BatchNorm1d(64),nn.GELU(),nn.MaxPool1d(2))
        s.lstm = nn.LSTM(64,hidden,1,batch_first=True,bidirectional=True)
        s.head = nn.Sequential(nn.Linear(2*hidden*12,192),nn.GELU())
        s.cls = nn.Linear(192,5); s.reg = nn.Sequential(nn.Linear(192,128),nn.GELU(),nn.Linear(128,25))
    def forward(s,x):
        o,_ = s.lstm(s.conv(x).transpose(1,2)); z = s.head(o.flatten(1)); return s.cls(z), s.reg(z).view(-1,5,5)
MAKE = {"CNN":lambda: CNN(), "CNN+LSTM":lambda: CRNN()}
for n,c in DEFARCH.items(): MAKE[n] = (lambda n=n,c=c: build(n,dict(c,readout="flat",drop=0.0)))
def train_same(name,seed):
    torch.manual_seed(seed); net = MAKE[name]()
    X = torch.tensor(Xtr); y = torch.tensor(ytr); T = torch.tensor(Tn)
    mask = torch.tensor((np.arange(5)[None,:] < np.array(NPAR)[ytr][:,None]).astype(np.float32))
    B,E = 256,20; steps = len(ytr)//B
    opt = torch.optim.AdamW(net.parameters(),2e-3,weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt,3e-3,total_steps=steps*E)
    for ep in range(E):
        net.train(); perm = torch.randperm(len(ytr))
        for k in range(steps):
            i = perm[k*B:(k+1)*B]; lg,rg = net(X[i]); r = rg[torch.arange(len(i)),y[i]]
            loss = nn.functional.cross_entropy(lg,y[i]) + ((r-T[i]).abs()*mask[i]).sum()/mask[i].sum()
            opt.zero_grad(); loss.backward()
            if name=="CNN+LSTM": torch.nn.utils.clip_grad_norm_(net.parameters(),1.0)
            opt.step(); sch.step()
    net.eval()
    def pred(A):
        with torch.no_grad(): o = [net(torch.tensor(A[i:i+2000])) for i in range(0,len(A),2000)]
        return torch.softmax(torch.cat([a[0] for a in o]),1).numpy(), torch.cat([a[1] for a in o]).numpy()
    return pred, sum(p.numel() for p in net.parameters())
os.makedirs(".cache/eisdl2/arch",exist_ok=True)
P4 = tests["clean"][1]; hard = np.where(yt==4)[0]
hard = hard[(P4[hard,3]*P4[hard,4])/(P4[hard,1]*P4[hard,2]) < 2]
T0 = time.time()
for seed in [1,2]:
    for name in ["CNN","CNN+LSTM","ResNet","DenseNet","InceptionTime"]:
        f = f".cache/eisdl2/arch/{name}_{seed}.npz"
        if os.path.exists(f): continue
        t = time.time(); pred,npar = train_same(name,seed); tfit = time.time()-t
        t = time.time(); pv = pred(Xv)[0]; out = {c:pred(Xt[c]) for c in Xt}; tpred = (time.time()-t)/(len(Xv)+3*len(yt))*1000
        np.savez_compressed(f,tfit=tfit,tpred=tpred,npar=npar,val=pv,**{c:out[c][0] for c in Xt},**{"reg_"+c:out[c][1] for c in ["clean","known"]})
        med,fail = perr(out["clean"][1],tests["clean"][1],yt); ok = out["clean"][0].argmax(1)==yt
        print(f"[{(time.time()-T0)/60:5.1f} min] seed {seed} {name}: acc {100*ok.mean():.2f} hard {100*ok[hard].mean():.1f} median {med:.2f} fail {fail:.1f} (fit {tfit:.0f} s, {npar} par)",flush=True)
print("done")

# %% [python] Summarise the five architectures
def coverage(sv,st_):
    cv = sv.max(1); ok = sv.argmax(1)==yv
    order = np.argsort(-cv,kind="stable"); acc = np.cumsum(ok[order])/np.arange(1,len(yv)+1)
    good = np.where(acc>=0.99)[0]
    if len(good)==0: return 0.0, np.nan
    m = st_.max(1)>=cv[order][good[-1]]
    return float(m.mean()), float((st_.argmax(1)==yt)[m].mean())
names = ["CNN","CNN+LSTM","ResNet","DenseNet","InceptionTime"]
A = {(n,s):dict(np.load(f".cache/eisdl2/arch/{n}_{s}.npz")) for n in names for s in (1,2)}
rows = []
for (n,s),r in A.items():
    a,b = coverage(r["val"],r["clean"]); med,fail = perr(r["reg_clean"],tests["clean"][1],yt)
    rows.append(dict(arsitektur=n,seed=s,parameter_model=int(r["npar"]),akurasi=100*(r["clean"].argmax(1)==yt).mean(),
        akurasi_gangguan_dikenal=100*(r["known"].argmax(1)==yt).mean(),akurasi_gangguan_baru=100*(r["unseen"].argmax(1)==yt).mean(),
        kasus_sulit=100*(r["clean"].argmax(1)==yt)[hard].mean(),dijawab99=100*a,akurasi_dijawab=100*b,median_galat=med,spektrum_gagal=fail,
        latih_detik=float(r["tfit"]),prediksi_ms=float(r["tpred"])))
d = pd.DataFrame(rows).sort_values(["arsitektur","seed"]); d.to_csv("results/arsitektur_CNN.csv",index=False)
g = d.drop(columns="seed").groupby("arsitektur").mean().loc[names]; print(g.T.round(3).to_string())
rng = np.random.default_rng(0)
ok = {n:np.mean([A[n,s]["clean"].argmax(1)==yt for s in (1,2)],0) for n in names}
for n in names[1:]:
    for lab,idx in [("all",np.arange(len(yt))),("hard",hard)]:
        diff = 100*(ok[n]-ok["CNN"])[idx]; bs = [diff[rng.integers(0,len(diff),len(diff))].mean() for _ in range(2000)]
        print(n,"minus CNN",lab,"%.2f (95%% CI %.2f to %.2f)"%(diff.mean(),*np.percentile(bs,[2.5,97.5])))
for lab,members in [("ens ResNet+DenseNet+Inception",["ResNet","DenseNet","InceptionTime"])]:
    e = {c:sum(A[n,s][c] for n in members for s in (1,2))/(2*len(members)) for c in ["val","clean"]}
    a,b = coverage(e["val"],e["clean"]); o = e["clean"].argmax(1)==yt
    print(lab,"acc %.2f hard %.1f answered %.2f at %.2f"%(100*o.mean(),100*o[hard].mean(),100*a,100*b))

# %% [python] Run CNLS+BIC from ResNet and CNN starting points, then score abstention rules
import os, sys, time, importlib, pickle, numpy as np, pandas as pd
from multiprocessing import Pool
os.chdir(os.environ["CS_WORKDIR"])
src = open(".cache/eisdl2/sim.py").read().split("# ---- neural networks ----")[0]
src = src.split("def perr")[0] + '''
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
        r = (zmodel(c,[10**v[j] if LOGP[c][j] else v[j] for j in range(NPAR[c])])[0]-z)/np.abs(z); return np.concatenate([r.real,r.imag])
    s = least_squares(res,np.clip(init[:NPAR[c]],lb+1e-6,ub-1e-6),bounds=(lb,ub),max_nfev=150,x_scale="jac")
    v = s.x.copy()
    if c==4 and v[1]+v[2] > v[3]+v[4]: v[[1,2,3,4]] = v[[3,4,1,2]]
    return v, 100*np.log(2*s.cost/100)+NPAR[c]*np.log(100)
def job(a):
    z,init = a; out = [fit(c,z,init[c]) for c in range(5)]
    return np.array([o[1] for o in out]), [o[0] for o in out]
'''
open("eis_fit.py","w").write(src); sys.path.insert(0,os.getcwd())
import eis_fit; importlib.reload(eis_fit); from eis_fit import *
def mixed(Z,rng):
    out = base_meas(Z,rng); m = rng.random(len(Z))<0.6; out[m] = known_artefacts(Z[m],rng); return out
_,Ptr,ytr = make(10000,21,mixed)
pm = np.zeros((5,5)); ps = np.ones((5,5)); Ttr = scaled(Ptr,ytr)
for c in range(5):
    T = Ttr[ytr==c,:NPAR[c]]; pm[c,:NPAR[c]] = T.mean(0); ps[c,:NPAR[c]] = T.std(0)
yv = np.concatenate([make(1500,101,"clean")[2], make(1500,102,"known")[2]])
tests = {c:make(3000,s,c) for c,s in [("clean",201),("known",202),("unseen",203)]}; yt = tests["clean"][2]
P4 = tests["clean"][1]; hard = np.where(yt==4)[0]; hard = hard[(P4[hard,3]*P4[hard,4])/(P4[hard,1]*P4[hard,2]) < 2]
sub = np.random.default_rng(5).choice(15000,600,replace=False)
M = {}
for n in ["CNN","ResNet"]:
    A = [dict(np.load(f".cache/eisdl2/arch/{n}_{s}.npz")) for s in (1,2)]
    M[n] = {k:(A[0][k]+A[1][k])/2 for k in ["val","clean","known","unseen","reg_clean","reg_known"]}
def thr99(sv):
    cv = sv.max(1); ok = sv.argmax(1)==yv; o = np.argsort(-cv,kind="stable")
    acc = np.cumsum(ok[o])/np.arange(1,len(yv)+1); return cv[o][np.where(acc>=0.99)[0][-1]]
THR = {n:thr99(M[n]["val"]) for n in M}
SETS = [("acak, bersih","clean",sub),("acak, gangguan dikenal","known",sub),("acak, gangguan baru","unseen",sub),("dua busur, rasio <2","clean",hard)]
F = {}; t0 = time.time()
with Pool(2) as pool:
    for n in M:
        for lab,cnd,idx in SETS:
            init = np.repeat(pm[None],len(idx),0) if cnd=="unseen" else M[n]["reg_"+cnd][idx]*ps[None]+pm[None]
            F[n,lab] = pool.map(job,[(tests[cnd][0][i],init[k]) for k,i in enumerate(idx)],chunksize=20)
            print(f"{n} {lab}: {time.time()-t0:.0f} s",flush=True)
pickle.dump(dict(F=F,THR=THR),open(".cache/eisdl2/cnls_resnet.pkl","wb"))
def perr_one(c,v,Pt):
    est = np.array([10**v[j] if LOGP[c][j] else v[j] for j in range(NPAR[c])]); return np.abs(est/Pt[:NPAR[c]]-1)*100
rows = []; par = []
for n in M:
    for lab,cnd,idx in SETS:
        y = tests[cnd][2][idx]; pr = M[n][cnd][idx]; top = pr.argmax(1); conf = pr.max(1)>=THR[n]
        B = np.array([f[0] for f in F[n,lab]]); b = B.argmin(1); sB = np.sort(B,1); gap = sB[:,1]-sB[:,0]
        rules = {"tanpa abstensi, jaringan":(np.ones(len(y),bool),top),"tanpa abstensi, CNLS+BIC":(np.ones(len(y),bool),b),
                 "jaringan (ambang 99%)":(conf,top),"CNLS+BIC (selisih BIC ≥10)":(gap>=10,b),
                 "gabungan A: keduanya sepakat":(conf&(b==top),top),
                 "gabungan B: sepakat, atau BIC tegas bila jaringan ragu":((conf&(b==top))|(~conf&(gap>=10)),np.where(conf,top,b))}
        for r,(ans,pred) in rules.items():
            rows.append(dict(model=n,data=lab,aturan=r,n=len(idx),dijawab=ans.mean(),akurasi_dijawab=(pred==y)[ans].mean() if ans.any() else np.nan,salah_dijawab=int(((pred!=y)&ans).sum())))
        if cnd!="unseen":
            Pt = tests[cnd][1][idx]; rk = M[n]["reg_"+cnd][idx]*ps[None]+pm[None]
            for m_,E in [("jaringan saja",[perr_one(c,rk[k,c],Pt[k]) for k,c in enumerate(y)]),("jaringan + CNLS",[perr_one(c,F[n,lab][k][1][c],Pt[k]) for k,c in enumerate(y)])]:
                par.append(dict(model=n,data=lab,metode=m_,median_galat_pct=np.median(np.concatenate(E)),gagal_pct=100*np.mean([(e>20).any() for e in E])))
R = pd.DataFrame(rows); R.to_csv("results/ResNet_CNLS_abstensi.csv",index=False)
Pp = pd.DataFrame(par); Pp.to_csv("results/ResNet_CNLS_parameter.csv",index=False)
pd.set_option("display.width",250); print(R.round(3).to_string(index=False)); print(Pp.round(2).to_string(index=False))

# %% [python] Fix the residual (all 50 frequencies) and rerun CNLS+BIC with abstention
s = open("eis_fit.py").read().replace("for j in range(NPAR[c])])[0]-z)","for j in range(NPAR[c])])-z)")
open("eis_fit.py","w").write(s); importlib.reload(eis_fit); from eis_fit import *
# sanity check: fitting the true circuit from the true parameters must give a tiny residual and recover the values
z0 = tests["clean"][0][sub[0]]; c0 = tests["clean"][2][sub[0]]; P0 = tests["clean"][1][sub[0]]
v0,b0 = fit(c0, z0, scaled(P0[None],np.array([c0]))[0]*1.0+0.05)
print("check circuit",c0,"true",P0[:NPAR[c0]],"fitted",[10**v if LOGP[c0][j] else v for j,v in enumerate(v0)], "BIC",round(b0,1))
F = {}; t0 = time.time()
with Pool(2) as pool:
    for n in M:
        for lab,cnd,idx in SETS:
            init = np.repeat(pm[None],len(idx),0) if cnd=="unseen" else M[n]["reg_"+cnd][idx]*ps[None]+pm[None]
            F[n,lab] = pool.map(job,[(tests[cnd][0][i],init[k]) for k,i in enumerate(idx)],chunksize=20)
            print(f"{n} {lab}: {time.time()-t0:.0f} s",flush=True)
pickle.dump(dict(F=F,THR=THR),open(".cache/eisdl2/cnls_resnet.pkl","wb"))
rows = []; par = []
for n in M:
    for lab,cnd,idx in SETS:
        y = tests[cnd][2][idx]; pr = M[n][cnd][idx]; top = pr.argmax(1); conf = pr.max(1)>=THR[n]
        B = np.array([f[0] for f in F[n,lab]]); b = B.argmin(1); sB = np.sort(B,1); gap = sB[:,1]-sB[:,0]
        rules = {"tanpa abstensi, jaringan":(np.ones(len(y),bool),top),"tanpa abstensi, CNLS+BIC":(np.ones(len(y),bool),b),
                 "jaringan (ambang 99%)":(conf,top),"CNLS+BIC (selisih BIC ≥10)":(gap>=10,b),
                 "gabungan A: keduanya sepakat":(conf&(b==top),top),
                 "gabungan B: sepakat, atau BIC tegas bila jaringan ragu":((conf&(b==top))|(~conf&(gap>=10)),np.where(conf,top,b))}
        for r,(ans,pred) in rules.items():
            rows.append(dict(model=n,data=lab,aturan=r,n=len(idx),dijawab=ans.mean(),akurasi_dijawab=(pred==y)[ans].mean() if ans.any() else np.nan,salah_dijawab=int(((pred!=y)&ans).sum())))
        if cnd!="unseen":
            Pt = tests[cnd][1][idx]; rk = M[n]["reg_"+cnd][idx]*ps[None]+pm[None]
            for m_,E in [("jaringan saja",[perr_one(c,rk[k,c],Pt[k]) for k,c in enumerate(y)]),("jaringan + CNLS",[perr_one(c,F[n,lab][k][1][c],Pt[k]) for k,c in enumerate(y)])]:
                par.append(dict(model=n,data=lab,metode=m_,median_galat_pct=np.median(np.concatenate(E)),gagal_pct=100*np.mean([(e>20).any() for e in E])))
R = pd.DataFrame(rows); R.to_csv("results/ResNet_CNLS_abstensi.csv",index=False)
Pp = pd.DataFrame(par); Pp.to_csv("results/ResNet_CNLS_parameter.csv",index=False)
print(R.round(3).to_string(index=False)); print(Pp.round(2).to_string(index=False))
# paired difference ResNet vs CNN on the hard set, combined rule B, correct answers per spectrum
rng = np.random.default_rng(0)
def correctB(n):
    lab,cnd,idx = SETS[3]; y = tests[cnd][2][idx]; pr = M[n][cnd][idx]; top = pr.argmax(1); conf = pr.max(1)>=THR[n]
    B = np.array([f[0] for f in F[n,lab]]); b = B.argmin(1); sB = np.sort(B,1); gap = sB[:,1]-sB[:,0]
    ans = (conf&(b==top))|(~conf&(gap>=10)); pred = np.where(conf,top,b); return (ans&(pred==y)).astype(float), (ans&(pred!=y)).astype(float)
for k,nm in [(0,"correct answers"),(1,"wrong answers")]:
    d = 100*(correctB("ResNet")[k]-correctB("CNN")[k]); bs = [d[rng.integers(0,len(d),len(d))].mean() for _ in range(2000)]
    print("hard set, rule B, ResNet minus CNN,",nm,"%.1f points (95%% CI %.1f to %.1f)"%(d.mean(),*np.percentile(bs,[2.5,97.5])))

# ======================================================================
# NEW KERNEL: A separate Python from here: the variables above aren't in it.
# ======================================================================

# %% [python] Run the fitting benchmarks and full-system comparison with the trained Hua & Shen networks
def hs_init(Z):
    X = torch.tensor(hsn(Z)); out = np.repeat(pm[None],len(Z),0).copy()
    with torch.no_grad():
        for c in range(5): out[:,c,:NPAR[c]] = HSM[c](X).numpy()*ps[c,:NPAR[c]]+pm[c,:NPAR[c]]
    return out
RN = {k:(np.load(".cache/eisdl2/arch/ResNet_1.npz")[k]+np.load(".cache/eisdl2/arch/ResNet_2.npz")[k])/2 for k in ["val","clean","known","unseen","reg_clean","reg_known"]}
# how good is the Hua & Shen pre-fit itself (true circuit, clean test)?
Hc = hs_init(tests["clean"][0]); Tt = scaled(tests["clean"][1],yt)
print("Hua & Shen pre-fit, median |error| in log10 units per circuit:", [round(float(np.median(np.abs(Hc[yt==c,c,:NPAR[c]]-Tt[yt==c,:NPAR[c]]))),3) for c in range(5)])
T0 = time.time()
B = {}
with Pool(2) as pool:
    for lab,cnd,idx in SETS:
        Z,P,y = tests[cnd]; Zs = Z[idx]; H = hs_init(Zs)
        Rn = RN["reg_"+cnd][idx]*ps[None]+pm[None] if "reg_"+cnd in RN else None
        jobs = [(int(y[i]),Zs[k],scaled(P[i][None],np.array([y[i]]))[0][:NPAR[y[i]]],H[k,y[i]],None if Rn is None else Rn[k,y[i]],int(i)) for k,i in enumerate(idx)]
        B[lab] = pool.map(bench_job,jobs,chunksize=10)
        print(f"[{(time.time()-T0)/60:5.1f} min] benchmark {lab} done",flush=True)
pickle.dump(B,open(".cache/eisdl2/bench_hs.pkl","wb"))
rows = []
for lab,cnd,idx in SETS:
    Z,P,y = tests[cnd]; floor = np.array([b[2] for b in B[lab]])
    for name in B[lab][0][0]:
        mp = np.array([mape(int(y[i]),B[lab][k][0][name],Z[i]) for k,i in enumerate(idx)])
        pe = [np.abs(np.array(tov(int(y[i]),B[lab][k][0][name]))/P[i][:NPAR[y[i]]]-1)*100 for k,i in enumerate(idx)]
        rows.append(dict(data=lab,metode=name,n=len(idx),sukses_MAPE_1pct=100*(mp<0.01).mean(),sukses_MAPE_relatif=100*(mp<=1.05*floor+1e-4).mean(),
                         median_MAPE_pct=100*np.median(mp),median_galat_param_pct=np.median(np.concatenate(pe)),param_semua_dalam_20pct=100*np.mean([(e<=20).all() for e in pe]),
                         detik_per_spektrum=np.mean([b[1][name] for b in B[lab]])))
    rows.append(dict(data=lab,metode="(acuan: parameter sebenarnya)",n=len(idx),sukses_MAPE_1pct=100*(floor<0.01).mean(),median_MAPE_pct=100*np.median(floor)))
T1 = pd.DataFrame(rows); T1.to_csv("results/pembanding_terbitan_parameter.csv",index=False)
pd.set_option("display.width",250); print(T1.round(2).to_string(index=False))

cache = pickle.load(open(".cache/eisdl2/cnls_resnet.pkl","rb")); FR = cache["F"]
yv = np.concatenate([make(1500,101,"clean")[2], make(1500,102,"known")[2]])
cv = RN["val"].max(1); ok = RN["val"].argmax(1)==yv; o = np.argsort(-cv,kind="stable")
thr = cv[o][np.where(np.cumsum(ok[o])/np.arange(1,len(yv)+1)>=0.99)[0][-1]]
rows = []; KEEP = {}
with Pool(2) as pool:
    for lab,cnd,idx in SETS:
        Z,P,y = tests[cnd]; Zs = Z[idx]; yy = y[idx]; Hall = hs_init(Zs)
        Fh = pool.map(bic_job,[(Zs[k],Hall[k]) for k in range(len(idx))],chunksize=20)
        rng = np.random.default_rng(1)
        Fr = pool.map(bic_job,[(Zs[k],np.array([np.r_[rng.uniform(*SIMB[c]),np.zeros(5-NPAR[c])] for c in range(5)])) for k in range(len(idx))],chunksize=20)
        def summarise(name,ans,pred,vals):
            good = []
            for k in range(len(idx)):
                if ans[k] and pred[k]==yy[k]:
                    e = np.abs(np.array(tov(int(yy[k]),vals[k][int(yy[k])]))/P[idx[k]][:NPAR[yy[k]]]-1)*100; good.append((e<=20).all())
            rows.append(dict(data=lab,sistem=name,n=len(idx),dijawab=100*ans.mean(),rangkaian_benar_dari_dijawab=100*(pred==yy)[ans].mean(),
                             rangkaian_salah_diserahkan=int(((pred!=yy)&ans).sum()),param_dalam_20pct_dari_benar=100*np.mean(good) if good else np.nan))
            KEEP[lab,name] = ((pred==yy)&ans, (pred!=yy)&ans)
        for name,F_ in [("CNLS awal acak + BIC (klasik)",Fr),("Hua & Shen CNN pra-fit + CNLS + BIC",Fh)]:
            Bm = np.array([f[0] for f in F_]); summarise(name,np.ones(len(idx),bool),Bm.argmin(1),[f[1] for f in F_])
        Fn = FR["ResNet",lab]; Bm = np.array([f[0] for f in Fn]); b = Bm.argmin(1); sB = np.sort(Bm,1); gap = sB[:,1]-sB[:,0]
        pr = RN[cnd][idx]; top = pr.argmax(1); conf = pr.max(1)>=thr
        summarise("Kita, tanpa abstensi: ResNet + CNLS",np.ones(len(idx),bool),top,[f[1] for f in Fn])
        ans = (conf&(b==top))|(~conf&(gap>=10)); summarise("Kita: ResNet + CNLS + BIC + abstensi",ans,np.where(conf,top,b),[f[1] for f in Fn])
        print(f"[{(time.time()-T0)/60:5.1f} min] full system {lab} done",flush=True)
T2 = pd.DataFrame(rows); T2.to_csv("results/pembanding_terbitan_sistem.csv",index=False); print(T2.round(1).to_string(index=False))
pickle.dump(KEEP,open(".cache/eisdl2/system_keep.pkl","wb"))
rng = np.random.default_rng(0)
for lab,_,_ in SETS:
    d = KEEP[lab,"Kita: ResNet + CNLS + BIC + abstensi"][1].astype(float) - KEEP[lab,"Hua & Shen CNN pra-fit + CNLS + BIC"][1].astype(float)
    bs = [d[rng.integers(0,len(d),len(d))].mean() for _ in range(2000)]
    print(lab,"wrong circuits handed over, ours minus Hua&Shen+BIC: %.1f points (95%% CI %.1f to %.1f)"%(100*d.mean(),*(100*np.percentile(bs,[2.5,97.5]))))

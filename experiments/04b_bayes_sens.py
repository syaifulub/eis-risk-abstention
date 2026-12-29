
import os, sys, time, pickle, json, numpy as np
os.environ["XLA_FLAGS"]="--xla_force_host_platform_device_count=1"
import jax, jax.numpy as jnp, numpyro, numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
from numpyro.infer.util import log_likelihood
jax.config.update("jax_enable_x64", True)
W = os.environ.get("CS_WORKDIR", "."); C = W + "/.cache/opendata/"; sys.path.insert(0, W)
import bat
part, nparts = int(sys.argv[1]), int(sys.argv[2]); PSD=float(sys.argv[3]); TAG=sys.argv[4]
df = pickle.load(open(C+"tum_records.pkl","rb")); FT = pickle.load(open(C+"tum_fits.pkl","rb"))
tr = np.load(C+"tum_train.npz", allow_pickle=True); LO, HI = tr["LO"], tr["HI"]
sub = np.load(C+"bayes_subset.npy")[:50][part::nparts]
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
        if bat.LIN[k, j]: vs.append(numpyro.sample(f"p{j}", dist.TruncatedNormal(x0[j], 0.2*PSD, low=lo[j], high=hi[j])))
        else: vs.append(numpyro.sample(f"p{j}", dist.Normal(x0[j], PSD)))
    sig = numpyro.sample("sig", dist.HalfNormal(0.05)); z = zj(k, vs, w)
    numpyro.sample("obs_r", dist.Normal(z.real/az, sig), obs=zr/az)
    numpyro.sample("obs_i", dist.Normal(z.imag/az, sig), obs=zi/az)
out = open(C+f"bayes_sens_{TAG}_part{part}.jsonl","a")
done = set()
try:
    for l in open(C+f"bayes_sens_{TAG}_part{part}.jsonl"): done.add(json.loads(l)["i"])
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

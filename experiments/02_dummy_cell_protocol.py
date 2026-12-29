# 02_dummy_cell_protocol: code as it was run, cell by cell (see README).
# Cells that raised an error are left out. 'NEW KERNEL' marks where variables were reset.


# %% [python] Rehearse the dummy-cell test on virtual instrument files
import os, glob, numpy as np, torch, pandas as pd
from scipy.optimize import least_squares
os.chdir(os.environ["CS_WORKDIR"]); torch.set_num_threads(2)
print("uploads:", sorted(os.path.basename(f)[:60] for f in glob.glob("data/uploads/*")))
exec(open(".cache/eisdl2/sim.py").read())
nz = np.load(".cache/eisdl2/norm.npz"); xm,xs,pm,ps = [nz[k] for k in ["xm","xs","pm","ps"]]
NETS = []
for s in [1,2,3]:
    n = Net(); n.load_state_dict(torch.load(f".cache/eisdl2/net_aug_{s}.pt")); n.eval(); NETS.append(n)
THRESHOLD = 0.7495          # printed by the evaluation run (ensemble with artefacts, mixed validation)

# ---- 1) virtual dummy-cell files, written the way an instrument export would look ----
DUM = {"D1":("100 + 1 uF",0,[100,1e-6],[1,5]),
       "D2":("100 + (10k||1uF)",1,[100,1e4,1e-6],[1,1,5]),
       "D3":("100 + (1k||100nF) + (1k||10uF)",4,[100,1e3,1e-7,1e3,1e-5],[1,1,5,1,5]),
       "D4":("100 + (1k||1uF) + (1k||2.2uF)",4,[100,1e3,1e-6,1e3,2.2e-6],[1,1,5,1,5]),
       "D5":("100 + (1k||1uF) + (1k||1.5uF)",4,[100,1e3,1e-6,1e3,1.5e-6],[1,1,5,1,5])}
os.makedirs("results/gladi_dummy", exist_ok=True)
rng = np.random.default_rng(2026); f_inst = np.logspace(5,0,51); w = 2*np.pi*f_inst   # 10 points/decade, high to low
TRUE = {}
for key,(label,c,nom,tol) in DUM.items():
    real = [v*(1+rng.uniform(-t,t)/100) for v,t in zip(nom,tol)]; TRUE[key] = real     # one physical part, same in all repeats
    for rep in range(1,6):
        Z = zmodel(c,[np.array([v]) for v in real],w)[0]
        Z = Z + 1j*w*1e-6; Z = Z/(1+1j*w*5e-11*Z); Z = Z/(1+1j*f_inst/5e6)          # lead L, stray C, phase delay
        Z = Z*(1+0.02*np.exp(-0.5*(np.log10(f_inst/50)/0.06)**2)*np.exp(1j*rng.uniform(0,2*np.pi)))  # 50 Hz pickup
        Z = Z*(1+0.005*(rng.standard_normal(51)+1j*rng.standard_normal(51)))
        pd.DataFrame({"freq_Hz":f_inst,"Zreal_ohm":Z.real,"minusZimag_ohm":-Z.imag}).to_csv(f"results/gladi_dummy/{key}_ulangan{rep}.csv",index=False)

# ---- 2) the analysis, reading only the files ----
def read(path):
    d = pd.read_csv(path).sort_values("freq_Hz"); f = d.freq_Hz.values; Z = d.Zreal_ohm.values - 1j*d.minusZimag_ohm.values
    if f[0] > 1.05 or f[-1] < 0.95e5: raise ValueError(path+": frequency range must cover 1 Hz to 100 kHz")
    lf = np.log10(f); mag = 10**np.interp(np.log10(F),lf,np.log10(np.abs(Z))); ph = np.interp(np.log10(F),lf,np.unwrap(np.angle(Z)))
    return f, Z, mag*np.exp(1j*ph)
def predict(Zg):
    X = torch.tensor((feats(Zg)-xm)/xs).float()
    with torch.no_grad():
        o = [n(X) for n in NETS]
    pr = sum(torch.softmax(a,1) for a,_ in o)/3; rg = sum(b for _,b in o)/3
    return pr.numpy(), rg.numpy()*ps[None]+pm[None]
RNG_SIM = [[(10,1e3),(1e-8,1e-4)],[(10,1e3),(1e2,1e5),(1e-8,1e-4)],[(10,1e3),(1e2,1e5),(1e-7,1e-4),(.6,.92)],
           [(10,1e3),(1e2,1e5),(1e-7,1e-4),(.75,1.0),(1e2,1e4)],[(10,1e3),(1e2,3e4),(1e-10,1e-5),(30,9e4),(2e-9,1e1)]]
def fit(c,w_,Z,init):
    lb = np.array([np.log10(a/10) if LOGP[c][j] else .4 for j,(a,b) in enumerate(RNG_SIM[c])])
    ub = np.array([np.log10(b*10) if LOGP[c][j] else 1. for j,(a,b) in enumerate(RNG_SIM[c])])
    model = lambda v: zmodel(c,[10**v[j] if LOGP[c][j] else v[j] for j in range(NPAR[c])],w_)
    res = lambda v: (lambda r: np.concatenate([r.real,r.imag]))((model(v)-Z)/np.abs(Z))
    s = least_squares(res,np.clip(init[:NPAR[c]],lb+1e-6,ub-1e-6),bounds=(lb,ub),x_scale="jac",max_nfev=200)
    N = 2*len(Z); v = s.x.copy()
    if c==4 and v[1]+v[2] > v[3]+v[4]: v[[1,2,3,4]] = v[[3,4,1,2]]
    val = [10**v[j] if LOGP[c][j] else v[j] for j in range(NPAR[c])]
    return val, N*np.log(2*s.cost/N)+NPAR[c]*np.log(N), 100*np.median(np.abs(model(v)-Z)/np.abs(Z))
PNAME = [["Rs","C"],["Rs","R","C"],["Rs","R","Q","n"],["Rs","R","Q","n","sigma"],["Rs","R1","C1","R2","C2"]]
rows = []; prow = []
for path in sorted(glob.glob("results/gladi_dummy/D?_ulangan?.csv")):
    key,rep = os.path.basename(path)[:-4].split("_ulangan"); f,Z,Zg = read(path); pr,rg = predict(Zg[None])
    fits = [fit(c,2*np.pi*f,Z,rg[0,c]) for c in range(5)]; top = int(pr[0].argmax()); b = int(np.argmin([x[1] for x in fits]))
    conf = float(pr[0,top]); answer = conf>=THRESHOLD and top==b
    rows.append(dict(dummy=key,ulangan=int(rep),CNN=NAMES[top],keyakinan=round(conf,3),fitting_BIC=NAMES[b],
        keputusan=NAMES[top] if answer else "abstain",benar=NAMES[DUM[key][1]],residual_pct=round(float(fits[top if answer else b][2]),2)))
    if answer and top==DUM[key][1]:
        for nm,est,nom in zip(PNAME[top],fits[top][0],DUM[key][2]): prow.append(dict(dummy=key,parameter=nm,nominal=nom,taksiran=float(est)))
det = pd.DataFrame(rows); det.to_csv("results/gladi_dummy_hasil.csv",index=False)
det["status"] = np.where(det.keputusan=="abstain","abstain",np.where(det.keputusan==det.benar,"benar","salah"))
summ = det.groupby(["dummy","status"]).size().unstack(fill_value=0); print(summ.to_string())
print(det[det.dummy.isin(["D5"])][["ulangan","CNN","keyakinan","fitting_BIC","keputusan","residual_pct"]].to_string(index=False))
print("median residual %% by dummy:", det.groupby("dummy").residual_pct.median().to_dict())
p = pd.DataFrame(prow).groupby(["dummy","parameter"],sort=False).agg(nominal=("nominal","first"),taksiran=("taksiran","median"),n=("taksiran","size")).reset_index()
p["beda_dari_nominal_pct"] = 100*(p.taksiran/p.nominal-1)
p["beda_dari_nilai_asli_pct"] = [100*(r.taksiran/TRUE[r.dummy][PNAME[DUM[r.dummy][1]].index(r.parameter)]-1) for r in p.itertuples()]
p.to_csv("results/gladi_dummy_parameter.csv",index=False); print(p.round(4).to_string(index=False))

# %% [python] Build the dummy-cell protocol notebook and run it end to end on rehearsal data
import os, io, sys, json, base64, contextlib, traceback
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
CELLS = []
def md(s): CELLS.append(("markdown", s.strip("\n")))
def code(s): CELLS.append(("code", s.strip("\n")))

md(r"""
# Protokol sel dummy untuk validasi identifikasi rangkaian ekuivalen EIS

Notebook ini dipakai **sebelum, selama, dan sesudah** pengukuran sel dummy. Isinya:

1. Pengaturan instrumen yang harus dicatat
2. Rancangan sel dummy dari komponen diskret: R-C seri, R-(R‖C), R-(R‖C)-(R‖C) dengan rasio konstanta waktu bertingkat, dan versi dengan induktor seri
3. Tangga RC bertingkat yang meniru elemen CPE
4. Sel elektrokimia ferri/ferrosianida (Randles dengan Warburg) sebagai uji plausibilitas
5. Matriks percobaan (run sheet) beserta perkiraan waktu ukur
6. Template file ukur dan file nilai komponen dari LCR meter
7. Spektrum yang diharapkan, dan desain mana yang termasuk "kasus sulit"
8. Gladi: file ukur virtual, supaya seluruh notebook bisa dijalankan sebelum ada data nyata
9. Pembacaan dan validasi file ukur
10. Estimasi tingkat noise alat dari ulangan (angka untuk pelatihan model)
11. Pemeriksaan label: fitting CNLS dibandingkan dengan nilai LCR meter
12. Pembagian set kalibrasi dan set uji

**Cara pakai.** Jalankan dari atas ke bawah. Dengan `MODE = "gladi"`, bagian 8 membuat file ukur virtual, jadi bagian 9–12 bisa dicoba sekarang. Setelah pengukuran nyata selesai, ubah ke `MODE = "nyata"`, isi `DATA_DIR` dengan folder file ukur, isi `komponen_LCR.csv` dengan nilai hasil LCR meter, lalu jalankan ulang.

Semua angka di bagian gladi adalah **simulasi**. Jangan dilaporkan sebagai hasil pengukuran.
""")
code(r"""
import os, glob, json
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.optimize import least_squares

OUT = "dummy_output"; os.makedirs(OUT, exist_ok=True)
MODE = "gladi"                      # ganti menjadi "nyata" setelah ada file ukur
DATA_DIR = os.path.join(OUT, "gladi_files") if MODE == "gladi" else "data_ukur"
rng = np.random.default_rng(2027)

E12 = np.array([1.0, 1.2, 1.5, 1.8, 2.2, 2.7, 3.3, 3.9, 4.7, 5.6, 6.8, 8.2])
def e12(x):
    # nilai deret E12 terdekat (dalam skala log)
    dec = 10 ** np.floor(np.log10(x)); c = np.r_[E12, 10.0]
    return float(c[np.argmin(np.abs(np.log(c) - np.log(x / dec)))] * dec)
def eng(x, unit):
    for f, p in [(1e-12, "p"), (1e-9, "n"), (1e-6, "µ"), (1e-3, "m"), (1, ""), (1e3, "k"), (1e6, "M")][::-1]:
        if abs(x) >= f: return f"{x / f:.3g} {p}{unit}"
    return f"{x:.3g} {unit}"
print("mode:", MODE, "| folder data:", DATA_DIR)
""")
md(r"""
## 1. Pengaturan instrumen (isi sebelum mengukur)

Catat semua nilai ini. Model akan memakainya, dan reviewer jurnal akan menanyakannya. Rentang ideal **0,1 Hz – 1 MHz**: batas bawah 0,1 Hz diperlukan untuk busur berfrekuensi rendah, batas atas 1 MHz agar induktansi seri terlihat. Kalau instrumen hanya sampai 100 kHz, bagian 2 akan menandai desain mana yang terpengaruh.
""")
code(r"""
INSTRUMEN = dict(
    model_instrumen="(isi: merek dan tipe potensiostat/impedance analyzer)",
    nomor_seri="(isi)",
    mode="potensiostatik, bias DC 0 V terhadap OCP (sel dummy: 0 V)",
    f_min_Hz=0.1, f_max_Hz=1e6, titik_per_dekade=10,
    amplitudo_mV=[10, 5, 20],          # 10 mV = kondisi dasar; 5 dan 20 mV untuk uji amplitudo
    kabel=["pendek (~10 cm)", "panjang (~1 m)"],
    konfigurasi_elektroda="2 elektroda (WE; CE dan RE dijadikan satu) untuk sel dummy",
    suhu_C=None,                        # isi suhu ruang tiap sesi
    ulangan_per_kondisi=5,
    sangkar_Faraday="(ya/tidak)",
    tanggal="(isi)", operator="(isi)",
)
json.dump(INSTRUMEN, open(os.path.join(OUT, "pengaturan_instrumen.json"), "w"), indent=2, ensure_ascii=False)
F_MIN, F_MAX, PPD = INSTRUMEN["f_min_Hz"], INSTRUMEN["f_max_Hz"], INSTRUMEN["titik_per_dekade"]
FREQ = np.logspace(np.log10(F_MAX), np.log10(F_MIN), int(round(np.log10(F_MAX / F_MIN) * PPD)) + 1)
print(f"{len(FREQ)} titik frekuensi dari {FREQ[0]:g} Hz sampai {FREQ[-1]:g} Hz")
""")
md(r"""
## 2. Rancangan sel dummy dari komponen diskret

Model umum: $Z = R_s + j\omega L + \frac{1}{j\omega C_s} + \sum_i \frac{R_i}{1 + j\omega R_i C_i}$.

| Kelompok | Rangkaian | Tujuan |
|---|---|---|
| A | R-C seri | kelas paling sederhana |
| B | R-(R‖C) | satu busur, frekuensi karakteristik digeser |
| C | R-(R‖C)-(R‖C) | **rasio konstanta waktu bertingkat**: 1,2; 1,5; 2,2; 3,3; 4,7; 10; 33; 100 (deret E12 terdekat dengan 1,5–2–3–5–10). Rasio kecil = kasus sulit |
| C' | sama, ukuran busur berbeda | rasio 2,2 dan 4,7 dengan R₂ = 470 Ω dan 2,2 kΩ |
| D | L-R-(R‖C) dan L-R-(R‖C)-(R‖C) | meniru kelas dengan induktansi; L = 1; 4,7; 10 µH |
| G | D1–D5 dari rancangan gladi sebelumnya | kesinambungan dengan rancangan awal |

Saran komponen: resistor film logam toleransi 1%. Kapasitor **film (polipropilena/poliester)**, bukan elektrolit; elektrolit punya ESR dan arus bocor yang membuat spektrum tidak ideal. Induktor berinti udara atau ferit dengan resistansi DC rendah; catat resistansi DC-nya.
""")
code(r"""
def z_model(spec, f):
    w = 2 * np.pi * np.asarray(f, float)
    Z = spec.get("Rs", 0.0) + 1j * w * spec.get("L", 0.0) + 0j
    if spec.get("Cs"): Z = Z + 1 / (1j * w * spec["Cs"])
    for R, C in spec.get("arcs", []): Z = Z + R / (1 + 1j * w * R * C)
    return Z

rows = []
def add(id_, kel, kelas, spec, catatan=""):
    rows.append(dict(id=id_, kelompok=kel, kelas=kelas, spec=spec, catatan=catatan))
add("A1", "A", "R-C", dict(Rs=100, Cs=1e-6)); add("A2", "A", "R-C", dict(Rs=1000, Cs=100e-9))
for j, C in enumerate([10e-9, 100e-9, 1e-6]): add(f"B{j+1}", "B", "R-(RC)", dict(Rs=100, arcs=[(1000, C)]))
R1, C1 = 1000.0, 100e-9
for j, r in enumerate([1.2, 1.5, 2.0, 3.0, 5.0, 10, 30, 100]):
    add(f"C{j+1}", "C", "R-(RC)-(RC)", dict(Rs=100, arcs=[(R1, C1), (R1, e12(r * C1))]), f"target rasio {r:g}")
for j, (R2, C2) in enumerate([(470, 470e-9), (2200, 100e-9), (470, 1e-6), (2200, 220e-9)]):
    add(f"C'{j+1}", "C'", "R-(RC)-(RC)", dict(Rs=100, arcs=[(R1, C1), (R2, C2)]), "ukuran busur berbeda")
for j, L in enumerate([1e-6, 4.7e-6, 10e-6]): add(f"D{j+1}", "D", "L-R-(RC)", dict(Rs=10, L=L, arcs=[(1000, 10e-9)]))
add("D4", "D", "L-R-(RC)-(RC)", dict(Rs=10, L=4.7e-6, arcs=[(1000, 10e-9), (1000, 33e-9)]))
add("G1", "G", "R-C", dict(Rs=100, Cs=1e-6), "D1 gladi lama"); add("G2", "G", "R-(RC)", dict(Rs=100, arcs=[(1e4, 1e-6)]), "D2 gladi lama")
add("G3", "G", "R-(RC)-(RC)", dict(Rs=100, arcs=[(1000, 100e-9), (1000, 10e-6)]), "D3 gladi lama")
add("G4", "G", "R-(RC)-(RC)", dict(Rs=100, arcs=[(1000, 1e-6), (1000, 2.2e-6)]), "D4 gladi lama")
add("G5", "G", "R-(RC)-(RC)", dict(Rs=100, arcs=[(1000, 1e-6), (1000, 1.5e-6)]), "D5 gladi lama")

def describe(r):
    s = r["spec"]; fc = [1 / (2 * np.pi * R * C) for R, C in s.get("arcs", [])]; taus = [R * C for R, C in s.get("arcs", [])]
    ratio = max(taus) / min(taus) if len(taus) == 2 else np.nan
    ok = all(F_MIN * 3 <= f <= F_MAX / 3 for f in fc)          # busur utuh di dalam jendela ukur
    ind = None
    if s.get("L"):
        z = z_model(s, [F_MAX]); ind = bool(z.imag[0] > 0)           # ekor induktif terlihat di f_max?
    parts = [f"Rs={eng(s['Rs'], 'Ω')}"] + ([f"L={eng(s['L'], 'H')}"] if s.get("L") else []) + ([f"Cs={eng(s['Cs'], 'F')}"] if s.get("Cs") else []) \
            + [f"({eng(R, 'Ω')} ‖ {eng(C, 'F')})" for R, C in s.get("arcs", [])]
    return dict(komponen=" + ".join(parts), fc_Hz=", ".join(f"{f:.3g}" for f in fc), rasio_tau=round(ratio, 3) if ratio == ratio else "",
                busur_dalam_jendela=ok, induktif_terlihat_di_fmax=ind)
DES = pd.DataFrame([{**{k: r[k] for k in ["id", "kelompok", "kelas"]}, **describe(r), "catatan": r["catatan"]} for r in rows])
SPEC = {r["id"]: r["spec"] for r in rows}
DES.to_csv(os.path.join(OUT, "rancangan_sel_dummy.csv"), index=False)
json.dump(SPEC, open(os.path.join(OUT, "rancangan_spec.json"), "w"), indent=1)
pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 80)
print(f"{len(DES)} sel dummy"); print(DES.drop(columns=["catatan"]).to_string(index=False))
bad = DES[(DES.busur_dalam_jendela == False)]
if len(bad): print("\nPerhatian: busur tidak utuh dalam jendela frekuensi untuk", list(bad.id))
""")
code(r"""
# Daftar belanja komponen (Bill of Materials). Jumlah dikali 2 karena tiap desain sebaiknya dirakit 2 buah fisik (lihat bagian 12).
COPIES = 2; bom = {}
for s in SPEC.values():
    items = [("R", s["Rs"])] + ([("L", s["L"])] if s.get("L") else []) + ([("C", s["Cs"])] if s.get("Cs") else []) \
            + [x for R, C in s.get("arcs", []) for x in [("R", R), ("C", C)]]
    for t, v in items: bom[(t, v)] = bom.get((t, v), 0) + COPIES
BOM = pd.DataFrame([dict(jenis={"R": "resistor film logam 1%", "C": "kapasitor film", "L": "induktor"}[t], nilai=eng(v, {"R": "Ω", "C": "F", "L": "H"}[t]), jumlah=n)
                    for (t, v), n in sorted(bom.items(), key=lambda a: (a[0][0], a[0][1]))])
BOM.to_csv(os.path.join(OUT, "daftar_komponen.csv"), index=False); print(BOM.to_string(index=False)); print("total komponen:", BOM.jumlah.sum())
""")
md(r"""
## 3. Tangga RC bertingkat yang meniru CPE

Elemen R‖CPE (ZARC) setara dengan sebaran kontinu konstanta waktu. Sebaran itu bisa didekati dengan beberapa cabang (R_i‖C_i) yang disusun seri, dengan nilai R_i diambil dari fungsi distribusi waktu relaksasi (DRT) analitik ZARC. Nilai dibulatkan ke deret E12, lalu tangga hasil pembulatan di-fit ulang dengan model R‖CPE untuk melihat eksponen n efektifnya.
""")
code(r"""
def zarc(f, R, tau0, n): return R / (1 + (2j * np.pi * np.asarray(f) * tau0) ** n)
def ladder(R=1000.0, tau0=1e-4, n=0.8, decades=2.0, per_dec=2):
    lt = np.log(tau0) + np.log(10) * np.arange(-decades, decades + 1e-9, 1 / per_dec); dlt = np.log(10) / per_dec
    g = (R / (2 * np.pi)) * np.sin((1 - n) * np.pi) / (np.cosh(n * (lt - np.log(tau0))) - np.cos((1 - n) * np.pi))
    Ri = g * dlt; Ri *= R / Ri.sum(); keep = Ri > 0.01 * R
    br = [(e12(r), e12(np.exp(t) / e12(r))) for r, t in zip(Ri[keep], lt[keep])]
    return br
def fit_zarc(f, Z, R0, tau0):
    def res(x):
        r = (zarc(f, 10 ** x[0], 10 ** x[1], x[2]) - Z) / np.abs(Z); return np.r_[r.real, r.imag]
    s = least_squares(res, [np.log10(R0), np.log10(tau0), 0.8], bounds=([-3, -12, 0.3], [9, 3, 1.0])); return s.x, np.mean(np.abs(s.fun))
fz = np.logspace(0, 6, 61); LAD = []
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
for k, n in enumerate([0.8, 0.7]):
    br = ladder(n=n); Zl = sum(R / (1 + 2j * np.pi * fz * R * C) for R, C in br); Zt = zarc(fz, 1000, 1e-4, n)
    x, err = fit_zarc(fz, Zl, 1000, 1e-4)
    print(f"target n={n}: {len(br)} cabang; hasil fit R‖CPE: R={10**x[0]:.0f} Ω, n_efektif={x[2]:.3f}, galat rata-rata {100*err:.2f}%")
    for i, (R, C) in enumerate(br): LAD.append(dict(target_n=n, cabang=i + 1, R=eng(R, "Ω"), C=eng(C, "F")))
    ax[k].plot(Zt.real, -Zt.imag, "k-", label=f"ZARC ideal, n={n}"); ax[k].plot(Zl.real, -Zl.imag, "o", ms=3, label="tangga RC (E12)")
    ax[k].set_xlabel("Z' (Ω)"); ax[k].set_ylabel("−Z'' (Ω)"); ax[k].set_aspect("equal"); ax[k].legend(frameon=False, fontsize=8)
fig.tight_layout(); plt.show()
pd.DataFrame(LAD).to_csv(os.path.join(OUT, "tangga_RC_peniru_CPE.csv"), index=False); print(pd.DataFrame(LAD).to_string(index=False))
""")
md(r"""
## 4. Sel elektrokimia ferri/ferrosianida: uji plausibilitas Randles + Warburg

**Larutan:** K₃[Fe(CN)₆] dan K₄[Fe(CN)₆] masing-masing 5 mM dalam KCl 0,1 M (atau PBS). Buat segar dan lindungi dari cahaya.
**Elektroda:** kerja Pt atau Au (dipoles alumina 0,05 µm, dibersihkan, dicek dengan CV), lawan kawat Pt, pembanding Ag/AgCl.
**Pengukuran:** pada potensial formal (OCP larutan ekuimolar), amplitudo 10 mV, 100 kHz – 0,1 Hz, 10 titik per dekade. Ulangi 5 kali, dan lakukan pada minimal 2 elektroda.
**Label:** rangkaian Randles R_s + (CPE ‖ (R_ct + W)). Labelnya **tidak sepasti komponen diskret**, jadi data ini dipakai sebagai uji plausibilitas: apakah model memilih Randles atau abstain, apakah fit-nya baik (galat < 3× noise alat), dan apakah ada ekor Warburg 45° pada frekuensi rendah.
""")
code(r"""
def randles(f, Rs, Rct, Q, n, sig):
    w = 2 * np.pi * np.asarray(f); zw = sig * (1 - 1j) / np.sqrt(w)
    return Rs + 1 / (Q * (1j * w) ** n + 1 / (Rct + zw))
fr = np.logspace(5, -1, 61); fig, ax = plt.subplots(figsize=(4.5, 3.6))
for Rct, lab in [(500, "R_ct 500 Ω"), (2000, "R_ct 2 kΩ"), (8000, "R_ct 8 kΩ")]:
    Z = randles(fr, 100, Rct, 5e-6, 0.9, 300); ax.plot(Z.real, -Z.imag, "-", label=lab)
ax.set_xlabel("Z' (Ω)"); ax.set_ylabel("−Z'' (Ω)"); ax.set_title("Perkiraan spektrum Randles + Warburg (nilai tipikal)", fontsize=9)
ax.legend(frameon=False, fontsize=8); fig.tight_layout(); plt.show()
""")
md(r"""
## 5. Matriks percobaan (run sheet)

- **Kondisi dasar** (10 mV, kabel pendek): semua desain, 5 ulangan.
- **Uji gangguan alat:** amplitudo 5 dan 20 mV serta kabel panjang, khusus kasus sulit (rasio < 5), kelompok D, dan G4/G5, masing-masing 3 ulangan.

Urutan ukur diacak supaya pergeseran suhu atau drift alat tidak berkorelasi dengan desain. Ikuti kolom `urutan`.
""")
code(r"""
def is_hard(r):
    try: return float(r.rasio_tau) < 5
    except (TypeError, ValueError): return False
runs = []
for r in DES.itertuples():
    for rep in range(1, 6): runs.append(dict(id=r.id, kelas=r.kelas, amplitudo_mV=10, kabel="pendek", ulangan=rep))
    if is_hard(r) or r.kelompok == "D" or r.id in ("G4", "G5"):
        for amp, cab in [(5, "pendek"), (20, "pendek"), (10, "panjang")]:
            for rep in range(1, 4): runs.append(dict(id=r.id, kelas=r.kelas, amplitudo_mV=amp, kabel=cab, ulangan=rep))
RUN = pd.DataFrame(runs); RUN["urutan"] = rng.permutation(len(RUN)) + 1; RUN = RUN.sort_values("urutan").reset_index(drop=True)
RUN["file"] = [f"{r.id.replace(chr(39), 'p')}_A{r.amplitudo_mV}_{r.kabel}_u{r.ulangan}.csv" for r in RUN.itertuples()]
RUN["suhu_C"] = ""; RUN["catatan"] = ""
# perkiraan waktu: tiap titik minimal 2 siklus atau 1 detik, ditambah 2 detik jeda
t_run = sum(max(2 / f, 1.0) + 2 for f in FREQ)
RUN.to_csv(os.path.join(OUT, "run_sheet.csv"), index=False)
print(f"{len(RUN)} spektrum direncanakan ({(RUN.amplitudo_mV.eq(10) & RUN.kabel.eq('pendek')).sum()} kondisi dasar)")
print(f"perkiraan {t_run/60:.1f} menit per spektrum, total sekitar {len(RUN)*t_run/3600:.1f} jam bersih (belum termasuk ganti sel)")
print(RUN.head(8).to_string(index=False))
""")
md(r"""
## 6. Template file

**File ukur** (satu file per spektrum, nama sesuai kolom `file` di run sheet): `freq_Hz, Zreal_ohm, minusZimag_ohm`. Kalau instrumen mengekspor Z'' (bukan −Z''), ubah `TANDA_IMAJINER` di bagian 9.

**`komponen_LCR.csv`**: satu baris per komponen per sel fisik. Ukur dengan LCR meter pada 1 kHz (catat frekuensi uji), sebelum komponen disolder atau dirakit.
""")
code(r"""
pd.DataFrame(dict(freq_Hz=[1e6, 7.94e5, "..."], Zreal_ohm=[100.2, 100.3, "..."], minusZimag_ohm=[-1.5, -1.1, "..."])).to_csv(os.path.join(OUT, "template_file_ukur.csv"), index=False)
lcr = []
for id_, s in SPEC.items():
    for sel in (1, 2):
        lcr.append(dict(id=id_, sel_fisik=sel, elemen="Rs", nominal=s["Rs"], terukur_LCR="", f_uji_LCR_Hz=1000))
        if s.get("L"): lcr.append(dict(id=id_, sel_fisik=sel, elemen="L", nominal=s["L"], terukur_LCR="", f_uji_LCR_Hz=1000))
        if s.get("Cs"): lcr.append(dict(id=id_, sel_fisik=sel, elemen="Cs", nominal=s["Cs"], terukur_LCR="", f_uji_LCR_Hz=1000))
        for i, (R, C) in enumerate(s.get("arcs", [])):
            lcr.append(dict(id=id_, sel_fisik=sel, elemen=f"R{i+1}", nominal=R, terukur_LCR="", f_uji_LCR_Hz=1000))
            lcr.append(dict(id=id_, sel_fisik=sel, elemen=f"C{i+1}", nominal=C, terukur_LCR="", f_uji_LCR_Hz=1000))
LCR_T = pd.DataFrame(lcr); LCR_T.to_csv(os.path.join(OUT, "template_komponen_LCR.csv"), index=False)
print(f"template komponen: {len(LCR_T)} baris"); print(LCR_T.head(6).to_string(index=False))
""")
md(r"""
## 7. Spektrum yang diharapkan dan "kasus sulit"

Untuk tiap desain dua busur, spektrum ideal di-fit dengan model **satu busur** (R-(R‖C) dan R-(R‖CPE)). Kalau galat fit satu busur lebih kecil dari ±3× tingkat noise alat, kedua busur praktis tidak bisa dibedakan: itulah kasus sulit. Tingkat noise memakai nilai dari bagian 10 bila sudah ada; kalau belum, dipakai 0,5%.
""")
code(r"""
SIGMA = 0.005
if os.path.exists(os.path.join(OUT, "estimasi_noise.json")): SIGMA = json.load(open(os.path.join(OUT, "estimasi_noise.json")))["sigma_dasar"]
def fit_one_arc(f, Z, cpe):
    def model(x):
        if cpe: return 10 ** x[0] + 10 ** x[1] / (1 + (2j * np.pi * f * 10 ** x[2]) ** x[3])
        return 10 ** x[0] + 10 ** x[1] / (1 + 2j * np.pi * f * 10 ** x[2])
    x0 = [np.log10(np.abs(Z[0])), np.log10(np.abs(Z[-1].real - Z[0].real) + 1e-9), np.log10(1 / (2 * np.pi * f[np.argmax(-Z.imag)]))] + ([0.85] if cpe else [])
    lo = [-3, -3, -12] + ([0.3] if cpe else []); hi = [9, 9, 3] + ([1.0] if cpe else [])
    s = least_squares(lambda x: (lambda r: np.r_[r.real, r.imag])((model(x) - Z) / np.abs(Z)), x0, bounds=(lo, hi))
    return np.sqrt(np.mean(s.fun ** 2))
idf = []
for r in DES.itertuples():
    s = SPEC[r.id]
    if len(s.get("arcs", [])) != 2 or s.get("L"): continue
    Z = z_model(s, FREQ); e1, e2 = fit_one_arc(FREQ, Z, False), fit_one_arc(FREQ, Z, True)
    idf.append(dict(id=r.id, rasio_tau=float(r.rasio_tau), galat_1busur_RC=e1, galat_1busur_CPE=e2, sulit=min(e1, e2) < 3 * SIGMA))
IDF = pd.DataFrame(idf).sort_values("rasio_tau"); IDF.to_csv(os.path.join(OUT, "keterbedaan_dua_busur.csv"), index=False)
print(f"noise yang dipakai: {100*SIGMA:.2f}%"); print(IDF.round(4).to_string(index=False))
fig, ax = plt.subplots(figsize=(5, 3.4))
ax.loglog(IDF.rasio_tau, 100 * IDF.galat_1busur_CPE, "o-", label="fit satu busur R‖CPE"); ax.loglog(IDF.rasio_tau, 100 * IDF.galat_1busur_RC, "s--", label="fit satu busur R‖C")
ax.axhline(300 * SIGMA, color="grey", ls=":", label="3 × noise alat")
ax.set_xlabel("rasio konstanta waktu τ₂/τ₁"); ax.set_ylabel("galat RMS relatif (%)"); ax.legend(frameon=False, fontsize=8); fig.tight_layout(); plt.show()
groups = ["A", "B", "C", "C'", "D", "G"]; fig, axs = plt.subplots(2, 3, figsize=(11, 6.5))
for ax, g in zip(axs.ravel(), groups):
    for r in DES[DES.kelompok == g].itertuples():
        Z = z_model(SPEC[r.id], FREQ); m = np.abs(Z) < 50 * SPEC[r.id]["Rs"] + 3e4
        ax.plot(Z.real[m], -Z.imag[m], "-", lw=1.2, label=r.id)
    ax.set_title(f"Kelompok {g}", fontsize=9); ax.set_xlabel("Z' (Ω)"); ax.set_ylabel("−Z'' (Ω)"); ax.legend(frameon=False, fontsize=7, ncol=2)
fig.tight_layout(); plt.show()
""")
md(r"""
## 8. Gladi: file ukur virtual (hanya bila `MODE = "gladi"`)

Setiap desain dianggap dirakit sekali, dengan nilai komponen menyimpang dari nominal sesuai toleransi (R ±1%, C ±5%, L ±10%). Kabel menambah induktansi dan kapasitansi liar (pendek: 0,2 µH dan 5 pF; panjang: 1 µH dan 30 pF). Noise relatif 0,3% pada 10 mV, membesar bila amplitudo dikecilkan. Juga dibuat `komponen_LCR.csv` virtual. **Ini simulasi, bukan data.**
""")
code(r"""
if MODE == "gladi":
    os.makedirs(DATA_DIR, exist_ok=True); TRUE = {}; lcr_rows = []
    for id_, s in SPEC.items():
        t = dict(s); t["Rs"] = s["Rs"] * (1 + rng.uniform(-.01, .01))
        if s.get("L"): t["L"] = s["L"] * (1 + rng.uniform(-.1, .1))
        if s.get("Cs"): t["Cs"] = s["Cs"] * (1 + rng.uniform(-.05, .05))
        t["arcs"] = [(R * (1 + rng.uniform(-.01, .01)), C * (1 + rng.uniform(-.05, .05))) for R, C in s.get("arcs", [])]; TRUE[id_] = t
        meas = lambda v: v * (1 + 0.002 * rng.standard_normal())
        lcr_rows.append(dict(id=id_, sel_fisik=1, elemen="Rs", nominal=s["Rs"], terukur_LCR=meas(t["Rs"]), f_uji_LCR_Hz=1000))
        if s.get("L"): lcr_rows.append(dict(id=id_, sel_fisik=1, elemen="L", nominal=s["L"], terukur_LCR=meas(t["L"]), f_uji_LCR_Hz=1000))
        if s.get("Cs"): lcr_rows.append(dict(id=id_, sel_fisik=1, elemen="Cs", nominal=s["Cs"], terukur_LCR=meas(t["Cs"]), f_uji_LCR_Hz=1000))
        for i, ((R, C), (R0, C0)) in enumerate(zip(t["arcs"], s.get("arcs", []))):
            lcr_rows.append(dict(id=id_, sel_fisik=1, elemen=f"R{i+1}", nominal=R0, terukur_LCR=meas(R), f_uji_LCR_Hz=1000))
            lcr_rows.append(dict(id=id_, sel_fisik=1, elemen=f"C{i+1}", nominal=C0, terukur_LCR=meas(C), f_uji_LCR_Hz=1000))
    pd.DataFrame(lcr_rows).to_csv(os.path.join(OUT, "komponen_LCR.csv"), index=False)
    CAB = {"pendek": (0.2e-6, 5e-12), "panjang": (1e-6, 30e-12)}
    for r in RUN.itertuples():
        Lc, Cc = CAB[r.kabel]; w = 2 * np.pi * FREQ
        Z = z_model(TRUE[r.id], FREQ) + 1j * w * Lc; Z = Z / (1 + 1j * w * Cc * Z)
        sig = 0.003 * (10 / r.amplitudo_mV) ** 0.7
        Z = Z * (1 + sig * (rng.standard_normal(len(Z)) + 1j * rng.standard_normal(len(Z))))
        pd.DataFrame(dict(freq_Hz=FREQ, Zreal_ohm=Z.real, minusZimag_ohm=-Z.imag)).to_csv(os.path.join(DATA_DIR, r.file), index=False)
    print(f"{len(RUN)} file virtual ditulis ke {DATA_DIR}")
else:
    print("mode nyata: bagian gladi dilewati")
""")
md("## 9. Pembacaan dan validasi file ukur")
code(r"""
KOLOM = dict(f="freq_Hz", re="Zreal_ohm", im="minusZimag_ohm"); TANDA_IMAJINER = -1    # -1 bila kolom berisi −Z''
def read_eis(path):
    d = pd.read_csv(path); f = d[KOLOM["f"]].to_numpy(float); Z = d[KOLOM["re"]].to_numpy(float) + 1j * TANDA_IMAJINER * d[KOLOM["im"]].to_numpy(float)
    o = np.argsort(f)[::-1]; f, Z = f[o], Z[o]; masalah = []
    if not np.all(np.isfinite(Z)): masalah.append("ada NaN/Inf")
    if f.max() < 0.9 * F_MAX or f.min() > 1.1 * F_MIN: masalah.append(f"rentang {f.min():.3g}–{f.max():.3g} Hz")
    if np.any(np.diff(f) == 0): masalah.append("frekuensi ganda")
    return f, Z, masalah
DATA = {}; laporan = []
for r in RUN.itertuples():
    p = os.path.join(DATA_DIR, r.file)
    if not os.path.exists(p): laporan.append(dict(file=r.file, status="belum ada")); continue
    f, Z, m = read_eis(p); DATA[r.file] = (f, Z); laporan.append(dict(file=r.file, status="ok" if not m else "; ".join(m)))
LAP = pd.DataFrame(laporan); print(LAP.status.value_counts().to_string())
""")
md(r"""
## 10. Estimasi tingkat noise alat dari ulangan

Untuk tiap kelompok ulangan (desain, amplitudo, kabel sama), dihitung $Z_k/\bar Z - 1$ di setiap frekuensi. Simpangan baku bagian riil dan imajiner adalah noise relatif. Mediannya atas frekuensi menjadi **σ**, angka yang dipakai untuk melatih model (butir B4) dan untuk batas "kasus sulit" di bagian 7.

Catatan: cara ini hanya menangkap noise acak antarulangan. Gangguan sistematis (kabel, kapasitansi liar) sama di semua ulangan dan tidak terlihat di sini; itu dinilai dari residual fit di bagian 11.
""")
code(r"""
nz = []; curves = {}
for (id_, amp, cab), g in RUN[RUN.file.isin(DATA)].groupby(["id", "amplitudo_mV", "kabel"]):
    if len(g) < 3: continue
    Zs = np.array([DATA[fn][1] for fn in g.file]); rel = Zs / Zs.mean(0) - 1
    s_f = 0.5 * (rel.real.std(0, ddof=1) + rel.imag.std(0, ddof=1)); curves[(id_, amp, cab)] = s_f
    nz.append(dict(id=id_, amplitudo_mV=amp, kabel=cab, n_ulangan=len(g), sigma_median=np.median(s_f), sigma_p90=np.quantile(s_f, 0.9)))
NZ = pd.DataFrame(nz)
summ = NZ.groupby(["amplitudo_mV", "kabel"]).agg(n_kelompok=("id", "size"), sigma_median=("sigma_median", "median"), sigma_p90=("sigma_p90", "median")).reset_index()
print((summ.assign(sigma_median=lambda d: 100 * d.sigma_median, sigma_p90=lambda d: 100 * d.sigma_p90)).round(3).to_string(index=False), "(dalam %)")
base = NZ[(NZ.amplitudo_mV == 10) & (NZ.kabel == "pendek")]
est = dict(sigma_dasar=float(base.sigma_median.median()), sigma_p90=float(base.sigma_p90.median()),
           rentang_untuk_pelatihan=[float(base.sigma_median.quantile(0.05)), float(base.sigma_p90.quantile(0.95))], mode=MODE)
json.dump(est, open(os.path.join(OUT, "estimasi_noise.json"), "w"), indent=2)
print(f"\nσ kondisi dasar: {100*est['sigma_dasar']:.2f}% (persentil 90: {100*est['sigma_p90']:.2f}%). Rentang yang disarankan untuk pelatihan: "
      f"{100*est['rentang_untuk_pelatihan'][0]:.2f}–{100*est['rentang_untuk_pelatihan'][1]:.2f}%")
fig, ax = plt.subplots(figsize=(5, 3.4))
for amp in [5, 10, 20]:
    c = [v for (i, a, k), v in curves.items() if a == amp and k == "pendek"]
    if c: ax.loglog(FREQ, 100 * np.median(c, 0), label=f"{amp} mV, kabel pendek")
ax.set_xlabel("frekuensi (Hz)"); ax.set_ylabel("noise relatif (%)"); ax.legend(frameon=False, fontsize=8); fig.tight_layout(); plt.show()
""")
md(r"""
## 11. Pemeriksaan label: fitting CNLS dibandingkan nilai LCR

Setiap spektrum di-fit dengan rangkaian labelnya, ditambah satu suku induktansi kabel. Nilai awal fitting adalah nilai dari LCR meter. Hasilnya dibandingkan dengan nilai LCR. Spektrum dengan galat fit lebih dari 3σ, atau komponen yang menyimpang lebih dari 10% dari nilai LCR, ditandai untuk dicek: sambungan longgar, komponen salah pasang, atau gangguan.
""")
code(r"""
LCR = pd.read_csv(os.path.join(OUT, "komponen_LCR.csv")) if os.path.exists(os.path.join(OUT, "komponen_LCR.csv")) else None
def spec_from(id_, x, names):
    s = dict(SPEC[id_]); v = dict(zip(names, 10 ** x)); s["Rs"] = v["Rs"]; s["L"] = v.get("L", 0) + v["Lkabel"]
    if "Cs" in v: s["Cs"] = v["Cs"]
    s["arcs"] = [(v[f"R{i+1}"], v[f"C{i+1}"]) for i in range(len(SPEC[id_].get("arcs", [])))]; return s
chk = []
for r in RUN[RUN.file.isin(DATA)].itertuples():
    f, Z = DATA[r.file]; l = LCR[(LCR.id == r.id) & (LCR.sel_fisik == 1)] if LCR is not None else None
    if l is None or l.terukur_LCR.isna().all(): continue
    names = list(l.elemen) + ["Lkabel"]; x0 = np.log10(np.r_[l.terukur_LCR.to_numpy(float), 1e-7])
    res = lambda x: (lambda q: np.r_[q.real, q.imag])((z_model(spec_from(r.id, x, names), f) - Z) / np.abs(Z))
    s = least_squares(res, x0, bounds=(x0 - 2, x0 + 2)); dev = 100 * (10 ** s.x[:-1] / l.terukur_LCR.to_numpy(float) - 1)
    chk.append(dict(file=r.file, id=r.id, kelas=r.kelas, galat_fit=np.sqrt(np.mean(s.fun ** 2)), simpangan_maks_pct=np.max(np.abs(dev)),
                    L_kabel_uH=1e6 * 10 ** s.x[-1]))
CHK = pd.DataFrame(chk)
if len(CHK):
    sig = json.load(open(os.path.join(OUT, "estimasi_noise.json")))["sigma_dasar"]
    CHK["perlu_dicek"] = (CHK.galat_fit > 3 * sig) | (CHK.simpangan_maks_pct > 10)
    CHK.to_csv(os.path.join(OUT, "cek_label.csv"), index=False)
    print(CHK.groupby("kelas").agg(n=("file", "size"), galat_fit_median=("galat_fit", "median"), simpangan_maks_median=("simpangan_maks_pct", "median"),
                                   perlu_dicek=("perlu_dicek", "sum")).round(4).to_string())
    print("\ncatatan: simpangan besar pada kelas dua busur dengan rasio kecil wajar, karena busurnya sulit dipisahkan")
""")
md(r"""
## 12. Pembagian set kalibrasi dan set uji

Pembagian dilakukan **per sel fisik (desain)**, bukan per spektrum. Ulangan dari sel yang sama saling berkorelasi; kalau terpisah ke kalibrasi dan uji, jaminan conformal menjadi terlalu optimistis. Pembagian dibuat berlapis menurut kelas dan tingkat kesulitan, supaya kasus sulit ada di kedua sisi.

Saran: rakit **dua salinan fisik** tiap desain (lihat daftar komponen), lalu masukkan salinan 1 ke kalibrasi dan salinan 2 ke uji. Itu cara paling bersih. Kalau hanya ada satu salinan, gunakan pembagian per desain di bawah ini.
""")
code(r"""
D2 = DES.copy(); D2["strata"] = D2.kelas + np.where([is_hard(r) for r in D2.itertuples()], "|sulit", "")
spl = {}
for st, g in D2.groupby("strata"):
    ids = list(rng.permutation(g.id.to_numpy())); h = int(np.ceil(len(ids) / 2))
    for i in ids[:h]: spl[i] = "kalibrasi"
    for i in ids[h:]: spl[i] = "uji"
RUN["set"] = RUN.id.map(spl); RUN.to_csv(os.path.join(OUT, "run_sheet.csv"), index=False)
print(pd.crosstab(RUN.kelas, RUN.set).to_string())
print("\njumlah spektrum:", RUN.set.value_counts().to_dict())
print("\nYang dikirim kembali untuk analisis: folder file ukur, komponen_LCR.csv, pengaturan_instrumen.json, run_sheet.csv (dengan suhu dan catatan).")
""")

# ---------- run every code cell, capture text and figures, write the notebook ----------
outdir = os.path.join(os.environ["CS_WORKDIR"], "results", "sel_dummy"); os.makedirs(outdir, exist_ok=True); os.chdir(outdir)
ns = {"__name__": "__main__"}; nb_cells = []; ec = 0; failed = None
_orig_show = plt.show
for kind, src in CELLS:
    if kind == "markdown":
        nb_cells.append(dict(cell_type="markdown", metadata={}, source=src.splitlines(True))); continue
    ec += 1; buf = io.StringIO(); outputs = []
    plt.show = lambda *a, **k: None
    try:
        with contextlib.redirect_stdout(buf): exec(compile(src, f"<cell {ec}>", "exec"), ns)
    except Exception:
        failed = (ec, traceback.format_exc()); print(failed[1]); 
    if buf.getvalue(): outputs.append(dict(output_type="stream", name="stdout", text=buf.getvalue().splitlines(True)))
    for num in plt.get_fignums():
        b = io.BytesIO(); plt.figure(num).savefig(b, format="png", dpi=110, bbox_inches="tight")
        outputs.append(dict(output_type="display_data", metadata={}, data={"image/png": base64.b64encode(b.getvalue()).decode(), "text/plain": ["<Figure>"]}))
        plt.close(num)
    nb_cells.append(dict(cell_type="code", execution_count=ec, metadata={}, outputs=outputs, source=src.splitlines(True)))
    if failed: break
nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"), language_info=dict(name="python")), cells=nb_cells)
for i, c in enumerate(nb["cells"]): c["id"] = f"c{i:02d}"
json.dump(nb, open(os.path.join(outdir, "protokol_sel_dummy.ipynb"), "w"), ensure_ascii=False, indent=1)
print("FAILED at cell", failed[0]) if failed else print("all", ec, "code cells ran")
for kind, src in []: pass

# ======================================================================
# NEW KERNEL: A separate Python from here: the variables above aren't in it.
# ======================================================================

# %% [python] Try a better RC-ladder design for CPE emulation with practical capacitor sizes
import numpy as np
from scipy.optimize import nnls, least_squares
E12 = np.array([1.0,1.2,1.5,1.8,2.2,2.7,3.3,3.9,4.7,5.6,6.8,8.2])
E24 = np.array([1.0,1.1,1.2,1.3,1.5,1.6,1.8,2.0,2.2,2.4,2.7,3.0,3.3,3.6,3.9,4.3,4.7,5.1,5.6,6.2,6.8,7.5,8.2,9.1])
def near(x, ser):
    dec = 10**np.floor(np.log10(x)); c = np.r_[ser, 10.0]; return float(c[np.argmin(np.abs(np.log(c)-np.log(x/dec)))]*dec)
zarc = lambda f,R,t0,n: R/(1+(2j*np.pi*f*t0)**n)
def fitz(f,Z,R0,t0):
    s = least_squares(lambda x:(lambda r:np.r_[r.real,r.imag])((zarc(f,10**x[0],10**x[1],x[2])-Z)/np.abs(Z)),[np.log10(R0),np.log10(t0),0.8],bounds=([-3,-12,.3],[9,3,1]))
    return s.x, np.sqrt(np.mean(s.fun**2))
f = np.logspace(0,6,61)
for R, fc in [(10e3, 1e3), (10e3, 3e3)]:
    t0 = 1/(2*np.pi*fc)
    for n in [0.8,0.7]:
        Zt = zarc(f,R,t0,n)
        taus = t0*10**np.arange(-2.5,2.51,1/3)
        A = np.array([1/(1+2j*np.pi*f*t) for t in taus]).T; W = 1/np.abs(Zt)[:,None]
        M = np.vstack([(A*W).real,(A*W).imag]); b = np.r_[(Zt/np.abs(Zt)).real,(Zt/np.abs(Zt)).imag]
        keep = np.ones(len(taus),bool)
        for it in range(10):
            r,_ = nnls(M[:,keep],b); Rk = np.zeros(len(taus)); Rk[keep]=r
            C = np.where(Rk>0, taus/np.maximum(Rk,1e-30), np.inf)
            bad = keep & ((Rk < 0.005*R) | (C > 10e-6))
            if not bad.any(): break
            keep &= ~bad
        br = [(near(Rk[i],E24), near(taus[i]/near(Rk[i],E24),E12)) for i in np.where(keep)[0]]
        Zl = sum(Ri/(1+2j*np.pi*f*Ri*Ci) for Ri,Ci in br); x,e = fitz(f,Zl,R,t0)
        print(f"R={R:.0f} fc={fc:.0f} target n={n}: {len(br)} cabang, Cmax={max(c for _,c in br)*1e6:.2f} uF, n_eff={x[2]:.3f}, R_fit={10**x[0]:.0f}, galat RMS vs fit {100*e:.2f}%, vs target {100*np.sqrt(np.mean(np.abs((Zl-Zt)/Zt)**2)):.2f}%")
        print("   ", [(f"{a:.0f}", f"{c*1e9:.0f}n") for a,c in br])

# ======================================================================
# NEW KERNEL: A separate Python from here: the variables above aren't in it.
# ======================================================================

# %% [python] Rebuild and run the dummy-cell notebook with the corrections
import os, shutil, json
W = os.environ["CS_WORKDIR"]; outdir = os.path.join(W, "results", "sel_dummy")
shutil.rmtree(os.path.join(outdir, "dummy_output"), ignore_errors=True)
ns = {}; exec(open(os.path.join(W, ".cache/nb/build_protokol.py")).read(), ns)
failed, ec = ns["run"](outdir, "protokol_sel_dummy.ipynb")
print("FAILED:", failed) if failed else print("all", ec, "code cells ran")
nb = json.load(open(os.path.join(outdir, "protokol_sel_dummy.ipynb")))
for c in nb["cells"]:
    if c["cell_type"] == "code":
        for o in c["outputs"]:
            if o["output_type"] == "stream": print("--- cell", c["execution_count"]); print("".join(o["text"])[:1800])

# ======================================================================
# NEW KERNEL: A separate Python from here: the variables above aren't in it.
# ======================================================================

# %% [python] Rebuild and rerun the dummy-cell notebook after fixes to label checks and split
import os, shutil, json
W = os.environ["CS_WORKDIR"]; outdir = os.path.join(W, "results", "sel_dummy")
shutil.rmtree(os.path.join(outdir, "dummy_output"), ignore_errors=True)
ns = {}; exec(open(os.path.join(W, ".cache/nb/build_protokol.py")).read(), ns)
failed, ec = ns["run"](outdir, "protokol_sel_dummy.ipynb")
print("FAILED:", failed) if failed else print("all", ec, "code cells ran")
nb = json.load(open(os.path.join(outdir, "protokol_sel_dummy.ipynb")))
for c in nb["cells"]:
    if c["cell_type"] == "code" and c["execution_count"] in (10, 12, 13):
        for o in c["outputs"]:
            if o["output_type"] == "stream": print("--- cell", c["execution_count"]); print("".join(o["text"])[:2000])
print(sorted(os.listdir(os.path.join(outdir, "dummy_output"))))

# ======================================================================
# NEW KERNEL: A separate Python from here: the variables above aren't in it.
# ======================================================================

# %% [python] Rerun the notebook with the improved CPE label check
import os, shutil, json
W = os.environ["CS_WORKDIR"]; outdir = os.path.join(W, "results", "sel_dummy")
shutil.rmtree(os.path.join(outdir, "dummy_output"), ignore_errors=True)
ns = {}; exec(open(os.path.join(W, ".cache/nb/build_protokol.py")).read(), ns)
failed, ec = ns["run"](outdir, "protokol_sel_dummy.ipynb")
print("FAILED:", failed) if failed else print("all", ec, "code cells ran")
nb = json.load(open(os.path.join(outdir, "protokol_sel_dummy.ipynb")))
for c in nb["cells"]:
    if c["cell_type"] == "code" and c["execution_count"] == 12:
        for o in c["outputs"]:
            if o["output_type"] == "stream": print("".join(o["text"]))

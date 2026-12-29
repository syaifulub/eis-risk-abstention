"""Section 4.6: stress test on other electrochemical systems (SOEC stack, PEM fuel cell, STF70 electrode).

Usage:
    python experiments/05_second_domain.py DATA_DIR OUT_DIR

DATA_DIR must hold the four public files, under their original names:
    Impedance_data.csv, Operating_conditions.csv         (Koenigshofer et al. 2023, doi:10.17632/n78tkm784n.1)
    ZEROCELL_IV_EIS.xlsx, S-S_HW_IV_EIS.xlsx            (Bednarek 2020, doi:10.17632/n5csdjfg3c.2)
    EIS_and_DRT_2xRCPE_results_for_STF70_T800_at_800C_1_pO2.xlsx  (Mrozinski 2021, doi:10.34808/h92n-7340)

Steps (as run for the paper; about 55 min on two CPU cores):
  1. read and sort spectra; linear Kramers-Kronig check, drop points with residual > 2 % of |Z|
  2. hold out 20 SOEC spectra (stratified by temperature) as tuning spectra; fit the four candidates to them
  3. per system: simulate 20,000 spectra per candidate (second.sample defaults), train 5 HistGB models
     (80 % subsamples) and one ResNet-1D, score the measured spectra
  4. multistart CNLS (5 starts) of all four candidates and DRT peak counts for every measured spectrum
  5. out-of-library check: ratio of the chosen fit's residual to second.kk_floor, with the threshold calibrated on the
     2,476 battery calibration spectra of Lin et al. (needs the TUM raw data and intermediate/tum_outputs.npz)
  6. per-spectrum table (SecondDomain_consistency.csv) and per-set summary (SecondDomain_summary.csv)
"""
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import second as S2  # noqa: E402

GRIDS = {"SOEC": np.geomspace(0.5, 5220, 40), "PEMFC": np.geomspace(1.2, 10078, 40), "STF70": np.geomspace(0.05, 30445, 40)}
SEEDS = {"SOEC": 101, "PEMFC": 202, "STF70": 303}


def read_all(d):
    recs = []
    full = pd.read_csv(os.path.join(d, "Impedance_data.csv"))
    oc = pd.read_csv(os.path.join(d, "Operating_conditions.csv"), sep=";")
    oc.columns = ["no", "steam_flow", "H2O", "H2", "air_flow", "T", "j"]
    for k in range(1, 101):
        f = full[f"F_{k} [Hz]"].values
        zr = full[f"Zr_{k} [Ohm.cm2]"].values
        zi = full[f"Zi_{k} [Ohm.cm2]"].values
        m = np.isfinite(f) & np.isfinite(zr) & np.isfinite(zi)
        o = np.argsort(f[m])
        r = oc.iloc[k - 1]
        recs.append(dict(dataset="SOEC", id=f"SOEC_{k:03d}", f=f[m][o], Z=(zr[m] + 1j * zi[m])[o], T=r["T"], j=r["j"],
                         H2O=r["H2O"], steam_flow=r["steam_flow"], air_flow=r["air_flow"]))
    for fn, tag in [("ZEROCELL_IV_EIS.xlsx", "PEMFC_ZEROCELL"), ("S-S_HW_IV_EIS.xlsx", "PEMFC_SS_HW")]:
        x = pd.read_excel(os.path.join(d, fn), sheet_name="EIS_data", header=None)
        starts = [i for i in range(x.shape[0]) if isinstance(x.iat[i, 1], str) and "A cm" in x.iat[i, 1]]
        for a, i in enumerate(starts):
            end = starts[a + 1] if a + 1 < len(starts) else x.shape[0]
            b = x.iloc[i + 3:end, [3, 4, 5]].apply(pd.to_numeric, errors="coerce").dropna()
            b = b[b.iloc[:, 0] > 0]
            o = np.argsort(b.iloc[:, 0].values)
            recs.append(dict(dataset=tag, id=f"{tag}_{float(x.iat[i, 0]):.1f}", f=b.iloc[:, 0].values[o],
                             Z=(b.iloc[:, 1].values + 1j * b.iloc[:, 2].values)[o], j=float(x.iat[i, 0])))
    s = pd.read_excel(os.path.join(d, "EIS_and_DRT_2xRCPE_results_for_STF70_T800_at_800C_1_pO2.xlsx"), header=None)
    b = s.iloc[4:, [0, 1, 2]].apply(pd.to_numeric, errors="coerce").dropna()
    o = np.argsort(b.iloc[:, 0].values)
    recs.append(dict(dataset="STF70", id="STF70_800C", f=b.iloc[:, 0].values[o], Z=(b.iloc[:, 1].values + 1j * b.iloc[:, 2].values)[o]))
    return pd.DataFrame(recs)


def linkk(f, Z):
    """Linear KK fit: R0, M RC elements on a log grid over the measured time constants, L; modulus weighting.
    Returns real and imaginary relative residuals."""
    w = 2 * np.pi * f
    M = int(min(40, max(8, len(f) // 3)))
    tau = np.logspace(np.log10(1 / w.max()), np.log10(1 / w.min()), M)
    A = np.hstack([np.ones((len(w), 1)), 1 / (1 + 1j * w[:, None] * tau[None, :]), 1j * w[:, None]])
    az = np.abs(Z)[:, None]
    x, *_ = np.linalg.lstsq(np.vstack([(A / az).real, (A / az).imag]), np.r_[(Z / np.abs(Z)).real, (Z / np.abs(Z)).imag], rcond=None)
    Zf = A @ x
    return (Zf.real - Z.real) / np.abs(Z), (Zf.imag - Z.imag) / np.abs(Z)


def calibrate_flag(alpha=0.01):
    """Threshold of the fit/KK ratio from the battery calibration cells (released outputs + TUM raw spectra)."""
    import circuits
    import tum_data
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    z = np.load(os.path.join(root, "intermediate", "tum_outputs.npz"))
    df = tum_data.load_records()
    kb = z["p_boost_ens"].mean(0).argmax(1)
    N = np.array([2 * len(f) for f in df.f])
    bic = z["bic"][np.arange(len(kb)), kb]
    rss = N * np.exp((bic - circuits.NP[kb] * np.log(N)) / N)
    kk = np.array([S2.kk_floor(f, Z) for f, Z in zip(df.f, df.Z)])
    ratio = np.sqrt(rss / N) / kk
    thr = S2.flag_threshold(ratio[z["split"] == "cal"], alpha)
    print("flag threshold %.2f; battery test spectra flagged %.4f" % (thr, (ratio[z["split"] == "test"] > thr).mean()))
    return thr


def main(data_dir, out_dir):
    from sklearn.ensemble import HistGradientBoostingClassifier
    os.makedirs(out_dir, exist_ok=True)
    R = read_all(data_dir)
    keep = []
    for r in R.itertuples():
        rr, ri = linkk(r.f, r.Z)
        keep.append(~((np.abs(rr) > 0.02) | (np.abs(ri) > 0.02)))
    R["f"] = [r.f[k] for r, k in zip(R.itertuples(), keep)]
    R["Z"] = [r.Z[k] for r, k in zip(R.itertuples(), keep)]
    R["scale"] = [np.median(np.abs(z)) for z in R.Z]
    R["Zn"] = [z / s for z, s in zip(R.Z, R.scale)]
    soec = np.where(R.dataset == "SOEC")[0]
    rng = np.random.default_rng(7)
    tune = []
    for _, g in R.iloc[soec].groupby("T"):
        tune += list(rng.choice(g.index, max(1, int(round(20 * len(g) / len(soec)))), replace=False))
    R["split"] = "eval"
    R.loc[sorted(tune)[:20], "split"] = "tune"
    R["domain"] = R.dataset.map(lambda d: "PEMFC" if d.startswith("PEMFC") else d)

    # classifiers trained on simulated spectra only
    P = {}
    for D, fref in GRIDS.items():
        t0 = time.time()
        X, y = S2.simulate(fref, 20000, seed=SEEDS[D])
        Xh = X.reshape(len(X), -1)
        idx = R.index[R.domain == D]
        Xr = S2.feat(np.array([S2.to_ref(R.f[i], R.Zn[i], fref) for i in idx]))
        ens = []
        for s_ in range(5):
            ii = np.random.default_rng(s_).choice(len(y), int(0.8 * len(y)), replace=False)
            m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.1, random_state=s_).fit(Xh[ii], y[ii])
            ens.append(m.predict_proba(Xr.reshape(len(Xr), -1)))
        net = S2.train_cnn(X, y, seed=0)
        pc = S2.predict_cnn(net, Xr)
        for j, i in enumerate(idx):
            P[i] = (np.array([e[j] for e in ens]), pc[j])
        print(D, "trained and scored in %.1f min" % ((time.time() - t0) / 60), flush=True)

    ent = lambda p: -(p * np.log(p + 1e-12)).sum(-1)  # noqa: E731
    rows = []
    for i in R.index:
        r = R.loc[i]
        fits = [S2.fit_multistart(k, r.f, r.Zn, nstart=5, seed=int(i)) for k in range(S2.K)]
        bic = np.array([x[2] for x in fits])
        rms = np.sqrt(np.array([x[1] for x in fits]) / (2 * len(r.f)))
        lt, g = S2.drt(r.f, r.Zn, 0.1)
        pe_all, pc = P[i]
        pe = pe_all.mean(0)
        kb = int(pe.argmax())
        rows.append(dict(id=r.id, dataset=r.dataset, split=r.split, T=r.get("T"), j=r.j, H2O=r.get("H2O"),
                         steam_flow=r.get("steam_flow"), air_flow=r.get("air_flow"),
                         arcs_boost=kb + 1, p_boost_max=pe.max(), mi_boost=ent(pe) - np.mean([ent(p) for p in pe_all]),
                         arcs_cnn=int(pc.argmax()) + 1, p_cnn_max=pc.max(), arcs_bic=int(bic.argmin()) + 1,
                         dbic_2nd=np.sort(bic - bic.min())[1], arcs_drt=S2.npeaks(lt, g, r.f, 0.02, 0.0),
                         rms_1=rms[0], rms_2=rms[1], rms_3=rms[2], rms_4=rms[3], rms_boost_choice=rms[kb], rms_best=rms.min(),
                         rms_kk=S2.kk_floor(r.f, r.Zn), rms_best_over=rms.min()))
    T = pd.DataFrame(rows)
    T["fit_ratio_boost"] = T.rms_boost_choice / T.rms_kk
    T["fit_ratio_best"] = T.rms_best / T.rms_kk
    thr = calibrate_flag()
    T["flag_out_of_library"] = T.fit_ratio_boost > thr
    T = T.drop(columns=["rms_best_over"])
    T.to_csv(os.path.join(out_dir, "SecondDomain_consistency.csv"), index=False)
    E = T[T.split != "tune"]
    summ = []
    for d, g in E.groupby("dataset"):
        row = dict(dataset=d, spectra=len(g))
        for m in ["boost", "cnn", "bic", "drt"]:
            row[f"arcs_{m}"] = "; ".join(f"{k}:{v}" for k, v in g[f"arcs_{m}"].value_counts().sort_index().items())
        row.update(agree_boost_drt=(g.arcs_boost == g.arcs_drt).mean(), agree_boost_bic=(g.arcs_boost == g.arcs_bic).mean(),
                   agree_bic_drt=(g.arcs_bic == g.arcs_drt).mean(), median_p_boost=g.p_boost_max.median(),
                   median_rms_kk=g.rms_kk.median(), median_rms_boost_choice=g.rms_boost_choice.median(),
                   median_fit_ratio=g.fit_ratio_boost.median(), flagged_out_of_library=int(g.flag_out_of_library.sum()),
                   flag_threshold_from_TUM_calibration=thr)
        summ.append(row)
    pd.DataFrame(summ).to_csv(os.path.join(out_dir, "SecondDomain_summary.csv"), index=False)
    print(pd.DataFrame(summ).T)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

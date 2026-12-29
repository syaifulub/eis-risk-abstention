"""Section 4.6: the four expert-labelled STF70 spectra (Mrozinski 2021, MOST Wiedzy; CC BY-NC).

Usage: python experiments/07_stf70_series.py DATA_DIR OUT_DIR
DATA_DIR holds the four files EIS_and_DRT_*STF70_T800_at_*_pO2.xlsx (800 C 1 %; 700 C 5, 15, 100 %).
The expert circuit is the number of R-CPE components the authors stored in each file (two, or one at 100 % O2).
For each spectrum a library and classifiers are built on that spectrum's own frequency range (about 10 min each on
two CPU cores). The out-of-library threshold 3.59 is the one calibrated on the battery calibration cells
(experiments/05_second_domain.py, calibrate_flag).
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import second as S2  # noqa: E402

THRESHOLD = 3.59


def read(path):
    d = pd.read_excel(path, header=None)
    b = d.iloc[4:, [0, 1, 2]].apply(pd.to_numeric, errors="coerce").dropna()
    o = np.argsort(b.iloc[:, 0].values)
    f = b.iloc[:, 0].values[o]
    Z = (b.iloc[:, 1].values + 1j * b.iloc[:, 2].values)[o]
    header = [str(x) for x in d.iloc[2, :].dropna().values]
    arcs = sum("R-CPE" in h for h in header) // 2        # components appear once for EIS and once for DRT
    return f"{d.iat[0, 3]} {d.iat[0, 4]}", f, Z, arcs


def main(data_dir, out_dir):
    from sklearn.ensemble import HistGradientBoostingClassifier
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for i, path in enumerate(sorted(glob.glob(os.path.join(data_dir, "*STF70*_pO2.xlsx")))):
        name, f, Z, expert = read(path)
        Zn = Z / np.median(np.abs(Z))
        fref = np.geomspace(f.min(), f.max(), 40)
        X, y = S2.simulate(fref, 20000, seed=303)
        Xr = S2.feat(S2.to_ref(f, Zn, fref)[None])
        ens = []
        for s_ in range(5):
            ii = np.random.default_rng(s_).choice(len(y), int(0.8 * len(y)), replace=False)
            m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.1, random_state=s_)
            ens.append(m.fit(X.reshape(len(X), -1)[ii], y[ii]).predict_proba(Xr.reshape(1, -1))[0])
        pb = np.mean(ens, 0)
        pc = S2.predict_cnn(S2.train_cnn(X, y, seed=0), Xr)[0]
        fits = [S2.fit_multistart(k, f, Zn, nstart=5, seed=i) for k in range(S2.K)]
        rms = np.sqrt(np.array([x[1] for x in fits]) / (2 * len(f)))
        bic = np.array([x[2] for x in fits])
        lt, g = S2.drt(f, Zn, 0.1)
        kk = S2.kk_floor(f, Zn)
        kb, kc = int(pb.argmax()), int(pc.argmax())
        rows.append(dict(spectrum=name, expert_arcs=expert, boost_arcs=kb + 1, boost_p=pb.max(),
                         boost_fit_over_KK=rms[kb] / kk, resnet_arcs=kc + 1, resnet_p=pc.max(),
                         resnet_fit_over_KK=rms[kc] / kk, bic_arcs=int(bic.argmin()) + 1,
                         drt_peaks=S2.npeaks(lt, g, f, 0.02, 0.0), rms_kk_pct=100 * kk))
        print(rows[-1], flush=True)
    T = pd.DataFrame(rows)
    T["boost_flagged"] = T.boost_fit_over_KK > THRESHOLD
    T["resnet_flagged"] = T.resnet_fit_over_KK > THRESHOLD
    T.to_csv(os.path.join(out_dir, "STF70_series_results.csv"), index=False)
    print(T)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

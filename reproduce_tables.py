"""Reproduce Sections 4.4–4.5 of the manuscript (Table 5, Supplementary Table S1, Figures 4 and 5, and the numbers quoted
in the text) from the released model outputs in intermediate/tum_outputs.npz.

    python reproduce_tables.py              # tables, Figure 4 and in-text numbers (no data download needed)
    python reproduce_tables.py --figure5    # also Figure 5, which needs the TUM data (see download_data.py)

Results are written to reproduced/ and compared with expected_results.json.
The model outputs are those of the original run: class probabilities of every classifier, BIC of the
CNLS fits, fitted parameters, DRT peak counts and WAIC values. Retraining the models is done by
experiments/04_measured_batteries.py.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # local modules, also under PYTHONSAFEPATH

import numpy as np
import pandas as pd
from scipy.stats import beta

from circuits import LIN, NARC, NP, zfrom

HERE = os.path.dirname(os.path.abspath(__file__))
OUTPUTS = os.path.join(HERE, "intermediate", "tum_outputs.npz")
EXPECTED = os.path.join(HERE, "expected_results.json")
OUTDIR = os.path.join(HERE, "reproduced")


# ------------------------------------------------------------------ methods
def load_outputs(path=OUTPUTS):
    d = np.load(path, allow_pickle=False)
    return {k: d[k] for k in d.files}


def sgr(conf, err, risk, delta=0.05):
    """Selection with guaranteed risk (Geifman & El-Yaniv, 2017): the lowest confidence threshold whose
    Clopper-Pearson upper bound on the selective error stays below `risk`, with probability 1 - delta.
    Returns None when no threshold can be certified."""
    o = np.argsort(-conf)
    c, e = conf[o], err[o]
    m = len(c)
    k = int(np.ceil(np.log2(m)))
    d = delta / k
    lo, hi, best = 0, m - 1, None
    while lo <= hi:
        mid = (lo + hi) // 2
        n = mid + 1
        ne = int(e[:n].sum())
        ub = 1.0 if ne == n else beta.ppf(1 - d, ne + 1, n - ne)
        if ub < risk:
            best, lo = c[mid], mid + 1
        else:
            hi = mid - 1
    return best


def aurc(conf, err):
    """Area under the risk-coverage curve (lower is better)."""
    e = err[np.argsort(-conf)]
    return float(np.mean(np.cumsum(e) / np.arange(1, len(e) + 1)))


def fuse(p, bic, a, T):
    """Fusion of class probabilities with BIC: q proportional to p^a * exp(-dBIC / 2T)."""
    d = bic - bic.min(1, keepdims=True)
    lq = a * np.log(p + 1e-12) - d / (2 * T)
    lq -= lq.max(1, keepdims=True)
    q = np.exp(lq)
    return q / q.sum(1, keepdims=True)


def tune_fusion(p, bic, y, tune):
    best = None
    for a in [0.25, 0.5, 1, 2]:
        for T in [10, 30, 100, 300, 1e3, 1e4, 1e5]:
            ll = -np.log(fuse(p, bic, a, T)[tune, y[tune]] + 1e-12).mean()
            if best is None or ll < best[0]:
                best = (ll, a, T)
    return best[1], best[2]


def cell_bootstrap(cells_te, te_idx, n=2000, seed=0):
    """Resamples of whole test cells, as index arrays into the full data."""
    rng = np.random.default_rng(seed)
    uc = np.unique(cells_te)
    return [np.concatenate([te_idx[cells_te == c] for c in rng.choice(uc, len(uc))]) for _ in range(n)]


def conformal_classwise(p, y, cal, te_idx, alpha=0.10):
    """Class-conditional (Mondrian) split conformal sets with score 1 - p(true class). A class without
    calibration examples (the three-arc distractor) uses the pooled threshold."""
    s = 1 - p[cal, y[cal]]
    m = cal.sum()
    t_all = np.quantile(s, np.ceil((m + 1) * (1 - alpha)) / m, method="higher")
    th = {}
    for k in range(p.shape[1]):
        mk = np.sum(y[cal] == k)
        th[k] = (np.quantile(s[y[cal] == k], min(1, np.ceil((mk + 1) * (1 - alpha)) / mk), method="higher")
                 if mk else t_all)
    sets = np.stack([(1 - p[te_idx, k]) <= th[k] for k in range(p.shape[1])], 1)
    cov = sets[np.arange(len(te_idx)), y[te_idx]]
    yt = y[te_idx]
    return dict(coverage=cov.mean(), coverage_1arc=cov[yt == 0].mean(), coverage_2arc=cov[yt == 1].mean(),
                set_size=sets.sum(1).mean())


def plausible(v, k, lo, hi):
    """Plausibility filter in the spirit of AutoEIS, applied to a CNLS fit in fitting units."""
    npk = NP[k]
    v, lo, hi = v[:npk], lo[:npk], hi[:npk]
    if np.any(np.minimum(v - lo, hi - v) < 0.01 * (hi - lo)):
        return False                                    # parameter at a bound
    arcs = [v[2 + 3 * a:5 + 3 * a] for a in range(NARC[k])]
    R = np.array([10 ** a_[0] for a_ in arcs])
    lt = np.array([(a_[0] + a_[1]) / a_[2] for a_ in arcs])
    n = np.array([a_[2] for a_ in arcs])
    if np.any(R < 0.01 * R.sum()):
        return False                                    # negligible arc
    if np.any(n < 0.4):
        return False                                    # not an arc
    if len(lt) > 1 and np.min(np.diff(np.sort(lt))) < 0.3:
        return False                                    # overlapping time constants
    return True


# ------------------------------------------------------------------ analyses
def systems(O):
    y = O["label"]
    tune = O["split"] == "tune"
    p_boost = O["p_boost_ens"].astype(float).mean(0)
    a, T = tune_fusion(p_boost, O["bic"], y, tune)
    return {
        "Boosting (selected)": p_boost,
        "Boosting + BIC": fuse(p_boost, O["bic"], a, T),
        "ResNet-1D": O["p_resnet"].astype(float).mean(0),
        "ResNet-1D + BIC": O["q_resnet_bic"].astype(float),
    }, (a, T)


def table7(O, S):
    y, split, cells = O["label"], O["split"], O["key_cell"]
    tune, cal, te = split == "tune", split == "cal", split == "test"
    te_idx = np.where(te)[0]
    boots = cell_bootstrap(cells[te_idx], te_idx)
    rows = []
    for name, p in S.items():
        pred, conf = p.argmax(1), p.max(1)
        err = pred != y
        bs = [1 - err[b].mean() for b in boots]
        row = {"system": name,
               "agreement_tuning": 1 - err[tune].mean(), "AURC_tuning": aurc(conf[tune], err[tune]),
               "agreement_test": 1 - err[te].mean(),
               "ci_low": np.percentile(bs, 2.5), "ci_high": np.percentile(bs, 97.5),
               "three_arc_share": (pred[te] == 2).mean(), "AURC_test": aurc(conf[te], err[te])}
        for r in (0.02, 0.05, 0.10, 0.20):
            t = sgr(conf[cal], err[cal], r)
            ans = conf[te] >= t if t is not None else np.zeros(te.sum(), bool)
            row[f"answered_{int(r * 100)}"] = ans.mean()
            row[f"error_{int(r * 100)}"] = err[te][ans].mean() if ans.any() else np.nan
        row.update({f"conformal_{k}": v for k, v in conformal_classwise(p, y, cal, te_idx).items()})
        rows.append(row)
    return pd.DataFrame(rows), boots


def table8(O):
    y, split, cells = O["label"], O["split"], O["key_cell"]
    te_idx = np.where(split == "test")[0]
    boots = cell_bootstrap(cells[te_idx], te_idx)
    rows = []

    def add(name, idx, pred):
        ok = np.zeros(len(y), bool)
        ok[idx] = pred == y[idx]
        cl = cells[idx]
        rng = np.random.default_rng(0)
        uc = np.unique(cl)
        if len(idx) == len(te_idx):
            bs = [ok[b].mean() for b in boots]
        else:   # subsample: bootstrap whole cells within the subsample
            okk = ok[idx]
            bs = [okk[np.concatenate([np.where(cl == c)[0] for c in rng.choice(uc, len(uc))])].mean()
                  for _ in range(2000)]
        rows.append({"method": name, "spectra": len(idx), "agreement": ok[idx].mean(),
                     "ci_low": np.percentile(bs, 2.5), "ci_high": np.percentile(bs, 97.5)})

    add("Gradient boosting, single model", te_idx, O["p_boost_single"][te_idx].argmax(1))
    add("Logistic regression", te_idx, O["p_lr"][te_idx].argmax(1))
    add("Random forest", te_idx, O["p_rf"][te_idx].argmax(1))
    add("DRT peak counting", O["drt_index"], np.clip(O["drt_peaks"], 1, 3) - 1)
    add("CNLS + BIC", te_idx, O["bic"][te_idx].argmin(1))
    wi, wv = O["waic_index"], O["waic"]
    add("Bayesian ranking by WAIC (AutoEIS stage)", wi, wv.argmin(1))
    ok_f = np.array([[plausible(O["fit_params"][i, k], k, O["bounds_lo"][k], O["bounds_hi"][k])
                      for k in range(3)] for i in wi])
    add("  with plausibility filter", wi, np.where(ok_f, wv, np.inf).argmin(1))
    add("  one versus two arcs only", wi, wv[:, :2].argmin(1))
    return pd.DataFrame(rows)


def by_condition(O, p, boots):
    """Agreement and answered share (5 % guaranteed risk) by temperature and state of charge."""
    y, split = O["label"], O["split"]
    cal, te = split == "cal", split == "test"
    pred, conf = p.argmax(1), p.max(1)
    err = pred != y
    ans = conf >= sgr(conf[cal], err[cal], 0.05)
    rows = []
    for col, vals in (("temperature", O["key_temp"]), ("soc", O["key_soc"])):
        for v in np.unique(vals[te]):
            m = te & (vals == v)
            bs = []
            for b in boots[:1000]:
                bb = b[vals[b] == v]
                bs.append(1 - err[bb].mean() if len(bb) else np.nan)
            rows.append({"group": col, "value": v, "n": int(m.sum()), "agreement": 1 - err[m].mean(),
                         "ci_low": np.nanpercentile(bs, 2.5), "ci_high": np.nanpercentile(bs, 97.5),
                         "answered_5": ans[m].mean(),
                         "error_answered_5": err[m & ans].mean() if (m & ans).any() else np.nan})
    return pd.DataFrame(rows)


def calibration_size(O, p, draws=300, seed=1):
    """How many calibration spectra a 5 % or 10 % guarantee needs (random draws from the calibration cells)."""
    y, split, cells = O["label"], O["split"], O["key_cell"]
    cal, te = split == "cal", split == "test"
    conf, err = p.max(1), p.argmax(1) != y
    ci = np.where(cal)[0]
    rng = np.random.default_rng(seed)
    rows = []
    for n in [100, 250, 500, 1000, len(ci)]:
        for r in (0.05, 0.10):
            res = []
            for _ in range(1 if n == len(ci) else draws):
                s = ci if n == len(ci) else rng.choice(ci, n, replace=False)
                t = sgr(conf[s], err[s], r)
                if t is None:
                    res.append((0, 0, np.nan))
                    continue
                a = conf[te] >= t
                res.append((1, a.mean(), err[te][a].mean()))
            res = np.array(res)
            ok = res[:, 0] == 1
            rows.append({"calibration_spectra": n, "risk": r, "share_certified": ok.mean(),
                         "answered_median": np.median(res[ok, 1]) if ok.any() else 0.0,
                         "share_violating": np.mean(res[ok, 2] > r) if ok.any() else np.nan})
    for c in np.unique(cells[cal]):
        s = np.where(cal & (cells == c))[0]
        for r in (0.05, 0.10):
            t = sgr(conf[s], err[s], r)
            a = conf[te] >= t if t is not None else np.zeros(te.sum(), bool)
            rows.append({"calibration_spectra": len(s), "risk": r, "calibration_cell": c,
                         "share_certified": float(t is not None), "answered_median": a.mean(),
                         "error_answered": err[te][a].mean() if a.any() else np.nan})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ figures
def figure4(cond, cond_resnet, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = cond[cond.group == "soc"]
    r = cond_resnet[cond_resnet.group == "soc"]
    fig, ax = plt.subplots(figsize=(3.4, 3.0), layout="constrained")
    ax.fill_between(s.value, s.ci_low, s.ci_high, color="#1f5fa8", alpha=0.18, lw=0)
    ax.plot(s.value, s.agreement, "o-", color="#1f5fa8", ms=3, lw=1.3, label="boosting: agreement (95% CI)")
    ax.plot(r.value, r.agreement, "^-", color="#c0392b", ms=3, lw=1.0, label="ResNet + BIC: agreement")
    ax.plot(s.value, s.answered_5, "s--", color="#6B6B6B", ms=3, lw=1.0, mfc="white",
            label="boosting: answered at 5% risk")
    ax.set_xlabel("State of charge (%)")
    ax.set_ylabel("Share of test spectra")
    ax.set_ylim(0.55, 1.02)
    ax.set_xticks(range(0, 101, 20))
    ax.grid(axis="y", lw=0.4, alpha=0.4)
    fig.legend(loc="outside lower center", ncols=1, fontsize=7)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def figure5(O, p, records, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    y, split = O["label"], O["split"]
    cal, te = split == "cal", split == "test"
    pred, conf = p.argmax(1), p.max(1)
    err = pred != y
    ans = conf >= sgr(conf[cal], err[cal], 0.05)
    idx = np.where(te)[0]
    groups = {"Answered, agrees": idx[ans[idx] & ~err[idx]], "Abstained": idx[~ans[idx]],
              "Answered, disagrees": idx[ans[idx] & err[idx]]}
    fig, axs = plt.subplots(1, 3, figsize=(7.08, 2.5), layout="constrained")
    for ax, (title, ii), letter in zip(axs, groups.items(), "abc"):
        i = ii[np.argmin(np.abs(conf[ii] - np.median(conf[ii])))]
        f, Z, k = records.f.iat[i], records.Z.iat[i], pred[i]
        fd = np.logspace(np.log10(f.min()), np.log10(f.max()), 300)
        Zf = zfrom(k, O["fit_params"][i, k, :NP[k]], fd)[0]
        ax.plot(Z.real * 1e3, -Z.imag * 1e3, "o", ms=3.5, mfc="none", mec="#333333", label="measured")
        ax.plot(Zf.real * 1e3, -Zf.imag * 1e3, "-", color="#1f5fa8", lw=1.3,
                label=f"fit, {k + 1} arc{'s' if k else ''}")
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel("Re Z (mΩ)")
        if letter == "a":
            ax.set_ylabel("−Im Z (mΩ)")
        ax.set_title(f"{title} (n = {len(ii)})\nlabel {y[i] + 1} arc{'s' if y[i] else ''}, top p = {conf[i]:.2f}",
                     loc="left", fontsize=8)
        ax.legend(loc="upper left", fontsize=7)
        ax.text(-0.15, 1.08, letter, transform=ax.transAxes, fontweight="bold")
    fig.savefig(path, dpi=300)
    plt.close(fig)


# ------------------------------------------------------------------ comparison with the manuscript
def compare(found, expected, tol=0.0015):
    """Compare reproduced values with expected_results.json; returns a list of mismatches."""
    bad = []
    for key, exp in expected.items():
        got = found.get(key)
        if got is None or not np.isfinite(got) or abs(got - exp) > tol:
            bad.append((key, exp, got))
    return bad


def run(figure5_too=False, outputs_path=OUTPUTS, outdir=OUTDIR, quiet=False):
    O = load_outputs(outputs_path)
    S, (a, T) = systems(O)
    t7, boots = table7(O, S)
    t8 = table8(O)
    cond = by_condition(O, S["Boosting (selected)"], boots)
    cond_resnet = by_condition(O, S["ResNet-1D + BIC"], boots)
    cs = calibration_size(O, S["Boosting (selected)"])
    chosen = t7.sort_values("AURC_tuning").system.iloc[0]

    found = {}
    for _, r in t7.iterrows():
        for c in t7.columns[1:]:
            found[f"table7|{r.system}|{c}"] = float(r[c])
    for _, r in t8.iterrows():
        for c in ("agreement", "ci_low", "ci_high"):
            found[f"table8|{r.method.strip()}|{c}"] = float(r[c])
    for _, r in cond[cond.group == "temperature"].iterrows():
        found[f"temperature|{int(r.value)}|agreement"] = float(r.agreement)
        found[f"temperature|{int(r.value)}|error_answered_5"] = float(r.error_answered_5)

    os.makedirs(outdir, exist_ok=True)
    t7.to_csv(os.path.join(outdir, "table7_measured_systems.csv"), index=False)
    t8.to_csv(os.path.join(outdir, "table8_baselines.csv"), index=False)
    pd.concat([cond.assign(system="boosting"), cond_resnet.assign(system="resnet_bic")]).to_csv(
        os.path.join(outdir, "by_temperature_and_soc.csv"), index=False)
    cs.to_csv(os.path.join(outdir, "calibration_size.csv"), index=False)
    figure4(cond, cond_resnet, os.path.join(outdir, "figure4_agreement_vs_soc.png"))

    if figure5_too:
        from tum_data import load_records, check_alignment
        rec = load_records()
        if not check_alignment(rec, O):
            raise SystemExit("The TUM records are not in the order of the released outputs; check the data version.")
        figure5(O, S["Boosting (selected)"], rec, os.path.join(outdir, "figure5_nyquist_examples.png"))

    if not quiet:
        pd.set_option("display.width", 200)
        print(f"Fusion weights tuned for boosting on tuning cells: a = {a}, T = {T}")
        print(f"System chosen on tuning cells by AURC: {chosen}\n")
        print("Table 5 (test cells unless marked tuning):")
        print(t7.set_index("system").T.round(4).to_string(), "\n")
        print("Supplementary Table S1:")
        print(t8.round(4).to_string(index=False), "\n")
        print("By temperature (selected system):")
        print(cond[cond.group == "temperature"].round(4).to_string(index=False), "\n")
        print("Calibration size (selected system):")
        print(cs.round(4).to_string(index=False), "\n")
    return found, chosen


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--figure5", action="store_true", help="also draw Figure 5 (needs the TUM data)")
    args = ap.parse_args()
    found, chosen = run(figure5_too=args.figure5)
    expected = json.load(open(EXPECTED))
    bad = compare(found, expected["values"])
    if chosen != expected["chosen_system"]:
        bad.append(("chosen_system", expected["chosen_system"], chosen))
    print(f"Compared {len(expected['values'])} values with the manuscript: "
          + ("all match." if not bad else f"{len(bad)} differ:"))
    for b in bad:
        print("  ", b)
    print(f"Tables and figures written to {OUTDIR}/")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()

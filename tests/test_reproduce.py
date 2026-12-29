"""Checks that run in seconds. Tests that need the TUM data or PyTorch are skipped when those are absent."""
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import reproduce_tables as rt                                    # noqa: E402
from circuits import NP, zfrom                                    # noqa: E402

HAVE_TUM = os.path.exists(os.path.join(ROOT, "data", "tum", "m1838532", "Impedance_data",
                                       "Impedance_data_with_ECM_A.txt"))


@pytest.fixture(scope="module")
def outputs():
    return rt.load_outputs()


def test_outputs_are_consistent(outputs):
    n = len(outputs["label"])
    assert n == 10130
    assert set(np.unique(outputs["split"])) == {"tune", "cal", "test"}
    assert (outputs["split"] == "test").sum() == 4950
    for k in ("p_boost_ens", "p_resnet"):
        assert outputs[k].shape[1:] == (n, 3)
        assert np.allclose(outputs[k].sum(-1), 1, atol=1e-6)
    assert outputs["bic"].shape == (n, 3)


def test_manuscript_values_are_reproduced(outputs, tmp_path):
    found, chosen = rt.run(outdir=str(tmp_path), quiet=True)
    expected = json.load(open(rt.EXPECTED))
    assert chosen == expected["chosen_system"]
    assert rt.compare(found, expected["values"]) == []


def test_guarantee_holds_on_test_cells(outputs):
    """For every system and every certified risk level, the error among answered test spectra
    stays below the target (Section 4.5)."""
    S, _ = rt.systems(outputs)
    t7, _ = rt.table7(outputs, S)
    for _, row in t7.iterrows():
        for r in (2, 5, 10, 20):
            if row[f"answered_{r}"] > 0:
                assert row[f"error_{r}"] <= r / 100, (row.system, r)


def test_sgr_returns_none_when_nothing_can_be_certified():
    conf = np.linspace(1, 0, 100)
    err = np.ones(100, bool)
    assert rt.sgr(conf, err, 0.05) is None


def test_circuits_match_training_module():
    pytest.importorskip("torch")
    import bat
    rng = np.random.default_rng(0)
    f = np.logspace(-2, 3, 30)
    for k in range(3):
        v = rng.normal(0, 1, (4, NP[k]))
        v[:, bat.LIN[k, :NP[k]]] = rng.uniform(0.5, 1, (4, bat.LIN[k, :NP[k]].sum()))
        assert np.allclose(zfrom(k, v, f), bat.zfrom(k, v, f))


@pytest.mark.skipif(not HAVE_TUM, reason="TUM data not downloaded (see download_data.py)")
def test_formula_reproduces_authors_fits():
    """Our impedance formula, evaluated at the authors' parameters, reproduces the measured spectra."""
    from tum_data import load_records
    df = load_records()
    s = df.sample(300, random_state=0)
    err = [np.median(np.abs(zfrom(r.y, r.p_authors[None], r.f)[0] - r.Z) / np.abs(r.Z)) for r in s.itertuples()]
    assert np.median(err) < 0.005


@pytest.mark.skipif(not HAVE_TUM, reason="TUM data not downloaded (see download_data.py)")
def test_records_align_with_outputs(outputs):
    from tum_data import load_records, check_alignment
    df = load_records()
    assert check_alignment(df, outputs)
    assert np.array_equal(df.y.values, outputs["label"])
    assert np.array_equal(df["set"].values.astype(str), outputs["split"])

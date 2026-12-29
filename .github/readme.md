# Guaranteed-risk abstention for equivalent-circuit identification in EIS

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE) [![tests](https://github.com/syaifulub/eis-risk-abstention/actions/workflows/tests.yml/badge.svg)](https://github.com/syaifulub/eis-risk-abstention/actions/workflows/tests.yml)

Code for the manuscript

> S. Anam, A. Zarkasi and A. H. Jamaluddin, *An expert system with guaranteed-risk abstention for equivalent-circuit identification in electrochemical impedance spectroscopy: from simulated benchmarks to measured spectra* (submitted to Expert Systems with Applications).

The system proposes a circuit with a learned classifier, fits every candidate circuit by complex nonlinear least squares (CNLS) and scores it by BIC, optionally fuses the two, and answers only when its confidence passes a threshold set by selective classification with guaranteed risk (Geifman & El-Yaniv, 2017). Conformal prediction returns sets of plausible circuits for the spectra it does not answer.

## Walkthrough notebook

[`notebooks/walkthrough.ipynb`](notebooks/walkthrough.ipynb) goes through the main results step by step, with outputs stored so it reads on GitHub without running: the split by cell, Table 5 checked against the manuscript, the risk–coverage curve with the certified 5 % threshold, conformal sets, the label budget for a new domain, the calibrated out-of-library check (threshold 3.59 from the battery calibration cells) on battery, STF70, SOEC and PEMFC spectra, averaging two classifiers when target labels are few, and the stress-test tables. It runs in under a minute with the light dependencies:

```bash
pip install -r requirements-light.txt jupyter
jupyter notebook notebooks/walkthrough.ipynb
```

## Reproduce the measured-spectra results in one minute

```bash
pip install -r requirements-light.txt
python reproduce_tables.py
```

This recomputes Table 5 (four systems on six held-out cells: agreement with 95% cell-bootstrap intervals, guaranteed-risk abstention at 2, 5, 10 and 20%, class-conditional conformal sets), Supplementary Table S1 (logistic regression, random forest, gradient boosting, DRT peak counting, CNLS + BIC, Bayesian WAIC ranking with and without plausibility filter), the per-temperature numbers, the calibration-size study and Figure 4 from the released model outputs in `intermediate/tum_outputs.npz`, and compares 104 values with those in the manuscript. It needs no data download. With the TUM data in place (below), `python reproduce_tables.py --figure5` also draws Figure 5.

`intermediate/tum_outputs.npz` holds, for each of the 10,130 TUM spectra, the identifiers (cell, temperature, loop, state of charge), the circuit chosen by the dataset's authors and the cell split, together with the outputs of the original run: class probabilities of every classifier, BIC and fitted parameters of the three candidate circuits, DRT peak counts (test cells) and WAIC values (200-spectrum subsample).

## Data

```bash
python download_data.py
```

downloads the Keysight cells from Zenodo and verifies the TUM and LiPo archives against the checksums of the versions used, once you have placed those two archives in `data/` (they are served through browser pages). See `data/README.md`.

## Tests

```bash
pytest -q tests
```

checks that the released outputs are consistent, that every value in the manuscript is reproduced, that the risk guarantee holds on the test cells for every system and level, and, when the TUM data are present, that our impedance formula reproduces the authors' fits (median relative error below 0.5%) and that the data align with the released outputs. GitHub Actions runs the first part on every push.

## Repository contents

| Path | Contents |
|---|---|
| `reproduce_tables.py` | Recomputes Sections 4.4–4.5 (Table 5, Supplementary Table S1, Figures 4–5) from the released outputs (see above). |
| `download_data.py` | Fetches and verifies the battery datasets. |
| `circuits.py`, `tum_data.py` | Battery circuit formulas (numpy only) and the reader for the TUM data. |
| `intermediate/tum_outputs.npz`, `expected_results.json` | Released model outputs and the manuscript values they must reproduce. |
| `intermediate/tum_fit_kk.npz` | For every TUM spectrum, the Kramers–Kronig residual and the ratio of the selected circuit's CNLS residual to it; calibrates the out-of-library threshold. |
| `notebooks/walkthrough.ipynb` | Walkthrough of the main results, executed (see above). |
| `tests/` | The tests above. |
| `bat.py` | Battery circuits, feature encoding, ResNet-1D, training and CNLS (`fit_one`, `all_job`, `multistart_job`), used to produce the outputs. |
| `qs.py`, `qsml.py`, `qsfit.py`, `qsbench.py` | QuantumScape nine-circuit benchmark: impedance formulas, ResNet-1D and training, CNLS, Hua & Shen–style fitting benchmark. |
| `eis_fit.py` | Circuits and CNLS for the five-circuit simulated benchmark. |
| `experiments/01_simulated_benchmark.py` | Five-circuit simulator, classifier and architecture comparison, ResNet + CNLS/BIC with abstention, reproduction of Hua & Shen (2023), DE/SA baselines (Sections 4.1–4.2). |
| `experiments/02_dummy_cell_protocol.py`, `02b_dummy_cell_protocol.ipynb` | Dummy-cell validation protocol and its rehearsal on virtual instrument files (supplementary material). |
| `experiments/03_quantumscape.py` | QuantumScape benchmark: training, CNLS of nine circuits, fusion, conformal sets, guaranteed risk, noise ablation, failure analysis, Figures 2–3 (Sections 4.2–4.3). |
| `experiments/04_measured_batteries.py` | Measured battery spectra from raw data to all outputs: simulated training library, ResNet, CNLS, classical classifiers, gradient boosting, selection on tuning cells, DRT, WAIC (Sections 4.4–4.5). |
| `experiments/04b_bayes_waic.py`, `04b_bayes_sens.py` | Re-implementation of the AutoEIS evaluation stage (NUTS + WAIC), run as separate processes: `python 04b_bayes_waic.py <part> <nparts>`. |
| `second.py`, `experiments/05_second_domain.py` | Section 4.6 (stress test on other electrochemical systems) (SOEC stack, PEM fuel cell, STF70 electrode): L–R0–n×(R‖CPE) library, Kramers–Kronig check, boosting and ResNet trained on simulated spectra, CNLS + BIC, DRT, and the out-of-library check whose threshold is calibrated on the battery calibration cells (needs the TUM data). Unlike 01–04, this is a standalone script: `python experiments/05_second_domain.py DATA_DIR OUT_DIR` (about 55 min on two cores). |
| `results_second_domain/` | Its outputs (per-spectrum and per-set tables) and a blank labelling sheet (Nyquist + DRT of the 100 SOEC spectra) for repeating the analysis with expert labels. |
| `experiments/07_stf70_series.py` | Section 4.6, the four expert-labelled STF70 electrode spectra (MOST Wiedzy, CC BY-NC; download them yourself): library and classifiers per frequency range, CNLS + BIC, DRT and the out-of-library check. Output in `results_second_domain/STF70_series_results.csv`. |
| `experiments/06_label_budget.py`, `results_label_budget/` | Label budget for a new domain (Section 5.4, Supplementary S4): smallest calibration set that can certify a risk, and resampling of cells versus spectra per cell. Runs in seconds from `intermediate/tum_outputs.npz`: `python experiments/06_label_budget.py OUT_DIR`. |

### About the experiment scripts

The `experiments/0*_*.py` files are the analysis **as it was run**, cell by cell, exported from the run record. They regenerate the released outputs but are not a polished pipeline:

- Each `# %%` block is one cell, headed by what it did. Cells that raised an error were left out.
- `# NEW KERNEL` marks where the Python session was restarted; cells before the next marker share state. Run the blocks in order in an interactive session (VS Code or Jupyter "run cell").
- Blocks marked `[bash]` are shell commands, kept as comments.
- They expect `CS_WORKDIR` to point to the repository root (`export CS_WORKDIR=$(pwd)`) and cache intermediate files in `.cache/`; `data/README.md` shows how to link the downloaded data there.
- Long steps (CNLS of all 10,130 measured spectra: about 35 min on two cores; Bayesian WAIC on 200 spectra: about 1 h) save their results in `.cache/`.

The QuantumScape results (Sections 4.2–4.3) are reproduced only by rerunning `experiments/03_quantumscape.py`; their intermediate files are too large to include.

## Installation for the full experiments

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export CS_WORKDIR=$(pwd)
```

Tested with Python 3.13 on CPU (no GPU needed).

## Main results (measured battery spectra, six held-out cells)

| System | Agreement with authors' circuit | Answered at 5 % guaranteed risk (error) |
|---|---|---|
| Gradient-boosting ensemble (selected on tuning cells) | 94.1 % | 89.0 % (2.4 %) |
| ResNet-1D + BIC fusion | 84.4 % | 21.8 % (2.7 %) |
| DRT peak counting | 78.3 % | – |
| Bayesian ranking by WAIC (AutoEIS stage, 200 spectra) | 17.5 % | – |

## Citation

Please cite the article once published (details to be added). Repository: https://github.com/syaifulub/eis-risk-abstention

## License

The code is released under the [MIT License](LICENSE).

The MIT License covers the code and the files produced by it in this repository. The public datasets that the analyses read are not redistributed here and keep their own licences (listed in `data/README.md`); in particular, the STF70 electrode spectra are CC BY-NC, so results derived from them should be reused under those terms.


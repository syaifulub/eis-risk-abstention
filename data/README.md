# Data

No data are redistributed here. `python download_data.py` fetches or verifies them:

| Dataset | Used in | Source | How |
|---|---|---|---|
| TUM battery spectra with fitted ECM | Section 4.8 | Lin et al. (2026), mediaTUM, doi:10.14459/2025mp1838532 | Download the zip by hand into `data/`; the script unpacks it to `data/tum/` and checks both text files by SHA-256. |
| LiPo LP-503562-IS-3 EIS, capacity, ECM | Section 4.8 | Galeotti et al. (2023), Data in Brief 50, 109561, doi:10.1016/j.dib.2023.109561; data doi:10.17632/stcppt2r68.1 | Download the zip by hand into `data/`; the script unpacks it to `data/lipo/` and checks all 7,005 files with one combined SHA-256. |
| EIS data of 54 21700 cells (Keysight) | Section 4.8 | Moertelmaier, Kasper & Clark (2025), Zenodo, doi:10.5281/zenodo.15422339 (CC BY 4.0) | Downloaded automatically to `data/keysight/` and checked against Zenodo's MD5 sums. The manuscript used 53 cells; ID34 was not in the copy analysed. |
| QuantumScape EIS benchmark (AutoECM) | Sections 4.4–4.7 | https://github.com/BatteryDEV/AutoECM (Schaeffer et al., 2023) | Cloned by the first cell of `experiments/03_quantumscape.py`. |

The five-circuit benchmark (Sections 4.1–4.3) is simulated and needs no download.

`reproduce_tables.py` needs no data for Tables 7–8 and Figure 4; Figure 5 and two of the tests read `data/tum/`.

The as-run experiment scripts in `experiments/` read TUM and LiPo from `.cache/opendata/` and the Keysight cells from `data/keysight/`. To run them, link the downloaded folders there:

```bash
mkdir -p .cache/opendata
ln -s ../../data/tum .cache/opendata/tum
ln -s ../../data/lipo .cache/opendata/lipo
```

With all 54 Keysight cells, the Keysight numbers can differ slightly from the manuscript, which used 53 (without ID34); remove `data/keysight/ID34.csv` to match it.

# arXiv paper: sim-to-real CV mechanism classification

Everything for the paper lives here; `src/` is unchanged from the course submission.

| File | What it does |
|---|---|
| `experiments.py` | One run per seed: source ResNet1D-18, stress test, sign canonicalization, AdaBN, DANN (shared / frozen BN), ADDA, few-shot, feature baselines. Writes `results/seed{N}.json`. |
| `analyze.py` | Aggregates all seeds into `results/summary.md`, `results/table_*.tex`, and `results/fig_*.pdf/png`. |
| `main.tex`, `refs.bib` | The paper. Build with `latexmk -pdf main.tex`. |
| `generate_sim_wsl.py` | Regenerates `data/simulated/simulated_cvs.npz` with ElectroKitty (needs a C++ compiler; we ran it in WSL). |

## Blocking publication

The PDF marks each of these with a red `[TODO: ...]`.

**Data provenance (Zane / Karl).** If any curves are dropped or relabeled, rebuild
`data/real/processed/real_cvs.npz` and rerun everything (~3 h for 10 seeds).
- [ ] **Hoar 2022 Fig. 1** (`hoar_2022_fig1{a..e}_{fast,slow}.json`, 5 samples): the caption describes the panels as a schematic of the mechanisms. Hoar's experimental CVs are in Fig. 3. Confirm that these are measurements, or replace them with Fig. 3.
- [ ] **Brown 2015 Figs. 3a, 3b, 6** (`brown_2015_fig3a_slow`, `fig3b_fast`, `fig6_ec_{fast,slow}`, 3 samples): Brown's paper is about a CV simulator, and only Fig. 2 is labeled experimental. Confirm that these are measured, or drop them.
- [ ] **Sandford 2019 Fig. 4a** (`sandford_2019_fig4a_ec_*`, 1 sample): the source calls this EC′ (catalytic); it is labeled EC here. Keep it with a footnote, or drop it.

**Citations** (`todo` fields in `refs.bib`; confirm each against the publisher record):
- [ ] `hoar2025echemnet`: author list, year, volume, pages
- [ ] `sheng2024`: full author list
- [ ] `brown2015`: DOI
- [ ] `costentin2019`: journal, volume, pages, DOI
- [ ] `electrokitty2025`: everything except first author and venue
- [ ] `duck2026`: authors, volume, pages, DOI
- [ ] `echemdb`: canonical citation
- [ ] Final literature pass for other ML-for-CV work (`main.tex`, Related Work)

**Paper and submission:**
- [ ] Karl's sign-off on the draft and the author order
- [ ] Affiliations and emails (`main.tex` title block)
- [ ] Public repository URL (`main.tex`, "Code and data")
- [ ] License statement for code and data, including whether the source papers' terms allow redistributing the digitized curves
- [ ] arXiv endorsement for cs.LG (needed for a first submission to the category)

## Reproduce

```bash
# data/simulated/simulated_cvs.npz: from the shared data zip, or regenerate:
#   (WSL) python paper/generate_sim_wsl.py data/simulated 3000 6
# from the repo root:
PYTHONHASHSEED=0 python paper/experiments.py --seeds 0 1 2 3 4 5 6 7 8 9   # ~17 min/seed on a GTX 1060
python paper/analyze.py
cd paper && latexmk -pdf main.tex
```

`PYTHONHASHSEED=0` is required because `CVDataset` seeds its augmentation RNG with `hash(split)`.
Runs are deterministic (deterministic cuDNN, no AMP).

Environment: Python 3.12, torch 2.11 (cu126), numpy 2.x, scikit-learn 1.9, xgboost 3.4, scipy, matplotlib.
`experiments.py` aliases `np.trapz` to `np.trapezoid` for `src/data/cv_features.py` on NumPy 2.

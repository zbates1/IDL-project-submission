# Results (10 seeds, 22 real CVs)

Real class counts: {'E': 7, 'EC': 12, 'ECE': 1, 'DISP1': 2}. Chance (uniform, 4 classes) = 25.0%; prior-matched random = 40.9%; always-majority (EC) = 54.5%.

| Method | Sim test acc | Real acc (mean ± sd) | Real 95% CI (bootstrap) | p vs 25% | p vs majority | Seeds differing from source (McNemar p<.05) |
|---|---|---|---|---|---|---|
| Features + LR | 0.720 ± 0.000 | 18.2% ± 0.0% | [4.5%, 36.4%] | 0.838 | 1.000 | 0/10 |
| Features + RF | 1.000 ± 0.000 | 21.8% ± 3.4% | [7.3%, 38.6%] | 0.677 | 0.999 | 0/10 |
| Features + XGBoost | 0.999 ± 0.000 | 13.6% ± 0.0% | [0.0%, 27.3%] | 0.939 | 1.000 | 0/10 |
| ResNet1D-18 (source only) | 1.000 ± 0.000 | 30.9% ± 7.3% | [16.4%, 46.8%] | 0.301 | 0.991 | — |
| + sign canonicalization | — | 30.9% ± 7.3% | [16.4%, 46.8%] | 0.301 | 0.991 | 0/10 |
| + AdaBN | 0.365 ± 0.098 | 25.9% ± 4.6% | [10.5%, 43.2%] | 0.483 | 0.998 | 0/10 |
| + DANN (original BN handling) | 0.492 ± 0.117 | 25.5% ± 3.6% | [9.5%, 43.6%] | 0.483 | 0.998 | 0/10 |
| + DANN (BN frozen) | 1.000 ± 0.000 | 24.1% ± 8.4% | [11.4%, 38.2%] | 0.677 | 0.999 | 0/10 |
| + ADDA | 0.272 ± 0.034 | 23.6% ± 9.0% | [15.0%, 33.2%] | 0.677 | 0.999 | 0/10 |

## Predicted class distribution on real CVs (pooled over seeds)

| Method | DISP1 | E | EC | ECE |
|---|---|---|---|---|
| True labels | 9% | 32% | 55% | 5% |
| Features + LR | 5% | 23% | 5% | 68% |
| Features + RF | 28% | 32% | 20% | 20% |
| Features + XGBoost | 55% | 18% | 0% | 27% |
| ResNet1D-18 (source only) | 26% | 45% | 15% | 13% |
| + sign canonicalization | 35% | 38% | 15% | 12% |
| + AdaBN | 39% | 21% | 28% | 12% |
| + DANN (original BN handling) | 31% | 23% | 29% | 17% |
| + DANN (BN frozen) | 30% | 32% | 10% | 28% |
| + ADDA | 24% | 25% | 21% | 30% |

Few-shot (1 labeled real CV per class, FC head only, 20 splits x 10 seeds): 34.8% ± 12.1% on the remaining 18 curves.

## Real accuracy by input-spec group (mean over seeds)

| Group | n | Features + LR | Features + RF | Features + XGBoost | ResNet1D-18 (source only) | + sign canonicalization | + AdaBN | + DANN (original BN handling) | + DANN (BN frozen) | + ADDA |
|---|---|---|---|---|---|---|---|---|---|---|
| A: 6 rates, in range | 4 | 25% | 25% | 25% | 40% | 40% | 65% | 60% | 25% | 35% |
| B: 6 rates, out of range | 2 | 50% | 50% | 50% | 65% | 65% | 60% | 50% | 65% | 25% |
| C: 2-4 rates | 6 | 33% | 15% | 17% | 18% | 18% | 12% | 17% | 18% | 18% |
| D: 1 rate | 10 | 0% | 19% | 0% | 28% | 28% | 12% | 12% | 19% | 22% |
| Raw source data (Sheng 2024) | 11 | 18% | 18% | 18% | 35% | 35% | 35% | 31% | 24% | 22% |
| Digitized from figures | 11 | 18% | 25% | 9% | 26% | 26% | 16% | 20% | 25% | 25% |

## Simulated test set under real-data input mismatches (source-only model)

| Condition | Accuracy (mean ± sd) |
|---|---|
| Clean (6 distinct rates) | 100.0% ± 0.0% |
| One rate (0.1 V/s) ×6 | 72.5% ± 7.7% |
| One rate (1.0 V/s) ×6 | 61.5% ± 8.7% |
| Two rates (0.1, 1.0 ×5) | 64.1% ± 8.2% |
| Current sign flipped | 27.2% ± 8.5% |
| Sweep time-reversed | 24.8% ± 0.8% |
| Rate channel ×0.1 | 95.4% ± 7.0% |
| Rate channel ×2 | 87.9% ± 11.6% |
| Digitized (32 pts, 2 dp) | 89.6% ± 0.6% |

+ DANN (original BN handling): final-epoch real acc 25.5%, max-over-epochs (selected on real labels, as in the course version) 30.0%.

+ DANN (BN frozen): final-epoch real acc 24.1%, max-over-epochs (selected on real labels, as in the course version) 33.6%.

## Real curves

| Source | Label | Distinct traces | Rates in 0.1-1 V/s | Raw | Group |
|---|---|---|---|---|---|
| brown_2015_fig2_experimental | E | 1 | False | False | D: 1 rate |
| brown_2015_fig3a | E | 1 | False | False | D: 1 rate |
| brown_2015_fig3b | E | 1 | True | False | D: 1 rate |
| brown_2015_fig6_ec | EC | 2 | True | False | C: 2-4 rates |
| hoar_2022_fig1a | EC | 2 | True | False | C: 2-4 rates |
| hoar_2022_fig1b | E | 2 | True | False | C: 2-4 rates |
| hoar_2022_fig1c | ECE | 2 | True | False | C: 2-4 rates |
| hoar_2022_fig1e | DISP1 | 2 | True | False | C: 2-4 rates |
| sandford_2019_fig4a_ec_100mM | EC | 1 | True | False | D: 1 rate |
| sandford_2019_fig4a_ec_10mM | EC | 1 | True | False | D: 1 rate |
| sandford_2019_fig5b | DISP1 | 4 | False | False | C: 2-4 rates |
| zenodo_sheng_2024_fig1e | E | 6 | True | True | A: 6 rates, in range |
| zenodo_sheng_2024_fig2a_0mM | E | 6 | False | True | B: 6 rates, out of range |
| zenodo_sheng_2024_fig2a_10mM | EC | 6 | True | True | A: 6 rates, in range |
| zenodo_sheng_2024_fig2a_15mM | EC | 6 | True | True | A: 6 rates, in range |
| zenodo_sheng_2024_fig2a_20mM | EC | 6 | True | True | A: 6 rates, in range |
| zenodo_sheng_2024_fig2a_5mM | EC | 6 | False | True | B: 6 rates, out of range |
| zenodo_sheng_2024_fig4c_0eq | E | 1 | False | True | D: 1 rate |
| zenodo_sheng_2024_fig4c_106eq | EC | 1 | False | True | D: 1 rate |
| zenodo_sheng_2024_fig4c_264eq | EC | 1 | False | True | D: 1 rate |
| zenodo_sheng_2024_fig4c_26eq | EC | 1 | False | True | D: 1 rate |
| zenodo_sheng_2024_fig4c_53eq | EC | 1 | False | True | D: 1 rate |
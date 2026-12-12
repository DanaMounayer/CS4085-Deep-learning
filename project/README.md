# LABEEB | لبيب

### Adaptive Tiny Deep Learning for Smart Water Desalination

Course project for **CS4085 Deep Learning**, Effat University, Fall 2026 (supervisor Dr. Naila Marir).
Team project by **Dana Al Mounayer** and **Jwdee Alamam**.

This folder is a copy of the team repository [JudyAlimam/LABEEB](https://github.com/JudyAlimam/LABEEB), where the full commit history lives. The Colab notebooks still clone that repository when they run.

**Final report:** [Final Report.pdf](docs/Final%20Report.pdf) · **Poster:** [Final Poster.pdf](docs/Final%20Poster.pdf) · **Video demo (1.5 min):** [watch on Google Drive](https://drive.google.com/file/d/14Kmmq1lRtkXpZm8enIC4NkdDJgfezRdd/view) · [LABEEB_Demo.mp4](video/LABEEB_Demo.mp4)

## Overview

LABEEB predicts **permeate flow** (fresh-water output, L/min) of a reverse-osmosis desalination unit from a 10-second window of sensor readings.
A small distilled LSTM (TinyDL) makes every prediction first and estimates its own uncertainty with MC Dropout. Only when it is unsure does LABEEB call a larger LSTM. A rule-based scheduler (simulated) chooses where each model runs.

| Model | Description |
|---|---|
| M0 | LSTM baseline, single prediction |
| M1 | Same LSTM + MC Dropout (prediction + uncertainty) |
| M2 | Small student LSTM distilled from M1, keeps MC Dropout |
| LABEEB | Run M2; if uncertainty > threshold, call M1 |

**Stack:** Python, PyTorch, Google Colab (T4 GPU), ptflops, pandas, Matplotlib, LaTeX (ACL format).

## Key results

On validation (3 seeds, all costs measured on one CPU in one session):

- **M2 is 15.8× smaller than M1** (5,793 vs 91,425 parameters, 0.025 MB).
- **LABEEB stays within 4.4% of M1's RMSE** while sending only 20% of inputs to M1, so it is **47% faster** (1.70 vs 3.23 ms per prediction) and uses **74% fewer MACs**.
- **Uncertainty-based routing beats random routing** at every threshold (0.231 vs 0.240 RMSE at 20%).
- On the held-out test set (88% unseen ocean-wave WEC-Sim data), all models land within the seed spread (RMSE 0.196 to 0.205 L/min). Uncertainty still helps at low flow (0.247 → 0.222) but misses the largest ocean-wave errors, which the report discusses as the main limitation.

| Model | Val RMSE (L/min) | Params | MACs (M) | Latency ms, median | Test RMSE |
|---|---|---|---|---|---|
| M0 baseline | 0.199 ± 0.001 | 91,425 | 3.7 | 0.99 | 0.196 ± 0.016 |
| M1 MC Dropout (T=10) | 0.221 ± 0.002 | 91,425 | 37.0 | 3.23 | 0.201 ± 0.018 |
| M2 distilled (T=10) | 0.244 ± 0.005 | 5,793 | 2.2 | 1.05 | 0.205 ± 0.013 |
| LABEEB (tau = 80th pct) | 0.231 ± 0.003 | both | 9.6 | 1.10 (mean 1.70) | 0.204 ± 0.013 |

Full tables: [results/final/main_table.csv](results/final/main_table.csv), [results/final/labeeb.csv](results/final/labeeb.csv), [results/test/test_table.csv](results/test/test_table.csv).

![Accuracy vs latency](results/final/fig_accuracy_vs_latency.png)

## Contributions

- **Jwdee Alamam:** Milestone 2: M0 architecture and training, reference baselines, model-cost profiling with ptflops, M1/M2 design and the experiment plan.
- **Dana Al Mounayer:** Item 3 and the final stage: M1 training with MC Dropout and uncertainty evaluation, M2 knowledge distillation and its ablation, same-CPU profiling and LABEEB routing, test-set evaluation and error analysis, the final report, poster and video demo.
- **Both:** proposal, literature review, data check and file-level split, and the milestone reports.

## Folder structure

```
project/
├── scripts/         data check, splits, models, training, profiling, evaluation, plots
├── notebooks/       Colab notebooks 01-07; runs/ holds notebooks 04-06 with their outputs
├── results/         metrics (JSON/CSV) and figures for M0, M1, M2, LABEEB and the test set
├── splits/          exact train / validation / test file lists
├── data/README.md   how to download the NREL dataset (data is not in the repo)
├── docs/            proposal, milestone reports, Item 3 report, final report, poster, LaTeX source, design notes
├── video/           1.5 min demo video
└── requirements.txt
```

| Document | Description |
|---|---|
| [Proposal](docs/LABEEB__Item1_Proposal.pdf) | Motivation, research question, method, hypotheses |
| [Milestone 1](docs/LABEEB_Item2_Milestone1.pdf) · [report](docs/LABEEB_Item2_Milestone1_Report.pdf) | Literature, research gap, dataset check and split |
| [Milestone 2 report](docs/LABEEB_Item2_Milestone2_Report.pdf) | Methodology and M0 results |
| [Item 3 report](docs/LABEEB_Item3_Report.pdf) | M1, M2 and LABEEB results on validation |
| [Final report](docs/Final%20Report.pdf) | Full paper with test-set results and error analysis |
| [Poster](docs/Final%20Poster.pdf) | Final project poster |
| [AI Day poster](docs/AI%20Day%20Poster.pdf) | Poster presented at the AI Day (participation) |
| [Design notes](docs/M1_M2_design.md) · [Experiment plan](docs/experiment_plan.md) | What M1 and M2 change and why; experiments E1-E6 |

## How to run

**Colab:** open the notebooks in order, `notebooks/01_data_check_and_split.ipynb` to `notebooks/07_test_and_error_analysis.ipynb` (use a T4 GPU runtime for training). Notebooks 04 to 06 download zips with the model weights, which the next notebook asks you to upload. Weights are not stored in the repository.

**Locally:**
```bash
cd project
pip install -r requirements.txt
# download and unzip the data into data/raw/ (see data/README.md)
python scripts/explore_data.py --data data/raw --out results/data_check
python scripts/make_splits.py  --data data/raw --out splits --seed 42
for s in 42 43 44; do python scripts/train.py --model m0 --seed $s --data data/raw; done
for s in 42 43 44; do python scripts/train.py --model m1 --seed $s --data data/raw --save-weights; done
for s in 42 43 44; do python scripts/train.py --model m2 --seed $s --data data/raw --save-weights; done
python scripts/evaluate.py     --data data/raw --results results
```

## Dataset

NREL, *Experimental Wave Desalination Data with Variable Feed and Pressure Input* (2025), CC BY 4.0.
30 CSV files, 240,041 readings (one every 0.25 s), split by whole file: 18 train, 5 validation, 7 test.

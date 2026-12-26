# Reproducing CALF, Tables 1 and 2

Long-term forecasting (Table 1) and short-term forecasting on M4 (Table 2). Only the CALF column is rerun, with the team's patched copy of the official code in `tables_3_4/CALF/`. Settings come from the authors' scripts in `CALF/scripts/`.

Each configuration runs with 3 seeds (2021, 2022, 2023) and two sets of loss weights, because the paper and the code disagree:

| Weights | Feature loss | Output loss |
|---|---|---|
| `code` (run.py defaults, used by the authors' scripts) | 0.01 | 1 |
| `paper` (λ1 and λ2 in the paper) | 1 | 0.01 |

## Data

Not in Git. Download it from the links in `CALF_official/README.md` and place it like this:

```
tables_1_2/datasets/
├── all_six_datasets/   ETT-small/  weather/  electricity/  traffic/ ...
└── m4/                 M4-info.csv  training.npz  test.npz  submission-Naive2.csv ...
```

## Setup

```
cd tables_3_4
python -m venv .venv && source .venv/bin/activate   # or: uv venv --python 3.11 .venv
pip install -r requirements.txt
python prepare_assets.py                             # GPT-2 (6 layers) and PCA embeddings in CALF/assets/
```

## Run

From `tables_1_2/`, with the environment active:

```
python make_jobs.py table1 > jobs/table1.jsonl    # ETT x4 + Weather: 120 runs
python make_jobs.py table2 > jobs/table2.jsonl    # M4, 6 patterns: 36 runs
python make_jobs.py table1_large > jobs/table1_large.jsonl   # ECL and Traffic (expensive, optional)
python run_jobs.py jobs/table1.jsonl              # add --parallel 2 if the GPU has room
python compare.py
```

`run_jobs.py` skips finished jobs, so it can be stopped and restarted. Logs are in `logs/`, metrics in `results/raw/metrics.jsonl`, tables in `results/`.

## Changes to the official code

On top of the changes listed in `tables_3_4/README.md`:

- `exp/exp_short_term_forecasting.py`: M4 forecasts are saved in one folder per run (`m4_results/CALF_<des>/`) instead of a single shared folder, so seeds do not overwrite each other. The M4 scores are appended to `--metrics_path`.

## Notes

- The paper (arXiv v3) only gives averages over the 4 horizons, so `compare.py` compares averages.
- `--n_heads`, `--d_ff`, `--dropout` and `--enc_in` appear in the authors' scripts but are not used by the CALF model for forecasting.
- The authors' scripts use a learning rate of 0.0001 for ETTm2 and 0.001 for M4, while the paper states 0.0005 for all datasets. The `paper` runs use 0.0005 everywhere; the `code` runs keep the script values.

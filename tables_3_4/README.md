# Reproducing CALF (arXiv 2403.07300), Tables 3 and 4

Only the CALF columns are rerun. Official code: github.com/Hank0626/CALF, commit 50e7270, copied into `CALF/` with small patches. Reference values per horizon come from version 2 of the paper (Tables 12 and 13).

## Average over the four horizons, 3 seeds (2021, 2022, 2023)

Table 3, few-shot, 10% of the training data (MSE / MAE):

| Dataset | Paper | Losses off | Code weights | Paper weights |
|---|---|---|---|---|
| ETTm1 | 0.504 / 0.462 | 0.505 / 0.461 | 0.545 / 0.480 | 0.509 / 0.466 |
| ETTm2 | 0.302 / 0.330 | 0.302 / 0.337 | 0.306 / 0.340 | 0.309 / 0.342 |
| ETTh1 | 0.644 / 0.541 | 0.652 / 0.544 | 0.702 / 0.566 | 0.636 / 0.532 |
| ETTh2 | 0.419 / 0.427 | 0.461 / 0.445 | 0.449 / 0.443 | 0.486 / 0.459 |

Table 4, zero-shot (MSE / MAE):

| Pair | Paper | Code weights | Paper weights |
|---|---|---|---|
| h1 to m1 | 0.755 / 0.574 | 0.759 / 0.574 | 0.763 / 0.573 |
| h1 to m2 | 0.316 / 0.355 | 0.316 / 0.355 | 0.318 / 0.358 |
| h2 to m1 | 0.836 / 0.586 | 0.839 / 0.587 | 0.843 / 0.592 |
| h2 to m2 | 0.319 / 0.360 | 0.320 / 0.361 | 0.319 / 0.361 |

Code weights: feature 0.01, output 1. Paper weights: feature 1, output 0.01.

## Changes to the official code

- Import `get_peft_model`; load the PCA file with `weights_only=False`; `np.Inf` becomes `np.inf`.
- `--train_drop_last 0` keeps partial training batches. Used for all 10% runs except the published-script setup `fs_script`.
- `--target_data ETTm1,ETTm2` tests one trained model on both targets.
- `--seed`, `--gpt_path`, `--metrics_path`, `--save_outputs`; `--vali_eval 1` turns GPT-2 dropout off during validation (not used in these runs).
- Data loader workers set to 0. Library versions are newer than the authors' (`requirements.txt`).

## Problems in the published few-shot scripts

- ETTh1 and ETTh2 use 5% of the data. With full batches of 256 only, horizons 192 and 336 get no training step, and 720 crashes.
- Both alignment losses are set to 0 on all four datasets.

## Rerun

```
python prepare_assets.py
python make_jobs.py table3 > jobs/table3.jsonl
python make_jobs.py table4 > jobs/table4.jsonl
python compare.py
```

The ETT files go in `CALF/datasets/ETT-small/`. Results: `results/average.csv`, `results/per_horizon.csv`, `results/runs.csv`.

import argparse
import json

HORIZONS = [96, 192, 336, 720]
M4_PATTERNS = ["Yearly", "Quarterly", "Monthly", "Weekly", "Daily", "Hourly"]

# Paths are relative to tables_3_4/CALF, where the commands run.
DATA = "../../tables_1_2/datasets"
LONG = f"{DATA}/all_six_datasets"
METRICS = "../../tables_1_2/results/raw/metrics.jsonl"

# Loss weights: the code's defaults vs the values written in the paper.
WEIGHTS = {
    "code": {"feature_w": 0.01, "output_w": 1.0},
    # Paper settings: loss weights lambda1 = 1, lambda2 = 0.01 and learning rate 0.0005 for every dataset
    # (the scripts use 0.0001 for ETTm2 and 0.001 for M4).
    "paper": {"feature_w": 1.0, "output_w": 0.01, "learning_rate": 0.0005},
}

COMMON = {
    "is_training": 1, "model": "CALF", "d_model": 768, "n_heads": 4, "d_ff": 768, "dropout": 0.3,
    "gpt_layers": 6, "itr": 1, "r": 8, "lora_alpha": 32, "lora_dropout": 0.1, "num_workers": 0,
    "word_embedding_path": "assets/wte_pca_500.pt", "gpt_path": "assets/gpt2_6l",
    "metrics_path": METRICS, "epoch_test": 0,
}

# From scripts/long_term_forecasting/*.sh. tmax 20 and cos 1 are the run.py defaults.
ETT_L1 = {"task_loss": "l1", "feature_loss": "l1", "output_loss": "l1"}
SMOOTH = {"task_loss": "smooth_l1", "feature_loss": "smooth_l1", "output_loss": "smooth_l1"}
LONG_TERM = {
    "ETTh1": {"root_path": f"{LONG}/ETT-small/", "data": "ETTh1", "batch_size": 256, "learning_rate": 0.0005,
              "train_epochs": 100, "patience": 10, **ETT_L1},
    "ETTh2": {"root_path": f"{LONG}/ETT-small/", "data": "ETTh2", "batch_size": 256, "learning_rate": 0.0005,
              "train_epochs": 100, "patience": 5, **ETT_L1},
    "ETTm1": {"root_path": f"{LONG}/ETT-small/", "data": "ETTm1", "batch_size": 256, "learning_rate": 0.0005,
              "train_epochs": 100, "patience": 5, **ETT_L1},
    "ETTm2": {"root_path": f"{LONG}/ETT-small/", "data": "ETTm2", "batch_size": 256, "learning_rate": 0.0001,
              "train_epochs": 100, "patience": 5, **ETT_L1},
    "weather": {"root_path": f"{LONG}/weather/", "data": "custom", "batch_size": 64, "learning_rate": 0.0005,
                "train_epochs": 100, "patience": 5, **SMOOTH},
    "electricity": {"root_path": f"{LONG}/electricity/", "data": "custom", "batch_size": 32,
                    "learning_rate": 0.0005, "train_epochs": 20, "patience": 5, "tmax": 10, **SMOOTH},
    "traffic": {"root_path": f"{LONG}/traffic/", "data": "custom", "batch_size": 8, "learning_rate": 0.0005,
                "train_epochs": 10, "patience": 5, "tmax": 10, **SMOOTH},
}

# From scripts/short_term_forecasting/m4.sh. seq_len and pred_len are set by the code per pattern.
M4 = {"root_path": f"{DATA}/m4", "data": "m4", "features": "M", "batch_size": 512, "learning_rate": 0.001,
      "train_epochs": 200, "patience": 20, "task_loss": "smape", "output_loss": "mase",
      "feature_loss": "smooth_l1"}


def command(args):
    return "python run.py " + " ".join(f"--{k} {v}" for k, v in args.items())


def long_term(dataset, horizon, seed, weights):
    # --des carries weights and seed so every run gets its own checkpoint folder.
    des = f"{weights}_s{seed}"
    args = {"task_name": "long_term_forecast", "model_id": f"{dataset}_{horizon}", "data_path": f"{dataset}.csv",
            "seq_len": 96, "label_len": 0, "pred_len": horizon, "seed": seed, "des": des,
            **COMMON, **LONG_TERM[dataset], **WEIGHTS[weights]}
    return {"id": f"{dataset}-{horizon}-{des}", "cmd": command(args)}


def short_term(pattern, seed, weights):
    des = f"{weights}_s{seed}"
    args = {"task_name": "short_term_forecast", "model_id": f"m4_{pattern}", "seasonal_patterns": pattern,
            "seed": seed, "des": des, **COMMON, **M4, **WEIGHTS[weights]}
    return {"id": f"m4-{pattern}-{des}", "cmd": command(args)}


def campaign(name, seeds, weights):
    if name == "pilot":
        return [long_term("ETTh1", 96, seeds[0], weights[0])]
    if name == "table1":
        datasets = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "weather"]
    elif name == "table1_large":
        datasets = ["electricity", "traffic"]
    elif name == "table2":
        return [short_term(p, s, w) for w in weights for s in seeds for p in M4_PATTERNS]
    else:
        raise ValueError(name)
    return [long_term(d, h, s, w) for w in weights for d in datasets for h in HORIZONS for s in seeds]


parser = argparse.ArgumentParser()
parser.add_argument("name", choices=["pilot", "table1", "table1_large", "table2"])
parser.add_argument("--seeds", type=int, nargs="+", default=[2021, 2022, 2023])
parser.add_argument("--weights", nargs="+", choices=list(WEIGHTS), default=["code", "paper"])
options = parser.parse_args()
for item in campaign(options.name, options.seeds, options.weights):
    print(json.dumps(item))

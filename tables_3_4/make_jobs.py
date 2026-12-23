import argparse
import json

HORIZONS = [96, 192, 336, 720]
ETT = {
    "ETTh1": {"learning_rate": 0.0005, "patience": 10},
    "ETTh2": {"learning_rate": 0.0005, "patience": 5},
    "ETTm1": {"learning_rate": 0.0005, "patience": 5},
    "ETTm2": {"learning_rate": 0.0001, "patience": 5},
}
CODE_WEIGHTS = {"feature_w": 0.01, "output_w": 1.0}
PAPER_WEIGHTS = {"feature_w": 1.0, "output_w": 0.01}


def job(tag, data, horizon, seed, **options):
    args = {
        "root_path": "./datasets/ETT-small/", "data_path": f"{data}.csv", "is_training": 1,
        "task_name": "long_term_forecast", "model_id": tag, "model": "CALF", "data": data,
        "seq_len": 96, "label_len": 0, "pred_len": horizon, "batch_size": 256, "lradj": "type1",
        "train_epochs": 100, "d_model": 768, "n_heads": 4, "d_ff": 768, "dropout": 0.3,
        "enc_in": 7, "c_out": 7, "gpt_layers": 6, "itr": 1, "tmax": 20, "cos": 1,
        "r": 8, "lora_alpha": 32, "lora_dropout": 0.1, "num_workers": 0, "seed": seed,
        "word_embedding_path": "assets/wte_pca_500.pt", "gpt_path": "assets/gpt2_6l",
    } | ETT[data] | options
    flags = " ".join(f"--{k} {v}" for k, v in args.items())
    return {"id": f"{tag}-{data}-{horizon}-s{seed}", "cmd": f'python run.py {flags} --metrics_path "$PPTI_OUT/metrics.jsonl"'}


def campaign(name, seeds):
    if name == "pilot":
        return [job("code", "ETTh1", 96, 2021, **CODE_WEIGHTS)]
    if name == "table1":
        return [job(tag, d, h, s, **w) for tag, w in (("code", CODE_WEIGHTS), ("paper", PAPER_WEIGHTS))
                for d in ETT for h in HORIZONS for s in seeds]
    if name == "table6":
        variants = {"sup": (0, 0), "sup_feat": (0.01, 0), "sup_out": (0, 1.0)}
        return [job(tag, "ETTh1", h, s, feature_w=f, output_w=o) for tag, (f, o) in variants.items()
                for h in HORIZONS for s in seeds]
    if name == "table3":
        fewshot = {"ETTh1": {"percent": 5, "patience": 10}, "ETTh2": {"percent": 5, "patience": 10, "learning_rate": 0.001},
                   "ETTm1": {"percent": 10}, "ETTm2": {"percent": 10}}
        off = {"feature_w": 0, "output_w": 0}
        published = [job("fs_script", d, h, s, **(fewshot[d] | off)) for d in ETT for h in HORIZONS for s in seeds
                     if not (fewshot[d]["percent"] == 5 and h == 720)]
        fixed = {"fs10_off": off, "fs10_code": CODE_WEIGHTS, "fs10_paper": PAPER_WEIGHTS}
        return published + [job(tag, d, h, s, **(fewshot[d] | w | {"percent": 10, "train_drop_last": 0}))
                            for tag, w in fixed.items() for d in ETT for h in HORIZONS for s in seeds]
    if name == "table4":
        zeroshot = {"ETTh1": {"learning_rate": 0.001, "train_epochs": 5}, "ETTh2": {"learning_rate": 0.0001}}
        return [job(tag, d, h, s, **(o | w | {"patience": 1, "zero_shot": 1, "target_data": "ETTm1,ETTm2"}))
                for tag, w in (("zs_code", CODE_WEIGHTS), ("zs_paper", PAPER_WEIGHTS))
                for d, o in zeroshot.items() for h in HORIZONS for s in seeds]
    raise ValueError(name)


parser = argparse.ArgumentParser()
parser.add_argument("name", choices=["pilot", "table1", "table3", "table4", "table6"])
parser.add_argument("--seeds", type=int, nargs="+", default=[2021, 2022, 2023])
options = parser.parse_args()
for item in campaign(options.name, options.seeds):
    print(json.dumps(item))

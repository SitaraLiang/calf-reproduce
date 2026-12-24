import argparse
import json
from pathlib import Path

import pandas as pd

HORIZONS = [96, 192, 336, 720]
FEW_SHOT = {
    "ETTm1": [(0.468, 0.445), (0.479, 0.446), (0.499, 0.463), (0.572, 0.496)],
    "ETTm2": [(0.190, 0.268), (0.257, 0.311), (0.323, 0.334), (0.441, 0.410)],
    "ETTh1": [(0.468, 0.457), (0.550, 0.501), (0.581, 0.521), (0.978, 0.685)],
    "ETTh2": [(0.314, 0.360), (0.404, 0.411), (0.458, 0.452), (0.502, 0.487)],
}
ZERO_SHOT = {
    "ETTh1>ETTm1": [(0.767, 0.564), (0.753, 0.570), (0.745, 0.575), (0.758, 0.590)],
    "ETTh1>ETTm2": [(0.218, 0.301), (0.278, 0.334), (0.338, 0.369), (0.431, 0.418)],
    "ETTh2>ETTm1": [(0.897, 0.589), (0.864, 0.584), (0.816, 0.585), (0.768, 0.589)],
    "ETTh2>ETTm2": [(0.225, 0.310), (0.283, 0.342), (0.340, 0.373), (0.429, 0.418)],
}

parser = argparse.ArgumentParser()
parser.add_argument("--raw", default="results/raw/calf-t34")
parser.add_argument("--out", default="results")
options = parser.parse_args()

rows = []
for path in sorted(Path(options.raw).rglob("metrics.jsonl")):
    run = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        run[r["target"]] = r
    for r in run.values():
        a = r["args"]
        pair = f"{r['source']}>{r['target']}" if a["zero_shot"] else r["source"]
        rows.append({"table": 4 if a["zero_shot"] else 3, "setup": a["model_id"], "data": pair,
                     "horizon": a["pred_len"], "seed": a["seed"], "mse": r["mse"], "mae": r["mae"]})
runs = pd.DataFrame(rows)
reference = pd.DataFrame([
    {"table": t, "data": d, "horizon": h, "paper_mse": v[0], "paper_mae": v[1]}
    for t, table in ((3, FEW_SHOT), (4, ZERO_SHOT)) for d, values in table.items() for h, v in zip(HORIZONS, values)])

grouped = runs.groupby(["table", "setup", "data", "horizon"])[["mse", "mae"]].agg(["mean", "std", "count"])
grouped.columns = ["_".join(c) for c in grouped.columns]
full = grouped.reset_index().drop(columns="mae_count").rename(columns={"mse_count": "seeds"})
full = full.merge(reference, on=["table", "data", "horizon"])
full["mse_gap_%"] = 100 * (full.mse_mean / full.paper_mse - 1)
full["mae_gap_%"] = 100 * (full.mae_mean / full.paper_mae - 1)

columns = ["mse_mean", "paper_mse", "mae_mean", "paper_mae"]
average = full.groupby(["table", "setup", "data"])[columns].mean().join(
    full.groupby(["table", "setup", "data"]).agg(horizons=("horizon", "count"), runs=("seeds", "sum"))).reset_index()
average["mse_gap_%"] = 100 * (average.mse_mean / average.paper_mse - 1)
average["mae_gap_%"] = 100 * (average.mae_mean / average.paper_mae - 1)

out = Path(options.out)
runs.to_csv(out / "runs.csv", index=False)
full.to_csv(out / "per_horizon.csv", index=False)
average.to_csv(out / "average.csv", index=False)
print(full.round(3).to_string(index=False))
print()
print(average.round(3).to_string(index=False))

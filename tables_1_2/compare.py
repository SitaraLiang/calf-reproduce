from pathlib import Path
import json

import pandas as pd

HERE = Path(__file__).resolve().parent

# Paper, Table 1 (CALF column): MSE, MAE averaged over horizons 96, 192, 336, 720.
TABLE1 = {
    "ETTm1": (0.395, 0.390), "ETTm2": (0.281, 0.321), "ETTh1": (0.432, 0.428), "ETTh2": (0.349, 0.382),
    "weather": (0.250, 0.274), "electricity": (0.175, 0.265), "traffic": (0.439, 0.281),
}
# Paper, Table 2 (CALF column): SMAPE, MASE, OWA.
TABLE2 = {
    "Yearly": (13.351, 3.003, 0.786), "Quarterly": (9.990, 1.164, 0.878),
    "Monthly": (12.643, 0.922, 0.872), "Others": (4.552, 3.092, 0.967),
}


def load(path):
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    long_rows, m4_rows = [], []
    for r in records:
        a = r["args"]
        weights = a["des"].rsplit("_s", 1)[0]
        if a["task_name"] == "long_term_forecast":
            long_rows.append({"data": r["target"], "horizon": a["pred_len"], "weights": weights,
                              "seed": a["seed"], "mse": r["mse"], "mae": r["mae"]})
        elif r.get("task") == "short_term_forecast":
            for group in r["smape"]:
                m4_rows.append({"group": group, "weights": weights, "seed": r["seed"],
                                "smape": r["smape"][group], "mase": r["mase"][group], "owa": r["owa"][group]})
    # A rerun appends a new line: keep the latest result for each run.
    long_df = pd.DataFrame(long_rows).drop_duplicates(["data", "horizon", "weights", "seed"], keep="last")
    m4_df = pd.DataFrame(m4_rows).drop_duplicates(["group", "weights", "seed"], keep="last")
    return long_df, m4_df


def mean_std(df, keys, metrics):
    out = df.groupby(keys)[metrics].agg(["mean", "std", "count"])
    out.columns = ["_".join(c) for c in out.columns]
    return out.reset_index()


def table1(df, out):
    df.sort_values(["weights", "data", "horizon", "seed"]).to_csv(out / "table1_runs.csv", index=False)
    # Only seeds with all 4 horizons enter the average, as in the paper.
    per_seed = df.groupby(["data", "weights", "seed"]).agg(mse=("mse", "mean"), mae=("mae", "mean"),
                                                            horizons=("horizon", "nunique")).reset_index()
    incomplete = per_seed[per_seed.horizons < 4]
    if len(incomplete):
        print("Incomplete (not averaged):\n" + incomplete.to_string(index=False) + "\n")
    avg = mean_std(per_seed[per_seed.horizons == 4], ["data", "weights"], ["mse", "mae"])
    avg = avg.drop(columns="mae_count").rename(columns={"mse_count": "seeds"})
    avg["paper_mse"] = avg.data.map(lambda d: TABLE1.get(d, (None, None))[0])
    avg["paper_mae"] = avg.data.map(lambda d: TABLE1.get(d, (None, None))[1])
    avg["mse_gap_%"] = 100 * (avg.mse_mean / avg.paper_mse - 1)
    avg["mae_gap_%"] = 100 * (avg.mae_mean / avg.paper_mae - 1)
    avg.to_csv(out / "table1_average.csv", index=False)
    print("Table 1 (long-term), mean over horizons, then over seeds\n" + avg.round(3).to_string(index=False))


def table2(df, out):
    avg = mean_std(df, ["group", "weights"], ["smape", "mase", "owa"])
    avg = avg.drop(columns=["mase_count", "owa_count"]).rename(columns={"smape_count": "seeds"})
    for i, metric in enumerate(["smape", "mase", "owa"]):
        avg[f"paper_{metric}"] = avg.group.map(lambda g: TABLE2.get(g, (None,) * 3)[i])
    avg.to_csv(out / "table2_average.csv", index=False)
    print("\nTable 2 (M4)\n" + avg.round(3).to_string(index=False))


out = HERE / "results"
long_df, m4_df = load(out / "raw" / "metrics.jsonl")
if len(long_df):
    table1(long_df, out)
if len(m4_df):
    table2(m4_df, out)

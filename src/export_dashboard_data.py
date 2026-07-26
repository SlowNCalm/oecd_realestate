"""Exports panel + forecast + score data as one JSON file consumed by the interactive
HTML dashboard (outputs/dashboard.html). Keeping data separate from the HTML/JS keeps the
dashboard file readable and makes it trivial to refresh after re-running the model."""
import json
import pandas as pd
from pathlib import Path
from data_prep import build_panel
from model import SCENARIOS

DATA = Path(__file__).resolve().parent.parent / "outputs" / "data"

panel = build_panel()

history = {}
for country, g in panel.groupby("Country"):
    g = g.sort_values("Year")
    history[country] = {
        "years": g["Year"].tolist(),
        "debt_to_gdp": [round(v, 2) for v in g["debt_to_gdp"]],
        "gdp_usd": [round(v, 0) for v in g["gdp_usd"]],
        "fdi_pct_gdp": [round(v, 2) for v in g["fdi_pct_gdp"]],
        "urban_pop_pct": [round(v, 2) for v in g["urban_pop_pct"]],
    }

forecasts = {}
for name in SCENARIOS:
    key = name.replace(" ", "_").lower()
    fc = pd.read_csv(DATA / f"forecast_{key}.csv")
    forecasts[name] = {}
    for country, g in fc.groupby("Country"):
        g = g.sort_values("Year")
        forecasts[name][country] = {
            "years": g["Year"].tolist(),
            "predicted": [round(v, 2) for v in g["predicted_debt_to_gdp"]],
            "ci_lower": [round(v, 2) for v in g["ci_lower"]],
            "ci_upper": [round(v, 2) for v in g["ci_upper"]],
        }

scores = {}
for name in SCENARIOS:
    key = name.replace(" ", "_").lower()
    df = pd.read_csv(DATA / f"investment_scores_{key}.csv", index_col=0)
    scores[name] = {
        country: {
            "composite_score": round(row["composite_score"], 3),
            "debt_level_score": round(row["debt_level_score"], 3),
            "debt_stability_score": round(row["debt_stability_score"], 3),
            "growth_score": round(row["growth_score"], 3),
            "fdi_score": round(row["fdi_score"], 3),
            "urbanization_score": round(row["urbanization_score"], 3),
            "demographic_score": round(row["demographic_score"], 3),
            "debt_mean_forecast": round(row["debt_mean"], 2),
            "gdp_cagr_pct": round(row["gdp_cagr"] * 100, 2),
            "avg_fdi_pct_gdp": round(row["avg_fdi_pct_gdp"], 2),
        }
        for country, row in df.iterrows()
    }

bundle = {
    "history": history,
    "forecasts": forecasts,
    "scores": scores,
    "countries": sorted(panel["Country"].unique().tolist()),
}

out_path = Path(__file__).resolve().parent.parent / "outputs" / "dashboard_data.json"
with open(out_path, "w") as f:
    json.dump(bundle, f)
print("Wrote", out_path, "-", len(bundle["countries"]), "countries")

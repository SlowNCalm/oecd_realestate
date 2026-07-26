"""
Investment scoring: combines the debt forecast (level + stability) with the
real-estate-relevant demand drivers the case calls out (FDI, urbanization,
population growth/migration) into one composite score per country, and picks
the top pick for each scenario.

Composite score (equal-weighted z-scores, all oriented so higher = better):
  - debt_level_score       : -avg predicted debt-to-GDP, 2024-2028 (lower debt = better)
  - debt_stability_score   : -volatility (std dev) of predicted debt-to-GDP, 2024-2028
  - growth_score           : trailing 5yr (2019-2023) nominal GDP CAGR
  - fdi_score              : trailing 5yr avg FDI as % of GDP
  - urbanization_score     : 2023 urban population %, trend-adjusted
  - demographic_score      : trailing 5yr avg population growth % + net migration (scaled)

We deliberately don't let debt dominate the score (tip #4 in the case: "the
lowest debt country isn't necessarily the best investment") - it's one of six
equally-weighted factors.
"""
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "outputs" / "data"

WEIGHTS = {
    "debt_level_score": 1 / 6, "debt_stability_score": 1 / 6, "growth_score": 1 / 6,
    "fdi_score": 1 / 6, "urbanization_score": 1 / 6, "demographic_score": 1 / 6,
}


def zscore(s):
    return (s - s.mean()) / s.std(ddof=0)


def score_scenario(forecast_df, panel, recent_years=(2019, 2020, 2021, 2022, 2023)):
    recent = panel[panel["Year"].isin(recent_years)]

    by_country = forecast_df.groupby("Country")["predicted_debt_to_gdp"].agg(["mean", "std"])
    by_country.columns = ["debt_mean", "debt_std"]

    growth = recent.groupby("Country").apply(
        lambda g: (g.sort_values("Year")["gdp_usd"].iloc[-1] /
                   g.sort_values("Year")["gdp_usd"].iloc[0]) ** (1 / (len(g) - 1)) - 1
        if len(g) > 1 else np.nan
    ).rename("gdp_cagr")

    fdi = recent.groupby("Country")["fdi_pct_gdp"].mean().rename("avg_fdi_pct_gdp")
    urban = panel[panel["Year"] == panel["Year"].max()].set_index("Country")["urban_pop_pct"].rename("urban_pop_pct")
    pop_growth = recent.groupby("Country")["pop_growth_pct"].mean().rename("avg_pop_growth")
    migration = recent.groupby("Country")["net_migration"].mean().rename("avg_net_migration")

    df = pd.concat([by_country, growth, fdi, urban, pop_growth, migration], axis=1).dropna()

    df["debt_level_score"] = zscore(-df["debt_mean"])
    df["debt_stability_score"] = zscore(-df["debt_std"])
    df["growth_score"] = zscore(df["gdp_cagr"])
    df["fdi_score"] = zscore(df["avg_fdi_pct_gdp"])
    df["urbanization_score"] = zscore(df["urban_pop_pct"])
    df["demographic_score"] = zscore(zscore(df["avg_pop_growth"]) + zscore(df["avg_net_migration"]))

    df["composite_score"] = sum(df[col] * w for col, w in WEIGHTS.items())
    return df.sort_values("composite_score", ascending=False)


if __name__ == "__main__":
    from data_prep import build_panel
    panel = build_panel()
    results = {}
    for name in ["base_case", "adverse_scenario", "optimistic_scenario"]:
        fc = pd.read_csv(OUT / f"forecast_{name}.csv")
        ranked = score_scenario(fc, panel)
        results[name] = ranked
        ranked.to_csv(OUT / f"investment_scores_{name}.csv")
        print(f"--- {name}: top 5 ---")
        print(ranked[["composite_score", "debt_mean", "gdp_cagr", "avg_fdi_pct_gdp"]].head(5))
        print()

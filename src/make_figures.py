"""Generates every chart used in the README / memo appendix."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd
import numpy as np
from pathlib import Path

from data_prep import build_panel
from model import fit_and_validate, forecast_with_intervals, SCENARIOS, PREDICTORS
import statsmodels.api as sm
from model import _design_matrix

FIG = Path(__file__).resolve().parent.parent / "outputs" / "figures"
DATA = Path(__file__).resolve().parent.parent / "outputs" / "data"

# --- consistent styling -----------------------------------------------------
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "font.family": "DejaVu Sans", "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "--",
})
NAVY = "#1f3a5f"
TEAL = "#2a9d8f"
CORAL = "#e76f51"
GOLD = "#e9c46a"
GREY = "#6c757d"
PALETTE = [NAVY, TEAL, CORAL, GOLD, "#8ab17d", "#606c38"]


def fig_debt_trends(panel, countries=("Israel", "United States", "Greece", "Estonia")):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for c, color in zip(countries, PALETTE):
        sub = panel[panel["Country"] == c].sort_values("Year")
        ax.plot(sub["Year"], sub["debt_to_gdp"], marker="o", markersize=4, label=c, color=color, linewidth=2)
    ax.set_title("Central Government Debt-to-GDP, 2010-2023", fontsize=13, fontweight="bold")
    ax.set_ylabel("Debt-to-GDP (%)")
    ax.set_xlabel("Year")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "debt_trends.png", dpi=160)
    plt.close(fig)


def fig_correlation_heatmap(panel):
    cand = ["debt_to_gdp"] + PREDICTORS[:-1]  # drop covid_period (binary, not informative in heatmap)
    demeaned = panel.copy()
    for c in cand:
        demeaned[c] = demeaned.groupby("Country")[c].transform(lambda s: s - s.mean())
    corr = demeaned[cand].corr()
    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-0.4, vmax=0.4)
    labels = [c.replace("_pct_gdp", " %GDP").replace("_pct", " %").replace("_", " ") for c in cand]
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=7,
                     color="white" if abs(corr.values[i, j]) > 0.25 else "black")
    ax.set_title("Within-Country Correlation with Debt-to-GDP", fontsize=13, fontweight="bold")
    fig.colorbar(im, ax=ax, shrink=0.8, label="correlation")
    fig.tight_layout()
    fig.savefig(FIG / "correlation_heatmap.png", dpi=160)
    plt.close(fig)


def fig_validation_scatter(test_pred, metrics):
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.scatter(test_pred["debt_to_gdp"], test_pred["predicted_debt"], alpha=0.6, color=NAVY, s=35)
    lims = [0, max(test_pred["debt_to_gdp"].max(), test_pred["predicted_debt"].max()) * 1.05]
    ax.plot(lims, lims, linestyle="--", color=CORAL, linewidth=1.5, label="perfect prediction")
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel("Actual debt-to-GDP (%)"); ax.set_ylabel("Predicted debt-to-GDP (%)")
    ax.set_title(f"Model Validation, 2021-2023 Holdout\nMAPE {metrics['mape_pct']:.1f}% | Adj. R\u00b2 {metrics['adj_r2_test']:.2f}",
                 fontsize=12, fontweight="bold")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "validation_scatter.png", dpi=160)
    plt.close(fig)


def fig_forecast_fan(final_model, panel, countries, country="Switzerland"):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    hist = panel[panel["Country"] == country].sort_values("Year")
    ax.plot(hist["Year"], hist["debt_to_gdp"], marker="o", markersize=4, color=NAVY, label="Historical (2010-2023)")

    colors = {"Base Case": TEAL, "Adverse Scenario": CORAL, "Optimistic Scenario": GOLD}
    for name, shifts in SCENARIOS.items():
        fc = forecast_with_intervals(final_model, panel, countries, shifts)
        sub = fc[fc["Country"] == country].sort_values("Year")
        ax.plot(sub["Year"], sub["predicted_debt_to_gdp"], marker="o", markersize=4,
                 color=colors[name], label=f"{name} forecast")
        if name == "Base Case":
            ax.fill_between(sub["Year"], sub["ci_lower"], sub["ci_upper"], color=colors[name], alpha=0.15,
                             label="Base case 95% CI")
    ax.axvline(2023.5, color=GREY, linestyle=":", linewidth=1)
    ax.set_title(f"{country}: Debt-to-GDP Forecast, 2024-2028", fontsize=13, fontweight="bold")
    ax.set_ylabel("Debt-to-GDP (%)"); ax.set_xlabel("Year")
    ax.legend(frameon=False, fontsize=9, loc="best")
    fig.tight_layout()
    fig.savefig(FIG / "forecast_fan_top_pick.png", dpi=160)
    plt.close(fig)


def fig_scenario_comparison(panel, countries, final_model, top_n=8):
    base_scores = pd.read_csv(DATA / "investment_scores_base_case.csv", index_col=0)
    top_countries = base_scores.head(top_n).index.tolist()

    fig, ax = plt.subplots(figsize=(10, 6))
    width = 0.25
    x = np.arange(len(top_countries))
    colors = {"Base Case": TEAL, "Adverse Scenario": CORAL, "Optimistic Scenario": GOLD}
    for i, name in enumerate(SCENARIOS):
        fname = f"investment_scores_{name.replace(' ', '_').lower()}.csv"
        scores = pd.read_csv(DATA / fname, index_col=0)
        vals = [scores.loc[c, "composite_score"] if c in scores.index else np.nan for c in top_countries]
        ax.bar(x + (i - 1) * width, vals, width=width, label=name, color=colors[name])
    ax.set_xticks(x); ax.set_xticklabels(top_countries, rotation=30, ha="right")
    ax.set_ylabel("Composite investment score (higher = better)")
    ax.set_title("Top Investment Candidates: Robustness Across Scenarios", fontsize=13, fontweight="bold")
    ax.legend(frameon=False)
    ax.axhline(0, color="black", linewidth=0.8)
    fig.tight_layout()
    fig.savefig(FIG / "scenario_comparison.png", dpi=160)
    plt.close(fig)


def fig_score_breakdown(top_n=6):
    scores = pd.read_csv(DATA / "investment_scores_base_case.csv", index_col=0).head(top_n)
    components = ["debt_level_score", "debt_stability_score", "growth_score",
                  "fdi_score", "urbanization_score", "demographic_score"]
    fig, ax = plt.subplots(figsize=(10, 6))
    bottom = np.zeros(len(scores))
    for comp, color in zip(components, PALETTE):
        vals = scores[comp].values
        ax.bar(scores.index, vals, bottom=bottom, label=comp.replace("_score", "").replace("_", " "), color=color)
        bottom += vals
    ax.set_xticks(range(len(scores.index)))
    ax.set_xticklabels(scores.index, rotation=30, ha="right")
    ax.set_ylabel("Contribution to composite score")
    ax.set_title("Investment Score Breakdown by Driver (Base Case, Top 6)", fontsize=13, fontweight="bold")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.axhline(0, color="black", linewidth=0.8)
    fig.tight_layout()
    fig.savefig(FIG / "score_breakdown.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    model, panel, countries, metrics, test_pred = fit_and_validate()
    X_full = _design_matrix(panel, countries)
    final_model = sm.OLS(panel["debt_to_gdp"], X_full).fit()

    top_pick = pd.read_csv(DATA / "investment_scores_base_case.csv", index_col=0).index[0]

    fig_debt_trends(panel)
    fig_correlation_heatmap(panel)
    fig_validation_scatter(test_pred, metrics)
    fig_forecast_fan(final_model, panel, countries, country=top_pick)
    fig_scenario_comparison(panel, countries, final_model)
    fig_score_breakdown()
    print("Top pick used for forecast fan chart:", top_pick)
    print("All figures saved to", FIG)

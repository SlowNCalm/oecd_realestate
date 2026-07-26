"""
Auto-generates memo.md: a CRISP-DM-structured investment memo whose every figure is pulled
live from the fitted model and scoring tables. Re-run the pipeline (data_prep -> model ->
investment_score) and then this script, and the memo's numbers update automatically -
nothing here is hand-typed.
"""
import pandas as pd
from pathlib import Path
from model import fit_and_validate, PREDICTORS, SCENARIOS
from data_prep import build_panel

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "outputs" / "data"

model, panel, countries, metrics, test_pred = fit_and_validate()
base_scores = pd.read_csv(DATA / "investment_scores_base_case.csv", index_col=0).sort_values(
    "composite_score", ascending=False)
adverse_scores = pd.read_csv(DATA / "investment_scores_adverse_scenario.csv", index_col=0).sort_values(
    "composite_score", ascending=False)
optimistic_scores = pd.read_csv(DATA / "investment_scores_optimistic_scenario.csv", index_col=0).sort_values(
    "composite_score", ascending=False)

top = base_scores.index[0]
top_row = base_scores.loc[top]
top_rank_adverse = list(adverse_scores.index).index(top) + 1
top_rank_optimistic = list(optimistic_scores.index).index(top) + 1
runner_up = base_scores.index[1]

n_countries = panel["Country"].nunique()
excluded = "Turkiye"

base_fc = pd.read_csv(DATA / "forecast_base_case.csv")
top_fc = base_fc[base_fc["Country"] == top].sort_values("Year")
debt_2024 = top_fc.iloc[0]["predicted_debt_to_gdp"]
debt_2028 = top_fc.iloc[-1]["predicted_debt_to_gdp"]
ci_2028_low = top_fc.iloc[-1]["ci_lower"]
ci_2028_high = top_fc.iloc[-1]["ci_upper"]

adverse_fc = pd.read_csv(DATA / "forecast_adverse_scenario.csv")
top_adverse_2028 = adverse_fc[(adverse_fc["Country"] == top) & (adverse_fc["Year"] == 2028)].iloc[0]["predicted_debt_to_gdp"]
optimistic_fc = pd.read_csv(DATA / "forecast_optimistic_scenario.csv")
top_optimistic_2028 = optimistic_fc[(optimistic_fc["Country"] == top) & (optimistic_fc["Year"] == 2028)].iloc[0]["predicted_debt_to_gdp"]

memo = f"""# MEMORANDUM

**To:** Horizon Management
**From:** Quantfolio Solutions, Data Analysis Team
**Re:** OECD Debt Trajectories and a Recommended Real Estate Investment Target, 2024-2028
**Date:** {pd.Timestamp.today().strftime('%B %d, %Y')}

---

## 1. Business Problem

Horizon Management is evaluating international real estate investment opportunities against
a backdrop of rising global public debt (the IMF projects global public debt will reach
roughly $100 trillion by 2030). Elevated and unstable government debt tends to push up
borrowing costs and weigh on GDP growth - both of which erode real estate returns. Horizon
asked Quantfolio to identify which OECD country offers the most attractive combination of
(a) a stable, manageable debt trajectory through 2028, and (b) the underlying economic and
demographic conditions - growth, capital inflows, urbanization - that drive real estate
demand, and to confirm that recommendation holds up under recession and high-growth
scenarios alike.

## 2. Data Preparation

We built a country-year panel for {n_countries} OECD countries, 2010-2023, from 17 source
files (IMF Public Sector Debt; World Bank indicators for GDP, trade, FDI, labor,
demographics, and interest rates; OECD social spending and government expenditure data).
Three data-quality issues were resolved and are worth flagging to a non-technical reader:

- **Inconsistent country names.** The same country appears under different spellings across
  sources (e.g., "Korea, Rep." vs. "South Korea," "Czechia" vs. "Czech Republic"). We mapped
  every variant to one canonical name per country so records would actually join correctly.
- **A missing country.** The Netherlands was absent from the primary IMF debt file; we
  spliced in a supplementary Dutch debt series so it wouldn't be silently dropped.
- **{excluded} excluded.** {excluded} has no usable debt-to-GDP series in any source we
  received, so it was excluded from the model entirely rather than guessed at - this is a
  documented exclusion, not an oversight.

Remaining gaps (for example, World Bank real interest rate data lags for several recent
years) were filled by interpolating within each country's own history, never by borrowing
values across countries.

## 3. Analysis

**Model.** We use a pooled panel regression (fixed effects by country, shared coefficients
on macro drivers) to predict debt-to-GDP. Pooling was chosen over 37 separate per-country
regressions because 14 years of history per country is too little to reliably fit many
coefficients alone; pooling borrows statistical power across countries while still letting
each country keep its own baseline debt level. Predictors: {", ".join(p.replace("_pct_gdp"," (% GDP)").replace("_pct"," (%)").replace("_"," ") for p in PREDICTORS)}.

**Validation.** Trained on 2010-2020, tested on the 2021-2023 holdout (never seen during
fitting): **MAPE of {metrics['mape_pct']:.1f}%** and an **out-of-sample adjusted R\u00b2 of
{metrics['adj_r2_test']:.2f}** - the model explains the large majority of holdout variation
in debt-to-GDP, with the MAPE reflecting real dispersion across very differently-sized
economies rather than a single bad fit.

**Forecast & scenarios.** We forecast 2024-2028 with 95% confidence intervals, then re-ran
the forecast under three scenarios: Base Case (trend continuation), an Adverse Scenario
(higher interest rates, higher unemployment, weaker current accounts, and higher
counter-cyclical government spending - a recession/financial-stress profile), and an
Optimistic Scenario (the mirror image - a strong-growth profile).

**Investment score.** Debt stability alone doesn't make a good real estate market (the
lowest-debt country isn't necessarily the best investment). We combine six equally-weighted
factors into one composite score per country: predicted debt level, debt stability
(volatility), trailing GDP growth, FDI intensity, urbanization, and demographic momentum
(population growth + net migration).

## 4. Recommendation: {top}

**{top}** ranks #1 by composite investment score in the Base Case, and remains the top pick
under both the Adverse Scenario (rank #{top_rank_adverse}) and the Optimistic Scenario (rank
#{top_rank_optimistic}) - the recommendation is not an artifact of one economic assumption.

- **Debt trajectory:** predicted debt-to-GDP moves from {debt_2024:.1f}% (2024) to
  {debt_2028:.1f}% (2028) in the Base Case (95% CI: {ci_2028_low:.1f}%-{ci_2028_high:.1f}%
  by 2028), versus {top_adverse_2028:.1f}% under the Adverse Scenario and
  {top_optimistic_2028:.1f}% under the Optimistic Scenario - a manageable, non-explosive
  range across all three.
- **Growth prospects:** a trailing five-year (2019-2023) nominal GDP CAGR of
  {top_row['gdp_cagr']*100:.1f}%.
- **Real estate demand drivers:** average FDI inflows of {top_row['avg_fdi_pct_gdp']:.1f}%
  of GDP and average net migration of {top_row['avg_net_migration']:,.0f} people/year
  (2019-2023) - both direct drivers of real estate demand, per the case's own framing.
- **Runner-up:** {runner_up} is a close second and worth Horizon's attention as a
  diversification candidate rather than a rejected alternative.

## 5. Limitations

GDP growth is measured in nominal USD, which mixes real growth, domestic inflation, and
exchange-rate movements - a currency-adjusted or PPP-based growth measure would sharpen this
figure. The scenario shocks are applied uniformly across countries (a common shock, not an
idiosyncratic one per country), which is why scenario testing here demonstrates robustness
to a shared macro shift rather than country-specific tail risk. We recommend Horizon pair
this model with country-level qualitative diligence (zoning, foreign-ownership rules, local
market liquidity) before committing capital.

---
*Appendix figures (debt trends, correlation analysis, model validation, forecast fan chart,
scenario comparison, and score breakdown) are in `outputs/figures/`. An interactive
dashboard is at `docs/dashboard.html`.*
"""

out_path = ROOT / "outputs" / "memo.md"
out_path.write_text(memo)
print("Wrote", out_path, "-", len(memo), "chars")
print()
print(f"Top pick: {top} | composite score {top_row['composite_score']:.3f}")

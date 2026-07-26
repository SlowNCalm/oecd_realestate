# Global Debt Crisis & OECD Real Estate Investment Model

A predictive analytics case for Quantfolio Solutions: forecast debt-to-GDP for 37 OECD
countries through 2028, stress-test the forecast across three macro scenarios, and rank
countries for real estate investment by combining debt stability with the demand drivers
(FDI, growth, urbanization, demographics) that actually move real estate markets.

**[Open the interactive dashboard](docs/dashboard.html)** &middot; **[Read the memo](outputs/memo.md)**

> The dashboard is a single static HTML file - download it and open it in any browser, or
> enable GitHub Pages on this repo (Settings &rarr; Pages &rarr; branch `main`, folder
> `/docs`) to get a shareable link.

## Headline result

| | |
|---|---|
| Countries modeled | 37 OECD members (Turkiye excluded - no debt data in source) |
| Training window | 2010-2020 &nbsp;&middot;&nbsp; Holdout 2021-2023 &nbsp;&middot;&nbsp; Forecast 2024-2028 |
| Holdout MAPE | ~23.8% |
| Holdout adjusted R² | ~0.86 |
| Top investment pick | **Israel** (#1 across Base, Adverse, and Optimistic scenarios) |

![Model validation](outputs/figures/validation_scatter.png)

## How the model works

**Data.** 17 raw source files (IMF Public Sector Debt; World Bank indicators for GDP, trade,
FDI, labor and demographics; OECD social spending and government expenditure) are merged
into one country-year panel. This required reconciling inconsistent country names across
sources, splicing in a missing Netherlands debt series, and documenting the exclusion of
Turkiye (no usable debt series in any source provided). See `src/data_prep.py` for the full,
commented cleaning logic.

**Model.** A pooled panel OLS regression with country fixed effects: every country shares
the same coefficients on macro drivers, while a country-specific intercept absorbs each
country's structural debt level. This is preferred over fitting 37 separate per-country
regressions, since 14 years of history per country is too little to reliably estimate many
coefficients alone.

![Correlation heatmap](outputs/figures/correlation_heatmap.png)

**Forecast & scenarios.** 2024-2028 predictors are extrapolated per-country from their own
recent trend, then run through the fitted model with 95% prediction intervals. Three
scenarios are tested: **Base Case** (trend continuation), **Adverse** (higher interest
rates/unemployment, weaker current accounts and current-account balances, higher
counter-cyclical spending - a recession profile), and **Optimistic** (the mirror image).

![Forecast fan chart](outputs/figures/forecast_fan_top_pick.png)

**Investment score.** Six equally-weighted factors per country: predicted debt level, debt
stability (volatility), trailing GDP growth, FDI intensity, urbanization, and demographic
momentum. Debt alone doesn't decide the winner - see `src/investment_score.py`.

![Scenario comparison](outputs/figures/scenario_comparison.png)
![Score breakdown](outputs/figures/score_breakdown.png)

## Repo structure

```
data/raw/              raw source CSVs/XLSX as provided in the case
src/
  config.py            OECD country list + name canonicalization
  data_prep.py          cleaning & panel construction
  model.py              fixed-effects OLS, validation, forecasting, scenarios
  investment_score.py    composite investment ranking
  make_figures.py        all PNG charts
  export_dashboard_data.py  bundles results into JSON for the dashboard
  build_dashboard.py      inlines the JSON into docs/dashboard.html
  generate_memo.py        writes outputs/memo.md from live model numbers
  run_all.py              runs every step above in order
outputs/
  data/                  panel.csv, forecasts, investment scores (CSV)
  figures/               chart PNGs
  memo.md                auto-generated CRISP-DM memo
docs/
  dashboard.html         interactive dashboard (also serves as GitHub Pages site)
```

## Reproducing this analysis

```bash
pip install -r requirements.txt
python src/run_all.py
```

This regenerates everything in `outputs/` and `docs/dashboard.html` from the raw data - the
memo and dashboard numbers are never hand-typed, so re-running after a data update keeps
everything in sync.

## Known limitations

- GDP growth is measured in nominal USD (mixes real growth, inflation, and FX movement).
- Scenario shocks are applied uniformly across countries, so scenario testing shows
  robustness to a *common* macro shock rather than country-specific tail risk.
- Composite investment scores are equal-weighted; a real deployment might weight factors by
  Horizon's actual risk preferences.

---
*Built for the AFM244 Predictive Analytics case (Quantfolio Solutions / Horizon Management).
Not investment advice.*

# MEMORANDUM

**To:** Horizon Management
**From:** Quantfolio Solutions, Data Analysis Team
**Re:** OECD Debt Trajectories and a Recommended Real Estate Investment Target, 2024-2028
**Date:** July 26, 2026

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

We built a country-year panel for 37 OECD countries, 2010-2023, from 17 source
files (IMF Public Sector Debt; World Bank indicators for GDP, trade, FDI, labor,
demographics, and interest rates; OECD social spending and government expenditure data).
Three data-quality issues were resolved and are worth flagging to a non-technical reader:

- **Inconsistent country names.** The same country appears under different spellings across
  sources (e.g., "Korea, Rep." vs. "South Korea," "Czechia" vs. "Czech Republic"). We mapped
  every variant to one canonical name per country so records would actually join correctly.
- **A missing country.** The Netherlands was absent from the primary IMF debt file; we
  spliced in a supplementary Dutch debt series so it wouldn't be silently dropped.
- **Turkiye excluded.** Turkiye has no usable debt-to-GDP series in any source we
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
each country keep its own baseline debt level. Predictors: real interest rate (%), current account (% GDP), unemployment (%), inflation (%), gov expenditure (% GDP), net migration, pop growth (%), urban pop (%), covid period.

**Validation.** Trained on 2010-2020, tested on the 2021-2023 holdout (never seen during
fitting): **MAPE of 23.8%** and an **out-of-sample adjusted R² of
0.86** - the model explains the large majority of holdout variation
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

## 4. Recommendation: Israel

**Israel** ranks #1 by composite investment score in the Base Case, and remains the top pick
under both the Adverse Scenario (rank #1) and the Optimistic Scenario (rank
#1) - the recommendation is not an artifact of one economic assumption.

- **Debt trajectory:** predicted debt-to-GDP moves from 63.7% (2024) to
  63.2% (2028) in the Base Case (95% CI: 57.0%-69.3%
  by 2028), versus 65.7% under the Adverse Scenario and
  62.0% under the Optimistic Scenario - a manageable, non-explosive
  range across all three.
- **Growth prospects:** a trailing five-year (2019-2023) nominal GDP CAGR of
  6.5%.
- **Real estate demand drivers:** average FDI inflows of 4.1%
  of GDP and average net migration of 21,914 people/year
  (2019-2023) - both direct drivers of real estate demand, per the case's own framing.
- **Runner-up:** Canada is a close second and worth Horizon's attention as a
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

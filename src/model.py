"""
Predictive model for debt-to-GDP, 2024-2028.

Approach: panel regression with country fixed effects. A pooled OLS lets each
country share the same coefficients on the macro drivers (interest rates,
current account, unemployment, inflation, government expenditure, migration,
population growth, urbanization, COVID shock) while a country-specific
intercept absorbs each country's structural debt level. This is preferred
over fitting 37 separate per-country regressions because each country only
has 14 years of history - far too little to reliably estimate 8+ coefficients
per country. Pooling borrows statistical power across countries while still
letting each one have its own baseline.

Validation: train on 2010-2020, test (holdout) on 2021-2023. We report MAPE
and adjusted R^2 on the held-out years, which is the standard the case asks
for.

Forecasting 2024-2028: each predictor is extrapolated per-country using its
own recent linear trend (last 6 years), then fed through the fitted model.
95% prediction intervals come from the model's forecast standard error.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from pathlib import Path
from data_prep import build_panel
from config import TEST_YEARS, FORECAST_YEARS

PREDICTORS = [
    "real_interest_rate_pct", "current_account_pct_gdp", "unemployment_pct",
    "inflation_pct", "gov_expenditure_pct_gdp", "net_migration",
    "pop_growth_pct", "urban_pop_pct", "covid_period",
]

OUT = Path(__file__).resolve().parent.parent / "outputs"


def _design_matrix(df, countries):
    """Predictors + country fixed effects (dummies), country list fixed so train/test
    and forecast frames always share identical columns."""
    X = df[PREDICTORS].copy()
    dummies = pd.get_dummies(df["Country"], prefix="ctry")
    for c in countries:
        col = f"ctry_{c}"
        if col not in dummies.columns:
            dummies[col] = 0
    dummies = dummies[[f"ctry_{c}" for c in countries]]
    # Drop one dummy to avoid perfect collinearity with the intercept
    dummies = dummies.drop(columns=dummies.columns[0])
    X = pd.concat([X, dummies], axis=1).astype(float)
    X = sm.add_constant(X, has_constant="add")
    return X


def fit_and_validate():
    panel = build_panel()
    countries = sorted(panel["Country"].unique())

    train = panel[~panel["Year"].isin(TEST_YEARS)]
    test = panel[panel["Year"].isin(TEST_YEARS)]

    X_train = _design_matrix(train, countries)
    y_train = train["debt_to_gdp"]
    model = sm.OLS(y_train, X_train).fit()

    X_test = _design_matrix(test, countries)
    y_test = test["debt_to_gdp"]
    pred_test = model.predict(X_test)

    mape = float((abs((y_test - pred_test) / y_test)).mean() * 100)
    # Adjusted R^2 computed on the held-out test set (out-of-sample), not the fitted training R^2
    ss_res = ((y_test - pred_test) ** 2).sum()
    ss_tot = ((y_test - y_test.mean()) ** 2).sum()
    r2_test = 1 - ss_res / ss_tot
    n, k = X_test.shape[0], X_test.shape[1] - 1
    adj_r2_test = 1 - (1 - r2_test) * (n - 1) / (n - k - 1)

    metrics = {
        "mape_pct": mape,
        "r2_test": float(r2_test),
        "adj_r2_test": float(adj_r2_test),
        "r2_train_insample": float(model.rsquared),
        "adj_r2_train_insample": float(model.rsquared_adj),
        "n_train": int(len(train)),
        "n_test": int(len(test)),
    }
    return model, panel, countries, metrics, test.assign(predicted_debt=pred_test)


def _extrapolate_predictor(series_by_year, target_years, recent_window=6):
    """Fit a simple linear trend on the most recent `recent_window` years of a country's
    series and extrapolate forward. Falls back to holding the last value flat if the
    series is constant or too short."""
    years = np.array(sorted(series_by_year.keys()))[-recent_window:]
    vals = np.array([series_by_year[y] for y in years])
    if len(years) < 2 or np.allclose(vals, vals[0]):
        last = vals[-1]
        return {y: last for y in target_years}
    coeffs = np.polyfit(years, vals, 1)
    return {y: float(np.polyval(coeffs, y)) for y in target_years}


def build_forecast_frame(panel, countries, scenario_shifts=None):
    """Build the 2024-2028 predictor frame. scenario_shifts: dict of {predictor: additive
    shift applied uniformly to every country-year} used for scenario analysis."""
    scenario_shifts = scenario_shifts or {}
    rows = []
    for country in countries:
        hist = panel[panel["Country"] == country].set_index("Year")
        for pred in PREDICTORS:
            if pred == "covid_period":
                continue
        extrap = {}
        for pred in PREDICTORS:
            if pred == "covid_period":
                continue
            series = hist[pred].to_dict()
            extrap[pred] = _extrapolate_predictor(series, FORECAST_YEARS)
        for year in FORECAST_YEARS:
            row = {"Country": country, "Year": year, "covid_period": 0}
            for pred in PREDICTORS:
                if pred == "covid_period":
                    continue
                row[pred] = extrap[pred][year] + scenario_shifts.get(pred, 0.0)
            rows.append(row)
    return pd.DataFrame(rows)


def forecast_with_intervals(model, panel, countries, scenario_shifts=None):
    frame = build_forecast_frame(panel, countries, scenario_shifts)
    X = _design_matrix(frame, countries)
    pred = model.get_prediction(X)
    summary = pred.summary_frame(alpha=0.05)
    frame["predicted_debt_to_gdp"] = summary["mean"].values
    frame["ci_lower"] = summary["mean_ci_lower"].values
    frame["ci_upper"] = summary["mean_ci_upper"].values
    return frame


SCENARIOS = {
    "Base Case": {},
    "Adverse Scenario": {
        "real_interest_rate_pct": 2.5,      # borrowing costs rise (financial stress)
        "unemployment_pct": 3.0,             # recession-driven unemployment
        "current_account_pct_gdp": -1.5,     # trade balances worsen
        "gov_expenditure_pct_gdp": 2.0,       # counter-cyclical/stimulus spending rises
        "inflation_pct": -1.0,               # disinflation/deflation risk in a downturn
    },
    "Optimistic Scenario": {
        "real_interest_rate_pct": -1.0,
        "unemployment_pct": -1.5,
        "current_account_pct_gdp": 1.5,
        "gov_expenditure_pct_gdp": -1.0,
        "inflation_pct": 0.5,
    },
}


if __name__ == "__main__":
    model, panel, countries, metrics, test_pred = fit_and_validate()
    print("Validation metrics (2021-2023 holdout):")
    for k, v in metrics.items():
        print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")
    print()
    print(model.summary().tables[0])

    # Refit on the FULL history (2010-2023) for the actual forward forecast, now that the
    # model has been validated on the holdout above.
    X_full = _design_matrix(panel, countries)
    y_full = panel["debt_to_gdp"]
    final_model = sm.OLS(y_full, X_full).fit()

    for name, shifts in SCENARIOS.items():
        fc = forecast_with_intervals(final_model, panel, countries, shifts)
        fc.to_csv(OUT / "data" / f"forecast_{name.replace(' ', '_').lower()}.csv", index=False)
        print(f"Saved forecast: {name}, {len(fc)} rows")

"""
Data preparation: reads every raw source file, reshapes it into a tidy
(Country, Year, value) long format, canonicalizes country names, filters to
the 38 OECD countries and 2010-2023, and merges everything into one
analysis-ready panel dataset.

Data quality decisions made here (documented for the memo):
  1. Country names are inconsistent across sources (e.g. "Korea, Rep." vs
     "South Korea", "Czechia" vs "Czech Republic"). We map every variant to
     one canonical OECD name (see config.py).
  2. The Netherlands is missing from the IMF Public Sector Debt file, so we
     splice in a supplementary series (External/NLPublicDebt.csv).
  3. World Bank "no data" placeholder strings are converted to NaN.
  4. Government expenditure is reported by category; we use the "Total
     function" row (unique per country-year) rather than summing all
     categories, which would double count.
  5. Any country-year with a missing target (debt-to-GDP) is dropped, since
     it cannot be used for training or testing. Missing predictors are
     imputed by linear interpolation within a country's own time series
     (never across countries), and any remaining gaps at the edges are
     forward/back-filled.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from config import canonical_name, COVERAGE_YEARS

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
YEARS = COVERAGE_YEARS  # 2010-2023


def _melt_worldbank(fname, value_name):
    """World Bank format: Country Name, Country Code, Indicator Name, Indicator Code, <year cols>"""
    df = pd.read_csv(RAW / fname)
    year_cols = [c for c in df.columns if str(c).strip().isdigit()]
    long = df.melt(id_vars=["Country Name"], value_vars=year_cols,
                    var_name="Year", value_name=value_name)
    long["Country"] = long["Country Name"].apply(canonical_name)
    long = long.dropna(subset=["Country"])
    long["Year"] = long["Year"].astype(int)
    long[value_name] = pd.to_numeric(long[value_name], errors="coerce")
    long = long[long["Year"].isin(YEARS)]
    return long[["Country", "Year", value_name]]


def load_public_debt():
    """IMF Public Sector Debt (Central Government Debt, % of GDP). First column holds the
    country name with no header; year columns follow. 'no data' strings -> NaN. The
    Netherlands is missing from this source, so we splice in the supplementary series."""
    df = pd.read_csv(RAW / "Public Sector Debt.csv")
    country_col = df.columns[0]
    year_cols = [c for c in df.columns if str(c).strip().isdigit()]
    df = df.rename(columns={country_col: "Country Name"})
    long = df.melt(id_vars=["Country Name"], value_vars=year_cols,
                    var_name="Year", value_name="debt_to_gdp")
    long["Country"] = long["Country Name"].apply(canonical_name)
    long = long.dropna(subset=["Country"])
    long["Year"] = long["Year"].astype(int)
    long["debt_to_gdp"] = pd.to_numeric(long["debt_to_gdp"].replace("no data", np.nan),
                                         errors="coerce")

    # Splice in the Netherlands (missing from the IMF file)
    nl = pd.read_csv(RAW / "NLPublicDebt.csv")
    nl_year_cols = [c for c in nl.columns if str(c).strip().isdigit()]
    nl_long = nl.melt(id_vars=["Country"], value_vars=nl_year_cols,
                       var_name="Year", value_name="debt_to_gdp")
    nl_long["Country"] = "Netherlands"
    nl_long["Year"] = nl_long["Year"].astype(int)
    nl_long["debt_to_gdp"] = pd.to_numeric(nl_long["debt_to_gdp"], errors="coerce")

    long = pd.concat([long[["Country", "Year", "debt_to_gdp"]], nl_long], ignore_index=True)
    long = long[long["Year"].isin(YEARS)]
    return long


def load_gov_expenditure():
    """Government expenditure by category -> take the 'Total function' row (already the
    country-year total; summing all categories would double count)."""
    df = pd.read_csv(RAW / "Government expenditures.csv")
    tot = df[df["GovernmentExpenditure_Label"] == "Total function"].copy()
    tot["Country"] = tot["Economy_Label"].apply(canonical_name)
    tot = tot.dropna(subset=["Country"])
    tot["Year"] = tot["Year"].astype(int)
    tot = tot.rename(columns={"US_dollars_at_current_prices_in_millions_Value": "gov_expenditure_usd_m"})
    tot["gov_expenditure_usd_m"] = pd.to_numeric(tot["gov_expenditure_usd_m"], errors="coerce")
    tot = tot[tot["Year"].isin(YEARS)]
    return tot[["Country", "Year", "gov_expenditure_usd_m"]]


def load_social_spending():
    """OECD long format: Country, TIME_PERIOD, OBS_VALUE."""
    df = pd.read_csv(RAW / "Public social spending as a percentage of GDP.csv")
    df["Country"] = df["Country"].apply(canonical_name)
    df = df.dropna(subset=["Country"])
    df["Year"] = df["TIME_PERIOD"].astype(int)
    df["social_spending_pct_gdp"] = pd.to_numeric(df["OBS_VALUE"], errors="coerce")
    df = df[df["Year"].isin(YEARS)]
    return df[["Country", "Year", "social_spending_pct_gdp"]].drop_duplicates(["Country", "Year"])


def build_panel():
    """Merge every indicator into one Country x Year panel for 2010-2023."""
    debt = load_public_debt()
    gdp = _melt_worldbank("National GDP in USD.csv", "gdp_usd")
    inflation = _melt_worldbank("Annual inflation percentage.csv", "inflation_pct")
    current_account = _melt_worldbank("Current account balance in USD.csv", "current_account_usd")
    exports = _melt_worldbank("Export of goods and services as a percentage of GDP.csv", "exports_pct_gdp")
    imports = _melt_worldbank("Import of goods and services as a percentage of GDP.csv", "imports_pct_gdp")
    fdi = _melt_worldbank("Foreign direct investment in USD.csv", "fdi_usd")
    labour_participation = _melt_worldbank("Labor force participation rate modeled.csv", "labour_participation_pct")
    migration = _melt_worldbank("Net population migration.csv", "net_migration")
    pop_growth = _melt_worldbank("Population growth rate.csv", "pop_growth_pct")
    pop_proportion = _melt_worldbank("Population proportion age 15-64.csv", "working_age_pct")
    profit_tax = _melt_worldbank("Profit tax as a percentage of commercial profit.csv", "profit_tax_pct")
    urban_pop = _melt_worldbank("Proportion of urban population.csv", "urban_pop_pct")
    interest_rate = _melt_worldbank("Real interest rate.csv", "real_interest_rate_pct")
    tax_revenue = _melt_worldbank("Tax revenue as a percentage of GDP.csv", "tax_revenue_pct_gdp")
    labor_force = _melt_worldbank("Total labor force.csv", "total_labor_force")
    unemployment = _melt_worldbank("Unemployment rate.csv", "unemployment_pct")
    gov_exp = load_gov_expenditure()
    social_spending = load_social_spending()

    panel = debt
    for other in [gdp, inflation, current_account, exports, imports, fdi,
                  labour_participation, migration, pop_growth, pop_proportion,
                  profit_tax, urban_pop, interest_rate, tax_revenue, labor_force,
                  unemployment, gov_exp, social_spending]:
        panel = panel.merge(other, on=["Country", "Year"], how="left")

    # Normalize USD-denominated indicators to % of GDP so they are comparable across
    # countries of very different economic size.
    panel["fdi_pct_gdp"] = 100 * panel["fdi_usd"] / panel["gdp_usd"]
    panel["current_account_pct_gdp"] = 100 * panel["current_account_usd"] / panel["gdp_usd"]
    panel["gov_expenditure_pct_gdp"] = 100 * (panel["gov_expenditure_usd_m"] * 1e6) / panel["gdp_usd"]

    # COVID-period dummy (2020-2022) - captures the shock without needing separate covariates
    panel["covid_period"] = panel["Year"].between(2020, 2022).astype(int)

    # Drop rows with no target value at all (can't train or test on these)
    panel = panel.dropna(subset=["debt_to_gdp"])

    # Interpolate missing predictor values within each country's own series (never across
    # countries), then forward/back-fill any remaining edge gaps.
    predictor_cols = [c for c in panel.columns if c not in ("Country", "Year", "debt_to_gdp", "covid_period")]
    panel = panel.sort_values(["Country", "Year"]).reset_index(drop=True)
    panel[predictor_cols] = (
        panel.groupby("Country")[predictor_cols]
        .apply(lambda g: g.interpolate(limit_direction="both"))
        .reset_index(drop=True)
    )
    # Real interest rate has a known World Bank reporting lag (2020-2023 is largely
    # unreported at time of writing for most countries). Linear interpolation can't bridge
    # a gap with no later anchor point, so we carry the last observed value forward as an
    # explicit, documented approximation rather than leaving the model with missing data.
    panel[predictor_cols] = panel.groupby("Country")[predictor_cols].ffill().bfill()

    return panel.reset_index(drop=True)


if __name__ == "__main__":
    panel = build_panel()
    print(panel.shape)
    print(panel["Country"].nunique(), "countries")
    print(panel.isna().sum().sort_values(ascending=False).head(10))
    panel.to_csv(Path(__file__).resolve().parent.parent / "outputs" / "data" / "panel.csv", index=False)

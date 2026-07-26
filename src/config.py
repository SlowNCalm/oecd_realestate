"""
Config: OECD country coverage, canonical naming, and analysis window.
"""

COVERAGE_YEARS = list(range(2010, 2024))          # 2010-2023 training/history window
FORECAST_YEARS = list(range(2024, 2029))          # 2024-2028 forecast window
TEST_YEARS = [2021, 2022, 2023]                   # holdout for validation

# The 38 OECD member countries, using ONE canonical spelling per country.
OECD_COUNTRIES = [
    "Australia", "Austria", "Belgium", "Canada", "Chile", "Colombia", "Costa Rica",
    "Czech Republic", "Denmark", "Estonia", "Finland", "France", "Germany", "Greece",
    "Hungary", "Iceland", "Ireland", "Israel", "Italy", "Japan", "South Korea",
    "Latvia", "Lithuania", "Luxembourg", "Mexico", "Netherlands", "New Zealand",
    "Norway", "Poland", "Portugal", "Slovak Republic", "Slovenia", "Spain", "Sweden",
    "Switzerland", "Turkiye", "United Kingdom", "United States",
]

# Maps every spelling variant found across the raw source files -> canonical name above.
# This is necessary because World Bank, IMF and OECD each name several countries differently.
NAME_MAP = {
    "Czechia": "Czech Republic",
    "Czech Republic": "Czech Republic",
    "Korea, Rep.": "South Korea",
    "Korea, Republic of": "South Korea",
    "Republic of Korea": "South Korea",
    "Korea": "South Korea",
    "South Korea": "South Korea",
    "Slovak Republic": "Slovak Republic",
    "Slovakia": "Slovak Republic",
    "Turkiye": "Turkiye",
    "Turkey": "Turkiye",
    "Türkiye": "Turkiye",
    "United Kingdom": "United Kingdom",
    "United States": "United States",
    "United States of America": "United States",
}


def canonical_name(raw_name: str):
    """Return the canonical OECD country name for a raw label, or None if not an OECD country
    we track (this silently drops the ~230 non-OECD rows present in the World Bank files)."""
    if raw_name is None:
        return None
    name = str(raw_name).strip()
    if name in NAME_MAP:
        name = NAME_MAP[name]
    return name if name in OECD_COUNTRIES else None

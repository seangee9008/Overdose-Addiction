"""
Loaders for the TEDS-A area-level marts (`make data`).

TEDS-A counts treatment admissions (episodes), not people, at facilities that get public funding
(which facilities are covered depends on the state). Only state x year totals are loaded here, and
nothing is ever joined to the NSDUH microdata.
"""
from src import warehouse

WINDOW = (2015, 2024)


def panel():
    """State x year 2015-2024: admissions, CDC state opioid / all-drug deaths, Census population,
    reporting and completeness flags (teds_deaths_state_year mart)."""
    return warehouse.query("select * from teds_deaths_state_year order by state_fips, year")

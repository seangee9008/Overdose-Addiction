# Data inventory

Everything the project uses and what it is for.

| # | Dataset | Level | Gives you | Status | Link |
|---|---|---|---|---|---|
| 1 | CDC VSRR provisional overdose deaths, national + state | state × month | Death trend (12-month-ending totals), by drug indicator | **Downloaded** via `fetch_data.py`. National series extracted to `data/processed/us_<tag>_series.csv` by `analyze_real.py` | https://data.cdc.gov/api/views/xkb8-kh2a/rows.csv?accessType=DOWNLOAD |
| 2 | CDC VSRR provisional overdose deaths, county | county × year/period | The "location" layer, FIPS-coded. **All-drug only**; FIPS lacks leading zeros | **Downloaded** | https://data.cdc.gov/api/views/gb4e-yj24/rows.csv?accessType=DOWNLOAD |
| 3 | NSDUH 2023 public-use microdata | individual | Use, misuse, depression, treatment, demographics. **No geography** | **Downloaded** (Stata; the SAS bundle is CPORT .stc, unreadable without SAS) | https://www.samhsa.gov/data/system/files/media-puf-file/nsduh-2023-ds0001-bndl-data-stata_v2.zip |
| 3b | NSDUH 2023 codebook | n/a | Variable definitions | **Downloaded** | https://www.samhsa.gov/data/system/files/media-puf-file/nsduh-2023-ds0001-info-codebook_v2.pdf |
| 3c | NSDUH combined 2021–2024 + 2024 public-use microdata | individual | The four survey years analysed (opioid misuse, OUD, heroin, demographics, design variables) | **Downloaded** (Stata + codebooks) | https://www.samhsa.gov/data/system/files/media-puf-file/NSDUH-2021_2024-DS0001-bndl-data-stata_v1.zip |
| 4 | CDC/ATSDR Social Vulnerability Index 2022, county | county | Poverty, unemployment, education, housing, etc. | **Downloaded**: official CSV https://svi.cdc.gov/Documents/Data/2022/csv/states_counties/SVI_2022_US_county.csv. Polygons optional via ArcGIS mirror (`--only svi_2022_arcgis_geo`) | Docs: https://www.atsdr.cdc.gov/place-health/media/pdfs/2024/10/SVI2022Documentation.pdf |
| 5 | NSDUH published opioid-misuse % (2021–24) | national | Quick use-vs-death comparison in `analyze_real.py` only | Hard-coded from SAMHSA annual reports; 2023 left missing (published as a range). The main analyses use the microdata (3c) instead | https://www.samhsa.gov/data/ |
| 6 | SAMHSA TEDS-A treatment admissions, 2006–2023 + 2024 | admission (state geography) | Opioid treatment admissions by state, year, substance, age and prior treatment (2015–2024 used) | **Downloaded** (CSV zips, read without unzipping; codebooks) | https://www.samhsa.gov/data/system/files/media-puf-file/TEDS-A-2006_2023-DS0001-bndl-data-csv_v1.zip |
| 7 | Census population estimates (county totals Vintage 2025; state by age 2010–2020 intercensal and Vintage 2025) | county / state × year (× age) | Denominators for death and admission rates | **Downloaded** | https://www2.census.gov/programs-surveys/popest/datasets/ |
| 8 | CDC WONDER Provisional Mortality, monthly | national × month | True monthly death counts (not 12-month-ending) | **Manual export** (see README) into `data/raw/wonder/` | https://wonder.cdc.gov/mcd-icd10-provisional.html |

## Data notes

- **Opioid-specific deaths** are national/state only (`analyze_real.py --indicator "Opioids (T40.0-T40.4,T40.6)" --tag opioids`); the county file has no drug split.
- **True monthly counts** come from the CDC WONDER export; the VSRR files are 12-month-ending totals.
- **Join key.** The CDC county file and SVI both key on county FIPS: dataset 2's FIPS is zero-padded to 5 characters, the two duplicated Virginia FIPS are deduplicated, and Connecticut legacy counties (no SVI 2022 match) are excluded. See `data/DATA_PROFILE.md`.
- **Levels stay separate.** NSDUH cannot be joined to geography and is modelled only at the individual level; CDC, SVI, TEDS-A and Census data are area level.

## Pulling it

```
python fetch_data.py            # all automatic sources into data/raw/ + MANIFEST.json (sha256 per file)
python fetch_data.py --only cdc_state cdc_county
```

Then unzip the NSDUH bundles as in the README and run `make data`.

## Data layer (raw -> Parquet -> dbt -> analysis)

See the pipeline diagram in the README.

| Layer | Where | Built by | Checks |
|---|---|---|---|
| raw | `data/raw/` (git-ignored, never modified) | `fetch_data.py` | sha256 in `data/raw/MANIFEST.json` |
| interim | `data/interim/*.parquet` (git-ignored) | `python -m src.ingest` | pandera schemas (`src/schemas.py`); rows + sha256 in `data/interim/MANIFEST.json` |
| staging | DuckDB views `stg_*` | `dbt build` | dbt tests in `dbt/models/staging/schema.yml` |
| marts | DuckDB tables | `dbt build` | dbt tests in `dbt/models/marts/schema.yml` + `dbt/tests/*.sql` |

Marts (what the analysis reads):

| Mart | Grain | Notes |
|---|---|---|
| `state_deaths_long` | state x indicator x month (complete grid) | `is_row_missing` (no row in the file, e.g. Louisiana has no drug-specific rows) and `is_data_value_missing` (blank, e.g. Florida's drug-specific months); nothing imputed |
| `national_deaths_monthly` | indicator x month, `state = 'US'` | subset of the above |
| `county_deaths_svi` | county x month | FIPS zero-padded; Virginia duplicate rows collapsed; `is_suppressed` with `deaths_reported` NULL and bounds [1, 9] (never 0); inner join to SVI 2022 |
| `county_fips_audit` | one row per issue | counties lost in the CDC-SVI join (CT legacy counties, AK 02261 / 02063 / 02066, CT planning regions) and the duplicate-FIPS rows |
| `nsduh_respondent` | respondent x year (2021-2024) | design variables, demographics, SAMHSA recodes, comparable `OPI_MISUSE` / `OPI_OUD`; -9 = NULL. Individual level: never join to area marts |
| `nsduh_value_labels` | variable x code | Stata value labels |
| `population_annual` | nation / state / county x year (2020-2025) | Census July 1 resident population; nation = 50 states + DC |
| `wonder_deaths_monthly` | series x month | CDC WONDER true monthly counts (manual exports); final / provisional / partial flags; each series' query parameters |
| `wonder_deaths_annual` | series x year | CDC WONDER annual deaths, population and rates (manual exports; may be empty) |
| `deaths_state_year` | state x year | CDC VSRR calendar-year opioid and all-drug deaths (December 12-month-ending); NY = NY + NYC |
| `population_state_age` | state x year x age group | Census state population by TEDS-A age group |
| `state_regions` | state | state FIPS to Census region |
| `teds_state_year` | state x year (2015-2024) | TEDS-A admissions aggregated to state level (area level) |
| `teds_state_year_age` | state x year x age group | TEDS-A primary-opioid admissions split by prior treatment (first-time / prior / missing) |
| `teds_reporting_panel` | state x year (2015-2024) | completeness rule (reports every year, no year-to-year change > 50%) over 2015-2024 and 2015-2023 |
| `teds_deaths_state_year` | state x year | TEDS-A admissions, CDC opioid deaths and Census population together (all area level) |


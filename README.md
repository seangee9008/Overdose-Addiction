# Overdose-Addiction

**Research question:** Is addiction itself declining in the United States, or only overdose mortality?

UCLA Statistics 199 directed research. This repository is the full, reproducible analysis pipeline:
it downloads public federal data, validates it, builds a small DuckDB warehouse with dbt, runs every
analysis, and writes the results with the source of every number.

- **Results:** [`results/RESULTS.md`](results/RESULTS.md) (every table, figure and method note) and
  [`results/FINDINGS.md`](results/FINDINGS.md) (one row per finding with its verdict, evidence and main caveat).
- **Data inventory:** [`DATA.md`](DATA.md).

**AI assistance:** I used an AI coding assistant to help write and debug the code/pipeline and build portions of the README in this repository. I set the
research question, ground rules and decision rules, chose the data, reviewed and ran the code, and wrote the
interpretation.

## Ground rules

- **Real data only.** Nothing is estimated, imputed or filled in; suppressed and missing values stay missing
  (or are bounded, never set to a guess).
- **Every number is labelled with its source** file and definition.
- **Individual-level and area-level data are kept separate.** NSDUH (people) is never joined or modelled
  together with CDC deaths, county SVI or TEDS-A admissions (places); they are compared side by side only.
- **No confounders or mediators are controlled.** All results are descriptive comparisons, not causal effects.
- **Each finding has a written decision rule,** and its verdict (*holds*, *partial*, *fails* or
  *not distinguishable*) comes from applying that rule. Not every rule or method choice was fixed before the
  results were seen; see below.

## What was fixed in advance, and what was not

- **F-row rules (F1–F5):** written before the robustness checks were run. The F4 rule was written before
  the F4 re-test.
- **T-row rules (T1–T4):** written before the 2024 TEDS-A re-run, but **after** the through-2023 TEDS-A
  results had been seen (`TEDS_RULES` in `src/step_t.py`).
- **Not fixed in advance: the TEDS association CI method.** It was changed from the unrestricted wild
  cluster bootstrap-t interval to the test-inversion interval after a first simulation showed 92.3% coverage
  at 15 states (comment above `wild_cluster_ci_inverted` in `src/panel.py`).
- **Not fixed in advance: the 25-percentage-point coding-shift threshold.** The NOPRIOR coding-shift rule
  (`CODING_SHIFT_PP` in `src/step_t.py`) was chosen during the investigation of the 2018 jump in first-time
  admissions.

## Findings at a glance

Full wording, evidence and caveats: [`results/FINDINGS.md`](results/FINDINGS.md).

| Finding | Topic | Verdict |
|---|---|---|
| F1-misuse | Opioid deaths vs NSDUH past-year opioid misuse, 2021 to 2024 | holds |
| F1-OUD | Opioid deaths vs NSDUH past-year opioid use disorder, 2021 to 2024 | partial |
| F2 | Opioid deaths vs NSDUH past-year heroin use, 2021 to 2024 | not distinguishable |
| F3a | Downturn break in the national death series near 2023 | partial |
| F3b | "The 2020 break is not robust" | fails |
| F4 | NSDUH declines within age / sex / race groups (composition) | holds |
| F5 | County death declines by social vulnerability (SVI) quartile | fails |
| T1 | Heroin vs other opiates and synthetics share of TEDS-A opioid admissions | holds |
| T2 | First-time opioid admissions per 100k, ages 18–24 | partial |
| T3 | Opioid deaths vs opioid admissions, 2019 to 2024 | holds |
| T4 | Opioid deaths vs opioid admissions, 2023 to 2024 | holds |

## Analyses

| Step | Data | Method | Code |
|---|---|---|---|
| NSDUH estimates | NSDUH 2021–2024 microdata | survey-weighted percentages, Taylor-linearization SEs (design df = 50), checked against SAMHSA's published estimates | `src/nsduh_estimates.py`, `src/survey.py` |
| A: deaths vs survey | CDC VSRR + NSDUH | difference of log changes, Holm adjustment | `src/step_a.py` |
| B: break timing | CDC VSRR national series | 0/1/2-break piecewise-linear fits, moving-block bootstrap tests | `src/step_b.py`, `src/breaks.py` |
| C: composition | NSDUH | survey-weighted logistic regression, crude vs adjusted; R `svyglm` cross-check | `src/step_c.py`, `src/survey_glm.py`, `R/step_c_svyglm.R` |
| D: county vulnerability | CDC county deaths + SVI 2022 | negative binomial with suppressed (1–9) counts interval-censored, county-clustered SEs | `src/step_d.py`, `src/count_models.py` |
| R: robustness | all of the above | 72 specifications per survey measure, Rao–Wu bootstrap, monthly CDC WONDER quasi-Poisson kink models, county-model variants, decision rules | `src/step_r.py`, `src/segmented.py` |
| T: treatment admissions | TEDS-A 2015–2024 + CDC + Census | state panels with a completeness rule, two-way fixed effects with wild cluster bootstrap (test-inversion CI), studentized state bootstrap with jackknife SE | `src/step_t.py`, `src/teds.py`, `src/panel.py` |

Methods are validated on simulated data with planted truths, including interval coverage at the panel sizes used
(`tests/test_robustness_sims.py`; set `ROBUST_SIMS` to change the number of simulations).

## Known caveats

1. The CDC VSRR series (state and county files) are **12-month-ending totals**, not monthly counts, so a
   change shows up spread over up to 12 months. True monthly counts come from a manual CDC WONDER export.
2. NSDUH opioid misuse (self-reported, mostly prescription pain relievers) and opioid deaths (mostly illicitly
   made fentanyl, T40.4) measure different behaviours in different populations; the household survey also
   misses many people at highest risk.
3. SAMHSA redefined its 2024 opioid misuse / OUD variables; comparable 2021–2023 definitions are rebuilt for
   2024 from codebook components (`src/nsduh.py`).
4. County file: all-drug only, about half of cells suppressed (1–9 deaths), FIPS without leading zeros, two
   Virginia FIPS duplicated each month, and Connecticut legacy counties that do not match SVI 2022 planning
   regions. See `data/DATA_PROFILE.md`.
5. TEDS-A counts treatment **episodes** (not people) at publicly funded facilities; it has no fentanyl-specific
   code ("other opiates and synthetics" also includes prescription opioids and buprenorphine), and only states
   passing the completeness rule are used (35 states, 73% of the population; 28 states with death data, 60%).
   California's prior-treatment coding inflates first-time admissions in 2018–2020, so 2019 is the baseline for
   the first-time analysis.
6. Recent CDC months are provisional and may be revised.

## Reproduce from a clean clone

Requires Python 3.12, [uv](https://docs.astral.sh/uv/), `make` and `unzip`. R with the `survey` package is
optional (Step C cross-check).

```bash
git clone https://github.com/seangee9008/Overdose-Addiction.git
cd Overdose-Addiction
uv venv --python 3.12
uv pip install -r requirements.lock           

# 1. download raw data into data/raw/ (+ MANIFEST.json with sha256), then unzip the NSDUH bundles
.venv/bin/python fetch_data.py
unzip -o data/raw/nsduh_2021_2024_concat_puf_stata.zip -d data/raw/nsduh_2021_2024
unzip -o data/raw/nsduh_2024_puf_stata.zip -d data/raw/nsduh_2024
unzip -o data/raw/nsduh_2023_puf_stata.zip -d data/raw/nsduh_2023   # only for profile_data / notebook
# (TEDS-A zips are read directly; no need to unzip them)

# 2. CDC WONDER monthly counts are a MANUAL export (no download URL): see "CDC WONDER export" below,
#and save each export as data/raw/wonder/<series_name>.csv (or .txt)

# 3. everything else
make all # = make data -> make results -> make robustness -> make teds -> make figures -> make test
```

| Target | What it does | Writes |
|---|---|---|
| `make data` | raw files to validated Parquet (`src/ingest.py`, pandera checks), then `dbt build` (DuckDB marts + data tests) | `data/interim/`, `data/warehouse/overdose.duckdb` |
| `make results` | break-point fits, NSDUH estimates, Steps A–D, then the results report | `outputs/`, `data/processed/`, `results/RESULTS.md` |
| `make robustness` | robustness checks and decision rules | `outputs/robustness/`, `results/FINDINGS.md` |
| `make teds` | TEDS-A analyses | `outputs/teds/` |
| `make figures` | redraw all figures from the committed CSVs (no re-estimation), including the extra figures in `src/figures.py` | `outputs/**/*.png`, `results/RESULTS.md` |
| `make test` | pytest: unit, data-layer and exact-match snapshot tests | n/a |
| `make lint` | ruff | n/a |
| `make ci` | lint + build + tests on the synthetic fixtures (what GitHub Actions runs) | `build/fixtures/` |
| `make docs` | dbt lineage graph (`dbt docs serve --project-dir dbt --profiles-dir dbt` to browse) | `dbt/target/` |
| `make clean` | remove generated data and build files | n/a |

**Snapshot tests.** Every number in `outputs/` and `data/processed/` is checked exactly against
`tests/golden/golden_results.json`, `robustness_golden.json` and `teds_golden.json`, so any change to a result
fails the tests. Re-capture a snapshot (`make golden`, `make golden-robustness`, `make golden-teds`) only after a
deliberate, reviewed change.

If a conda environment is active, the Makefile still uses `.venv/bin/python`; override with
`make all PY=python DBT=dbt`. Docker: see the comments at the top of `Dockerfile`
(`docker build -t overdose-pipeline .`).

### CDC WONDER export (manual)

wonder.cdc.gov -> Provisional Mortality Statistics -> Group By: **Month**; under "Select underlying cause of death"
choose Drug/Alcohol Induced Causes. The export in use (`wonder_drug_induced_monthly`) selected
**"Drug-induced causes"** (all drugs). Tick Export Results / Show Zero Values / Show Suppressed Values. The
ingester records each file's "Query Parameters" in the `wonder_deaths_monthly` mart, so every series documents
its own definition.

## How the pipeline fits together

```mermaid
flowchart LR
    subgraph raw["data/raw/ (downloads, git-ignored, never modified)"]
        R1["CDC VSRR national/state + county"]
        R2["CDC WONDER monthly (manual)"]
        R3["SVI 2022 county"]
        R4["NSDUH 2021-2024 + 2024"]
        R5["TEDS-A 2006-2023 + 2024"]
        R6["Census population"]
    end
    subgraph interim["data/interim/ (Parquet)"]
        I["validated copies + MANIFEST"]
    end
    subgraph wh["data/warehouse/overdose.duckdb (dbt)"]
        S["staging views stg_*"]
        M["area-level marts<br/>(deaths, county + SVI, TEDS, population)"]
        N["individual-level mart<br/>nsduh_respondent"]
    end
    subgraph out["analysis"]
        A["src/step_a..d, step_r, step_t"]
        O["outputs/"]
        RES["results/RESULTS.md, FINDINGS.md"]
    end
    raw -- "src/ingest.py<br/>(pandera checks)" --> interim
    interim -- "dbt build<br/>(data tests)" --> S
    S --> M
    S --> N
    M -- "src/warehouse.py" --> A
    N -- "src/warehouse.py" --> A
    A --> O -- "src/build_results.py" --> RES
```

- **Parquet** is a compressed, typed table format; `data/interim/` holds validated copies of the raw files.
- **pandera** schemas (`src/schemas.py`) check every raw table on the way in; a violation stops the run and
  names the file and column.
- **DuckDB** is a single-file database that runs inside Python. **dbt** builds it: each `dbt/models/**/*.sql`
  file is one view or table, and `schema.yml` files declare the tests.
- The individual-level mart (`nsduh_respondent`) is never joined to the area-level marts.

## Data sources

| Source | Level | File in `data/raw/` |
|---|---|---|
| CDC/NCHS VSRR Provisional Drug Overdose Death Counts, national + state (12-month-ending, 2015 onward) | state × month | `cdc_vsrr_overdose_national_state.csv` |
| CDC/NCHS VSRR provisional county overdose deaths (12-month-ending, all-drug only, 2020 onward) | county × month | `cdc_vsrr_overdose_county.csv` |
| CDC WONDER Provisional Mortality, monthly counts (manual export) | national × month | `wonder/<series>.csv` |
| SAMHSA NSDUH combined 2021–2024 public-use file, Stata (+ codebook) | individual | `nsduh_2021_2024_concat_puf_stata.zip` |
| SAMHSA NSDUH 2024 public-use file, Stata (+ codebook) | individual | `nsduh_2024_puf_stata.zip` |
| SAMHSA NSDUH 2023 public-use file (profiling / notebook only) | individual | `nsduh_2023_puf_stata.zip` |
| SAMHSA TEDS-A 2006–2023 concatenated public-use file (+ codebook) | admission | `teds_a_2006_2023_csv.zip` |
| SAMHSA TEDS-A 2024 public-use file (+ codebook) | admission | `teds_a_2024_csv.zip` |
| CDC/ATSDR Social Vulnerability Index 2022, county | county | `svi_2022_us_county.csv` |
| Census county population totals, Vintage 2025 | county × year | `census_co_est2025_alldata.csv` |
| Census state population by age, 2010–2020 intercensal and Vintage 2025 | state × year × age | `census_sc_est2020int_alldata5.csv`, `census_sc_est2025_alldata5.csv` |

Download URLs are in `fetch_data.py`; checksums and download times are recorded in `data/raw/MANIFEST.json`.
See [DATA.md](DATA.md) for the marts and join keys, and [data/DATA_PROFILE.md](data/DATA_PROFILE.md) for what
the downloaded files contain.

## Layout

```
fetch_data.py analyze_real.py Makefile Dockerfile requirements.txt requirements.lock ruff.toml pytest.ini
src/        ingest.py, schemas.py, warehouse.py              data layer (raw -> Parquet, checks, SQL access)
            cdc.py, nsduh.py, teds.py, teds_codebooks.py     loaders and codebook handling
            breaks.py, segmented.py, survey.py, survey_glm.py, count_models.py, panel.py   estimators
            nsduh_estimates.py, step_a.py ... step_d.py, step_r.py, step_t.py           analyses
            build_results.py, profile_data.py                 reports
dbt/        dbt_project.yml, profiles.yml, models/{staging,marts}, tests/
R/          step_c_svyglm.R (cross-check)
tests/      unit, data-layer and simulation tests; golden/ (snapshots); fixtures/raw/ (SYNTHETIC, for CI)
results/    RESULTS.md, FINDINGS.md (generated)
notebooks/  exploratory notebook
data/raw/        downloads (git-ignored)      data/interim/   Parquet (git-ignored)
data/warehouse/  DuckDB file (git-ignored)    data/processed/ small derived series (committed)
outputs/         charts, CSVs, JSON summaries (committed)
.github/workflows/ci.yml   CI on synthetic fixtures
```

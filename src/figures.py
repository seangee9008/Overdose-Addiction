"""
Extra figures drawn from the committed CSVs in outputs/robustness/. Nothing is re-estimated here.

    python -m src.figures

Writes
  outputs/robustness/f4_odds_ratios.png          crude vs adjusted odds ratios, 2024 vs 2021 (f4_start_years.csv)
  outputs/robustness/county_gap_sensitivity.png  Q4/Q1 county gap ratio under key variants (r3_r4_county_gap.csv)
  outputs/robustness/d_by_start_year.png         d by start year for each survey measure (r1_r2_declines_opioids.csv)
"""
import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

OUT = "outputs/robustness"
BLUE, ORANGE, INK, MUTED = "#2a78d6", "#eb6834", "#1f1e1c", "#52514e"
MEASURES = [("OPI_MISUSE", "Opioid misuse"), ("OPI_OUD", "Opioid use disorder"), ("HERYR", "Heroin use")]


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="x", color="#e4e3df", lw=0.8)
    ax.set_axisbelow(True)


def _note(fig, text):
    fig.text(0.01, 0.01, text, fontsize=8.5, color=MUTED, wrap=True)


def plot_f4_odds_ratios():
    f = pd.read_csv(f"{OUT}/f4_start_years.csv")
    f = f[f.start == 2021]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    _style(ax)
    ax.axvline(1, color=MUTED, lw=0.8)
    for i, (m, lab) in enumerate(MEASURES):
        r = f[f.measure == m].iloc[0]
        for off, kind, col, name in ((-0.12, "crude", BLUE, "crude (year only)"),
                                     (0.12, "adjusted", ORANGE, "adjusted for age, sex, race/ethnicity")):
            est, lo, hi = r[f"{kind}_or"], r[f"{kind}_ci_low"], r[f"{kind}_ci_high"]
            ax.errorbar(est, i + off, xerr=[[est - lo], [hi - est]], fmt="o", color=col, ms=7, capsize=3, lw=2,
                        label=name if i == 0 else None)
    ax.set_xscale("log")
    ax.set_xticks([0.3, 0.5, 0.7, 1, 1.5], ["0.3", "0.5", "0.7", "1", "1.5"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_yticks(range(len(MEASURES)), [lab for _, lab in MEASURES])
    ax.invert_yaxis()
    ax.set_xlabel("Odds ratio, 2024 vs 2021 (log scale; 95% CI)", color=MUTED, fontsize=9)
    ax.set_title("Crude vs adjusted odds ratios, 2024 vs 2021 (NSDUH)", loc="left", fontsize=10.5, color=INK)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    _note(fig, "Survey-weighted logistic regression; odds ratio < 1 means lower odds in 2024.\nClose crude and "
               "adjusted values mean the change is not explained by shifts in age, sex or race/ethnicity.")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(f"{OUT}/f4_odds_ratios.png", dpi=150)
    plt.close(fig)


COUNTY_VARIANTS = [
    ("negative binomial, censored, clusters=county", "Main model (county clusters)"),
    ("negative binomial, censored, clusters=state", "Clustered by state"),
    ("2023 -> 2025 (Step D sensitivity)", "2023 to 2025 instead of 2022 to 2025"),
    ("suppressed set to 1 (no censoring)", "Suppressed counts set to 1"),
    ("suppressed set to 5 (no censoring)", "Suppressed counts set to 5"),
    ("suppressed set to 9 (no censoring)", "Suppressed counts set to 9"),
    ("only counties never suppressed", "Only counties never suppressed"),
]


def plot_county_gap():
    g = pd.read_csv(f"{OUT}/r3_r4_county_gap.csv")
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    _style(ax)
    ax.axvline(1, color=MUTED, lw=0.8)
    labels = []
    for i, (key, lab) in enumerate(COUNTY_VARIANTS):
        r = g[g.variant.str.startswith(key)].iloc[0]
        col = BLUE if i == 0 else MUTED
        ax.errorbar(r.gap_ratio, i, xerr=[[r.gap_ratio - r.ci_low], [r.ci_high - r.gap_ratio]], fmt="o", color=col,
                    ms=7, capsize=3, lw=2)
        labels.append(lab)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlabel("Q4 / Q1 ratio of change ratios (95% CI); > 1: most vulnerable counties declined less",
                  color=MUTED, fontsize=9)
    ax.set_title("County gap ratio by model choice\n(most vs least vulnerable SVI quartile)", loc="left",
                 fontsize=10.5, color=INK)
    _note(fig, "All-drug county overdose deaths, December 2022 to December 2025 unless noted. "
               "Suppressed counts (1-9) are interval-censored except where set to a fixed value.")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(f"{OUT}/county_gap_sensitivity.png", dpi=150)
    plt.close(fig)


def plot_d_by_start_year():
    r = pd.read_csv(f"{OUT}/r1_r2_declines_opioids.csv")
    r = r[(r.death_scale == "count") & (r.variance_method == "shared_design")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    for ax, (m, lab) in zip(axes, MEASURES):
        _style(ax)
        ax.axvline(0, color=MUTED, lw=0.8)
        s = r[r.measure == m].sort_values("start")
        for i, row in enumerate(s.itertuples()):
            ax.errorbar(row.d, i, xerr=[[row.d - row.ci_low], [row.ci_high - row.d]], fmt="o", color=BLUE, ms=7,
                        capsize=3, lw=2)
        ax.set_title(lab, loc="left", fontsize=10, color=INK)
        ax.set_xlabel("d (95% CI)", color=MUTED, fontsize=9)
    axes[0].set_yticks(range(3), [f"{y} to 2024" for y in sorted(r.start.unique())])
    axes[0].invert_yaxis()
    fig.suptitle("Difference in log declines (d) by start year: opioid deaths vs each survey measure",
                 x=0.01, ha="left", fontsize=10.5, color=INK)
    _note(fig, "d = log(death change) - log(survey change); d < 0 means deaths fell proportionally faster. "
               "Opioid death counts (CDC VSRR); survey variance from the shared NSDUH design.")
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    fig.savefig(f"{OUT}/d_by_start_year.png", dpi=150)
    plt.close(fig)


def main():
    plot_f4_odds_ratios()
    plot_county_gap()
    plot_d_by_start_year()
    print("done")


if __name__ == "__main__":
    main()

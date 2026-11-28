"""Build the vector figures and the LaTeX results table from the frozen CPU run."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "cloud"
METHODS = ("linear", "orbit", "ml")
STYLES = [("Linear extrapolation", "#525962", ":"), ("Two-body fit", "#ad611b", "--"),
          ("Learned correction", "#1f4e79", "-")]
HORIZONS = (7, 14, 21, 30)
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":8.5, "axes.spines.top":False,
                     "axes.spines.right":False, "axes.labelsize":9, "pdf.fonttype":42,
                     "lines.linewidth":1.6, "legend.frameon":False})


def evaluation_rows(rows, horizon):
    sample = [r for r in rows if r["group"] == "independent" and r["h"] == horizon and "ml" in r]
    if len(sample) != 96 or len({r["num"] for r in sample}) != 96:
        raise ValueError("Incomplete independent evaluation sample")
    return sample


def log_ticks(axis, ticks):
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(NullFormatter())


def paired_scatter(rows):
    fig, axes = plt.subplots(1, 2, figsize=(6.25, 3.1), sharex=True, sharey=True,
                             layout="constrained")
    bounds = (0.26, 190)
    for ax, lead, panel in zip(axes, (7, 30), "ab"):
        group = evaluation_rows(rows, lead)
        orbit, corrected = np.array([[r["errors"][m]/60 for m in ("orbit", "ml")]
                                     for r in group]).T
        improved = corrected < orbit
        ax.plot(bounds, bounds, lw=0.9, ls="--", color="0.45", zorder=0)
        ax.scatter(orbit[improved], corrected[improved], s=16, color="#1f4e79",
                   alpha=0.74, linewidths=0)
        ax.scatter(orbit[~improved], corrected[~improved], s=18, edgecolors="#ad611b",
                   facecolors="none", linewidths=0.85)
        ax.set(xscale="log", yscale="log", xlim=bounds, ylim=bounds, aspect="equal",
               xlabel="Two-body error (arcmin)", title="")
        ax.set_title(f"({panel})  {lead} days", loc="left", fontsize=10)
        for axis in (ax.xaxis, ax.yaxis):
            log_ticks(axis, (0.3, 1, 3, 10, 30, 100))
        ax.text(.055, .94, f"{improved.sum()} / {len(group)} improved", transform=ax.transAxes,
                va="top", fontsize=8.5)
    axes[0].set_ylabel("Corrected error (arcmin)")
    fig.savefig(HERE/"paired_errors.pdf")
    plt.close(fig)


def field_coverage(rows, field_counts, family_counts):
    fig = plt.figure(figsize=(6.25, 4.65), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[2.1, 1.45])
    first = fig.add_subplot(grid[0, 0])
    axes = [first, fig.add_subplot(grid[0, 1], sharex=first, sharey=first)]
    axes[1].tick_params(labelleft=False)
    bounds = (0.22, 340)
    for ax, h, panel in zip(axes, (7, 30), "ab"):
        group = evaluation_rows(rows, h)
        ax.axvline(5, lw=0.8, ls="-.", color="0.6", zorder=0)
        for method, (label, color, style) in zip(METHODS, STYLES):
            values = np.sort([r["errors"][method]/60 for r in group])
            n = len(values)
            radii = np.r_[bounds[0], values[(values > bounds[0]) & (values < bounds[1])], bounds[1]]
            ax.step(radii, np.searchsorted(values, radii, side="right") / n,
                    where="post", color=color, linestyle=style, label=label)
        ax.set(xscale="log", xlim=bounds, ylim=(-.015, 1.025), xlabel="Field radius (arcmin)")
        log_ticks(ax.xaxis, (0.3, 1, 5, 20, 100, 300))
        ax.set_title(f"({panel})  {h} days", loc="left", fontsize=10)
    axes[0].set_ylabel("Fraction inside field")
    axes[0].legend(loc="lower right", fontsize=7.5)
    changes = fig.add_subplot(grid[1, :])
    comparisons = [
        ("vs. fixed blend", field_counts["field_vs_blend"]),
        ("vs. linear", field_counts["field_vs_linear"]),
        ("vs. two-body", field_counts["field_vs_orbit"]),
        ("vs. orbit-family centre", family_counts),
    ]
    for y, (_, counts) in enumerate(comparisons):
        gained, lost = counts["gained"], counts["lost"]
        changes.barh(y, gained, height=.44, color="#1f4e79")
        changes.barh(y, -lost, height=.44, color="#ad611b")
        changes.text(gained + .8, y, f"{gained} entered", va="center", fontsize=8)
        changes.text(-lost - .8, y, f"{lost} left", ha="right", va="center", fontsize=8)
    changes.axvline(0, color="0.35", lw=.7)
    changes.set(yticks=range(len(comparisons)), yticklabels=[label for label, _ in comparisons],
                xticks=range(0, 61, 10), xlim=(-12, 74), ylim=(-.6, len(comparisons)-.4),
                xlabel="Number of asteroids")
    changes.set_title("(c)  Change in coverage at 7 days, 5 arcmin radius", loc="left", fontsize=10)
    fig.savefig(HERE/"field_coverage.pdf")
    plt.close(fig)


def fixed_cohort(summary):
    groups = summary["groups"]["independent"]
    fig, (ax, right) = plt.subplots(1, 2, figsize=(6.25, 2.72), layout="constrained",
                                    sharex=True)
    for method, (label,color,style), marker in zip(METHODS,STYLES,("s","^","o")):
        med = [groups["common_four"][str(h)]["med_p90"][method][0]/60 for h in HORIZONS]
        ax.plot(HORIZONS, med, color=color, linestyle=style, marker=marker, ms=4,
                lw=2 if method == "ml" else 1.3, label=label)
    ax.set(yscale="log", ylabel="Median error (arcmin)")
    ax.legend(fontsize=7.2, loc="upper left")
    ax.set_title("(a)  Same 43 asteroids", loc="left", fontsize=10)
    right.axhline(0, color="0.5", lw=.8, linestyle="--")
    for key, label, shift, marker, col in (
        ("common_four", "Same 43", .38, "s", "#555555"),
        ("available", "All available", -.38, "o", "#1f4e79"),
    ):
        stats = [groups[key][str(h)]["ml_over_orbit"] for h in HORIZONS]
        mid = np.array([d["median_gain"]/60 for d in stats])
        lower, upper = np.array([d["ci95"] for d in stats]).T/60
        right.errorbar(np.array(HORIZONS)+shift, mid, yerr=[mid-lower, upper-mid],
                       fmt=marker, ms=4, color=col, mfc="white" if key=="common_four" else col,
                       lw=1.1, capsize=2.5, label=label)
    right.set_ylabel("Median paired gain (arcmin)")
    right.legend(fontsize=7.1, loc="upper left")
    right.set_title("(b)  Gain over the two-body fit", loc="left", fontsize=10)
    for panel in (ax, right):
        panel.set(xticks=HORIZONS, xlim=(5,32), xlabel="Nominal lead time (days)")
    fig.savefig(HERE/"paired_gains.pdf")
    plt.close(fig)


def tabulate(summary):
    lines = [r"\begin{tabular}{@{}rrrrrrrr@{}}", r"\toprule",
             r" & & & \multicolumn{3}{c}{Median error (arcmin)} & \multicolumn{2}{c}{Corrected wins}\\",
             r"\cmidrule(lr){4-6}\cmidrule(l){7-8}",
             r"Lead (d) & $N$ & Actual (d) & Linear & Two-body & Corrected & vs.\ orbit & vs.\ linear\\",
             r"\midrule"]
    for g, label in (("independent","Independent sample"),("ml_test","Internal test set")):
        lines.append(r"\multicolumn{8}{@{}l}{\emph{" + label + r"}}\\")
        for h in HORIZONS:
            cell=summary["groups"][g]["available"][str(h)]
            med=[f"{cell['med_p90'][m][0]/60:.2f}" for m in METHODS]
            vals=[str(h),str(cell["n"]),f"{cell['lead']:.2f}",*med,
                  str(cell["ml_over_orbit"]["wins"]),str(cell["ml_over_linear"]["wins"])]
            lines.append(" & ".join(vals)+r" \\")
        lines.append(r"\addlinespace[2pt]")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (HERE/"results_rows.tex").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    summary=json.loads((DATA/"position_correction_summary.json").read_bytes())
    rows=json.loads((DATA/"position_correction_cpu.json").read_bytes())["predictions"]
    paired_scatter(rows)
    diagnostics = json.loads((DATA/"referee_diagnostics.json").read_bytes())
    family = json.loads((DATA/"field_center_v1"/"scores.json").read_bytes())
    field_coverage(rows, diagnostics["groups"]["independent"], family["primary"]["independent"]["full"])
    fixed_cohort(summary)
    tabulate(summary)

"""Reproduce the revision's paired comparisons from the frozen archive.

Run from any directory, optionally supplying the archive's cloud directory.
Only the optional output path is written.
"""

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np


def medians_and_gains(rows, blend, compare):
    ml = np.array([r["errors"]["ml"] for r in rows])
    orbit = np.array([r["errors"]["orbit"] for r in rows])
    result = {"n": len(ml), "ml_median_arcmin": float(np.median(ml) / 60)}
    for name, values in (("orbit", orbit), ("blend", blend)):
        stats = compare(values, ml)
        result[name] = {
            "median_arcmin": float(np.median(values) / 60),
            "wins_for_ml": stats["wins"],
            "paired_gain_arcmin": stats["median_gain"] / 60,
            "pointwise_ci_arcmin": [v / 60 for v in stats["ci95"]],
        }
    return result


def run(cloud):
    sys.path.insert(0, str(cloud.resolve()))
    import position_correction as model
    import position_report as report
    import verified_controls as controls

    records, samples, _ = model.load_and_check()
    frozen = json.loads(model.RESULT.read_bytes())
    report.verify(frozen)
    predictions = frozen["predictions"]
    weights = json.loads((cloud / "verified_controls.json").read_bytes())["leads"]
    groups = ("ml_test", "independent")
    out = {"common_four_30d": {}, "coverage": {}, "calendar_holdout": {}}
    for group in groups:
        by_h = {h: [r for r in predictions
                    if r["group"] == group and r["h"] == h and "ml" in r["errors"]]
                for h in (7, 14, 21, 30)}
        common = set.intersection(*({r["num"] for r in rows} for rows in by_h.values()))
        rows = [r for r in by_h[30] if r["num"] in common]
        blend = controls.score_segment(controls.segment(rows), weights["30"]["weight"])
        out["common_four_30d"][group] = medians_and_gains(rows, blend, report.comparison)
        out["coverage"][group] = {}
        for h in (7, 30):
            rows = by_h[h]
            errors = {k: np.array([r["errors"][k] for r in rows]) for k in ("ml", "orbit", "linear")}
            errors["blend"] = controls.score_segment(controls.segment(rows), weights[str(h)]["weight"])
            out["coverage"][group][h] = {
                radius: {k: int((values <= radius * 60).sum()) for k, values in errors.items()}
                for radius in (2, 5, 10, 30)
            }

    # Boundary chosen by calendar year. The 35-day guard includes the entire
    # 30-day follow-up eligibility window (nominal lead plus five days).
    cutoff = date(2019, 1, 1).toordinal() + 1721424.5
    windows = {r["num"]: (r["train"][0][0], r["train"][-1][0]) for r in records if r.get("train")}
    for h in (7, 30):
        rows = [r for r in samples if r["h"] == h and "features" in r]
        train = [r for r in rows if r["group"] == "ml_train" and windows[r["num"]][1] + 35 < cutoff]
        assert all(r["epoch"] < cutoff for r in train)
        models, selection = model.fit_horizon(train)
        grid = np.arange(41) / 40
        arcs = controls.segment(train)
        w = float(min(grid, key=lambda weight: np.median(controls.score_segment(arcs, weight))))
        result = {"train_n": len(train), "chosen": selection["chosen"], "weight": w}
        train_ids = {r["num"] for r in train}
        for group in groups:
            test = [r for r in rows if r["group"] == group and windows[r["num"]][0] >= cutoff]
            assert train_ids.isdisjoint(r["num"] for r in test)
            scored = model.evaluate(models, selection["chosen"]["scale"], test)
            blend = controls.score_segment(controls.segment(test), w)
            result[group] = medians_and_gains(scored, blend, report.comparison)
        out["calendar_holdout"][h] = result
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cloud", type=Path, default=Path(__file__).resolve().parents[2] / "cloud")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(run(args.cloud), indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(result, encoding="utf-8")
    else:
        print(result, end="")

"""Build the figures and the deviance table used in submission/report.md.

    python code/make_report_assets.py                      # defaults below
    python code/make_report_assets.py --submitted blend_all --years 2021 2025

Scores are restricted to the same backtest years for every run, because some runs
(the bm_* blend members) were backtested from 2018 and their own summaries are not
comparable with runs that start in 2021.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from forecast.config import SPECIES_REGIONS, load_config  # noqa: E402
from forecast.report import SHORT, _style, fig_maps, fig_skill, load_runs, run_styles  # noqa: E402

COMPARED = ["prevalence", "persistence", "bm_hgb"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--submitted", default="blend_all", help="run copied to submission/")
    ap.add_argument("--compare", nargs="*", default=COMPARED, help="baseline and reference runs")
    ap.add_argument("--years", nargs=2, type=int, default=[2021, 2025], help="first and last backtest year")
    ap.add_argument("--holdout-from", type=int, default=2024, help="first year never used to choose anything")
    ap.add_argument("--out", default=str(REPO / "submission" / "figures"))
    ap.add_argument("--data-dir")
    args = ap.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    from forecast.data import load_cells

    cfg = load_config(data_dir=args.data_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    y0, y1 = args.years

    names = list(dict.fromkeys(args.compare + [args.submitted]))
    runs = load_runs([REPO / "outputs" / "runs" / n for n in names])
    missing = set(names) - {r.name for r in runs}
    if missing:
        raise SystemExit(f"Runs not found: {sorted(missing)}")
    for r in runs:
        if r.scores is not None:
            r.scores = r.scores[r.scores["year"].between(y0, y1)]
        if r.preds is not None:
            r.preds = r.preds[r.preds["year"].between(y0, y1)]

    # Table 1: mean deviance per species over the backtest years, and over the holdout years.
    rows = {}
    for r in runs:
        s = r.scores
        rows[(r.name, f"{y0}-{y1}")] = s.groupby("species")["deviance"].mean()
        rows[(r.name, f"{args.holdout_from}-{y1}")] = s[s["year"] >= args.holdout_from].groupby("species")["deviance"].mean()
    table = pd.DataFrame(rows).reindex(list(SPECIES_REGIONS))
    table.loc["MEAN (9 species)"] = table.mean()
    table.to_csv(out / "deviance_table.csv", float_format="%.2f")

    res = runs[-1].scores.groupby("species")["resolution"].first()
    period = f"{y0}-{y1}"
    base = "prevalence" if "prevalence" in names else None
    cols = [n for n in names]
    head = "| Species (region, grid) | " + " | ".join(cols) + (" | Skill vs prevalence |" if base else " |")
    lines = [head, "|" + "---|" * (len(cols) + 1 + bool(base))]
    for sp, row in table.iterrows():
        if sp in SPECIES_REGIONS:
            label = f"{SHORT[sp]} ({SPECIES_REGIONS[sp]}, {int(res[sp])} km)"
        else:
            label = f"**{sp}**"
        vals = [f"{row[(n, period)]:.1f}" for n in cols]
        if base:
            skill = 1 - row[(args.submitted, period)] / row[(base, period)]
            vals.append(f"{skill:.0%}")
        lines.append(f"| {label} | " + " | ".join(vals) + " |")
    (out / "deviance_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    hold = table.loc["MEAN (9 species)"]
    print(f"\nHoldout {args.holdout_from}-{y1} mean: " +
          ", ".join(f"{n} {hold[(n, f'{args.holdout_from}-{y1}')]:.1f}" for n in cols))

    # Figures: skill vs prevalence by species, and the submitted 2026 forecast map.
    _style()
    styles = run_styles(runs)
    cells = {5: load_cells(cfg["data_dir"], 5), 10: load_cells(cfg["data_dir"], 10)}
    submitted = next(r for r in runs if r.name == args.submitted)
    paths = [fig_maps(submitted, cells, out)]
    # Legend labels as in Table 1 / the report text (the baseline keeps its name: fig_skill keys on it).
    labels = {args.submitted: "Submitted blend", "bm_hgb": "Core HGB", "persistence": "Persistence"}
    for r in runs:
        r.name = labels.get(r.name, r.name)
    styles = {labels.get(k, k): v for k, v in styles.items()}
    paths.append(fig_skill(runs, styles, out))
    for p in paths:
        if p is not None:
            print("Wrote", p.relative_to(REPO))


if __name__ == "__main__":
    main()

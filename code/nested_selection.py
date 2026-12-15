"""How optimistic is picking the best feature set on the same years we report? (nested walk-forward)

    python code/nested_selection.py [outputs/experiments/evaluate.csv]

Every row of evaluate.csv is a forward-chaining backtest score: the model for year T was trained
on years up to T-1 only. So choosing a set can be replayed without retraining:

- nested:  for each outer year T (2023-2025), each species takes the set with the lowest mean
           deviance on 2021..T-1 and is scored on T. The choice never sees T: an honest score of
           "choose a set, then forecast next year".
- oracle:  each species takes the set with the lowest mean deviance on 2023-2025 itself, i.e. the
           choice is scored on the years it was made on (what reporting the best ablation row does).
- fixed:   no choice; the full set, or history only.
- search -> holdout: the repo's rule (choose on 2021-23, report 2024-25) against the oracle on 2024-25.

Selection bias = nested - oracle. Candidates are every hgb per-species set evaluated for all five
years (ladder, leave-one-out, removed blocks, P1); they were defined after some results were seen,
so a little optimism remains. Writes outputs/experiments/nested_selection.csv.
"""
import sys
from pathlib import Path

import pandas as pd

FULL = ("access+climate+climchg+coast+effort+gcnsurvey+hist+landcover+landuse+loc+lucchg+nbr+protected"
        "+range+recorders+region+rivers+soil+taxeff+terrain+trend")
OUTER = [2023, 2024, 2025]


def main(path="outputs/experiments/evaluate.csv"):
    ev = pd.read_csv(path)
    ev = ev[(ev["model"] == "hgb") & (~ev["pooled"].astype(bool))]
    wide = ev.pivot_table(index=["species", "groups"], columns="year", values="deviance")
    wide = wide.dropna(subset=list(range(2021, 2026)))
    rows = []
    for sp, g in wide.groupby(level=0):
        g = g.droplevel(0)
        nested = {T: g.loc[g[list(range(2021, T))].mean(axis=1).idxmin(), T] for T in OUTER}
        picks = {T: g[list(range(2021, T))].mean(axis=1).idxmin() for T in OUTER}
        oracle_set = g[OUTER].mean(axis=1).idxmin()
        search_set = g[[2021, 2022, 2023]].mean(axis=1).idxmin()
        hold_oracle = g[[2024, 2025]].mean(axis=1).idxmin()
        rows.append({
            "species": sp, "n_sets": len(g),
            "nested": sum(nested.values()) / len(OUTER),
            "oracle": g.loc[oracle_set, OUTER].mean(),
            "full": g.loc[FULL, OUTER].mean() if FULL in g.index else float("nan"),
            "history_only": g.loc["hist", OUTER].mean() if "hist" in g.index else float("nan"),
            "search_pick_on_holdout": g.loc[search_set, [2024, 2025]].mean(),
            "holdout_oracle": g.loc[hold_oracle, [2024, 2025]].mean(),
            "nested_picks_differ": len(set(picks.values())) > 1,
            "oracle_set": oracle_set, "nested_pick_2025": picks[2025],
        })
    out = pd.DataFrame(rows)
    pct = lambda a, b: 100 * (out[a] / out[b] - 1)
    out["bias_pct"] = pct("nested", "oracle")
    out["nested_vs_full_pct"] = pct("nested", "full")
    out["holdout_bias_pct"] = pct("search_pick_on_holdout", "holdout_oracle")
    dest = Path(path).parent / "nested_selection.csv"
    out.to_csv(dest, index=False)
    cols = ["species", "n_sets", "nested", "oracle", "full", "history_only", "bias_pct", "nested_vs_full_pct",
            "search_pick_on_holdout", "holdout_oracle", "holdout_bias_pct", "nested_picks_differ"]
    with pd.option_context("display.width", 250, "display.float_format", "{:.2f}".format):
        print(out[cols].to_string(index=False))
        print("\nMean over species (contest metric, 2023-2025):")
        print(out[["nested", "oracle", "full", "history_only"]].mean().to_string())
        print(f"\nSelection bias (nested vs oracle): mean of per-species % {out['bias_pct'].mean():+.2f}; "
              f"on the species-mean deviance {100 * (out['nested'].mean() / out['oracle'].mean() - 1):+.2f}")
        print(f"Nested choice vs fixed full set: {out['nested_vs_full_pct'].mean():+.2f} % (mean of per-species %)")
        print(f"Repo rule (pick on 2021-23, report 2024-25) vs oracle on 2024-25: {out['holdout_bias_pct'].mean():+.2f} %")
    print(f"\nWrote {dest}")


if __name__ == "__main__":
    main(*sys.argv[1:])

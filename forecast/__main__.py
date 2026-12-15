"""CLI.

    python -m forecast run --config configs/hgb_pooled.yaml [--set model.params.max_iter=500] [--publish]
    python -m forecast select --config configs/select_hgb.yaml        # per-species feature-group search
    python -m forecast list-features [--config ...]
    python -m forecast compare outputs/runs/*
    python -m forecast rescore [runs ...]                          # rescore saved backtests (contest cells)
    python -m forecast plot [runs ...] [--out outputs/figures]
    python -m forecast dashboard [runs ...] [--out outputs/dashboard.html]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .config import load_config


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m forecast")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--config", "-c", action="append", default=[], help="YAML config (repeatable, merged in order)")
        p.add_argument("--set", "-s", action="append", default=[], metavar="KEY=VALUE",
                       help="override a config value, e.g. model.params.learning_rate=0.1")
        p.add_argument("--data-dir", help="folder holding NBN-atlas/ and env_predictors/ (default: data/)")
        p.add_argument("--species", nargs="+", help="species folder names (default: all nine)")

    p_run = sub.add_parser("run", help="backtest + forecast")
    common(p_run)
    p_run.add_argument("--no-backtest", action="store_true", help="only fit the final model and forecast")
    p_run.add_argument("--publish", action="store_true", help="copy the forecast CSVs into submission/")

    p_sel = sub.add_parser("select", help="per-species greedy feature-group search (see forecast/select.py)")
    common(p_sel)

    p_eval = sub.add_parser("evaluate", help="backtest feature-group sets per species (see forecast/experiments.py)")
    common(p_eval)
    p_eval.add_argument("--groups", action="append", default=[], metavar="G1+G2+...",
                        help="a feature-group set, groups joined by + (repeatable)")
    p_eval.add_argument("--from-selection", metavar="DIR",
                        help="use each species' adopted set from a selection folder (outputs/selection/<name>)")
    p_eval.add_argument("--neighbours", action="store_true", help="also every set one group away")
    p_eval.add_argument("--save-preds", action="store_true",
                        help="also keep every target cell's prediction (outputs/experiments/preds/), for `uncertainty`")

    p_unc = sub.add_parser("uncertainty", help="block-bootstrap intervals and history strata (see forecast/uncertainty.py)")
    common(p_unc)
    p_unc.add_argument("--baseline", help="run folder or group set every --runs source is compared with")
    p_unc.add_argument("--runs", nargs="*", default=[], help="run folders (or group sets) compared with --baseline")
    p_unc.add_argument("--pair", nargs=2, action="append", default=[], metavar=("A", "B"),
                       help="compare B with A; each a run folder or a saved group set G1+G2+... (repeatable)")
    p_unc.add_argument("--name", default="default", help="output folder under outputs/experiments/uncertainty/")
    p_unc.add_argument("--block-km", type=int, default=50)
    p_unc.add_argument("--n-boot", type=int, default=2000)

    p_tune = sub.add_parser("tune", help="random search over model settings (see forecast/tune.py)")
    common(p_tune)

    p_blend = sub.add_parser("blend", help="average and calibrate finished runs (see forecast/blend.py)")
    common(p_blend)

    p_feat = sub.add_parser("list-features", help="print the feature columns a config selects")
    common(p_feat)

    p_cmp = sub.add_parser("compare", help="compare backtest summaries of finished runs")
    p_cmp.add_argument("runs", nargs="+", help="run folders, e.g. outputs/runs/*")

    p_rescore = sub.add_parser("rescore", help="rewrite backtest scores of finished runs on the cells the contest scores")
    p_rescore.add_argument("runs", nargs="*", help="run folders (default: every folder in outputs/runs)")
    p_rescore.add_argument("--data-dir")

    p_plot = sub.add_parser("plot", help="save PNG figures for finished runs")
    p_plot.add_argument("runs", nargs="*", help="run folders (default: every folder in outputs/runs)")
    p_plot.add_argument("--out", default="outputs/figures")
    p_plot.add_argument("--map-years", nargs="*", type=int, default=[2025], help="backtest years to map")
    p_plot.add_argument("--no-data", action="store_true", help="skip the data overview figure")
    p_plot.add_argument("--data-dir")

    p_dash = sub.add_parser("dashboard", help="write a self-contained HTML dashboard of data + runs")
    p_dash.add_argument("runs", nargs="*", help="run folders (default: every folder in outputs/runs)")
    p_dash.add_argument("--out", default="outputs/dashboard.html")
    p_dash.add_argument("--data-dir")

    args = ap.parse_args(argv)

    if args.cmd in ("plot", "dashboard"):
        from .config import REPO_ROOT
        cfg = load_config(data_dir=args.data_dir)
        runs = args.runs or sorted(str(p) for p in (REPO_ROOT / "outputs" / "runs").glob("*") if p.is_dir())
        out = Path(args.out)
        if args.cmd == "plot":
            from .report import load_runs, make_figures
            paths = make_figures(load_runs(runs), cfg["data_dir"], out, args.map_years, not args.no_data)
            print(f"Wrote {len(paths)} figures to {out}")
        else:
            from .dashboard import build_dashboard
            path = build_dashboard(runs, cfg["data_dir"], out)
            print(f"Wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")
        return

    if args.cmd == "rescore":
        from .config import REPO_ROOT
        from .pipeline import write_scores
        cfg = load_config(data_dir=args.data_dir)
        runs = args.runs or sorted(str(p) for p in (REPO_ROOT / "outputs" / "runs").glob("*") if p.is_dir())
        for r in runs:
            f = Path(r) / "backtest_predictions.csv"
            if f.exists():
                s = write_scores(pd.read_csv(f), Path(r), cfg["data_dir"])
                print(f"{Path(r).name}: {s.loc['MEAN (all species)', 'deviance']:.2f}")
        return

    if args.cmd == "compare":
        table = {}
        for r in args.runs:
            f = Path(r) / "backtest_summary.csv"
            if f.exists():
                table[Path(r).name] = pd.read_csv(f, index_col=0)["deviance"]
        df = pd.DataFrame(table)
        with pd.option_context("display.float_format", "{:.1f}".format, "display.width", 200):
            print("Mean backtest deviance per species (lower is better)\n")
            print(df.to_string())
        return

    cfg = load_config(args.config, args.set, args.data_dir, args.species)

    if args.cmd == "list-features":
        from .config import SPECIES_RESOLUTION_KM
        from .features import Precomputed, build_panel, select_columns
        from .data import data_options, load_dataset
        ds = load_dataset(cfg["data_dir"], last_label_year=cfg["forecast_year"] - 1,
                          resolution=SPECIES_RESOLUTION_KM[cfg["species"][0]], options=data_options(cfg))
        pc = Precomputed(ds, cap=cfg["features"]["params"]["years_since_cap"], extra_dir=cfg.get("extra_data_dir"))
        f = cfg["features"]
        X, _, _ = build_panel(pc, cfg["species"][:1], [cfg["forecast_year"]], f["groups"], f["params"])
        cols = select_columns(X.columns, f.get("include") or [], f.get("exclude") or [])
        print("\n".join(cols))
        print(f"\n{len(cols)} features")
        return

    if args.cmd == "evaluate":
        import yaml
        from .experiments import evaluate
        cand = cfg["selection"]["candidate_groups"]
        sets = [g.split("+") for g in args.groups]
        if args.from_selection:
            info = yaml.safe_load((Path(args.from_selection) / "selection.yaml").read_text())["species"]
            for sp in cfg["species"]:
                evaluate(cfg, [sp], [info[sp]["use"], *sets], args.neighbours, cand, args.save_preds)
        else:
            if not sets:
                raise SystemExit("Give --groups or --from-selection")
            evaluate(cfg, cfg["species"], sets, args.neighbours, cand, args.save_preds)
        return

    if args.cmd == "uncertainty":
        from .uncertainty import run_uncertainty
        if args.runs and not args.baseline:
            raise SystemExit("--runs needs --baseline")
        pairs = [(args.baseline, r) for r in args.runs] + [tuple(p) for p in args.pair]
        if not pairs:
            raise SystemExit("Give --baseline with --runs, or --pair A B")
        strata = [args.baseline, *args.runs] if args.runs else []
        run_uncertainty(cfg, pairs, strata, args.baseline, args.name, args.block_km, args.n_boot, cfg["seed"])
        return

    if args.cmd == "tune":
        from .tune import run_tuning
        run_tuning(cfg)
        return

    if args.cmd == "blend":
        from .blend import run_blend
        run_blend(cfg)
        return

    if args.cmd == "select":
        from .select import run_selection
        run_selection(cfg)
        return

    from .pipeline import run
    run(cfg, backtest=not args.no_backtest, publish=args.publish)


if __name__ == "__main__":
    main()

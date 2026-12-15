"""NBN species occurrence forecasting pipeline.

Input (species records + yearly env grids) -> cell x year panel with features
-> swappable model -> rolling-origin backtest (binomial deviance) -> 2026 forecast
-> submission CSVs.

Run `python -m forecast --help` for usage, and see PIPELINE.md.
"""

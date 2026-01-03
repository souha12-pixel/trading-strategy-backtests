#!/usr/bin/env python3
import argparse
from src.example1_single_asset_momentum import run_single_asset_momentum
from src.multi_asset_momentum_backtest import main as run_multi


def parse_args():
    p = argparse.ArgumentParser(
        description="Trading strategy backtests (portfolio-ready runner)."
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_single = sub.add_parser("single", help="Single-asset momentum demo.")
    p_single.add_argument("--ticker", default="SPY")
    p_single.add_argument("--start", default="2018-01-01")
    p_single.add_argument("--end", default="2024-12-31")
    p_single.add_argument("--window", type=int, default=63)
    p_single.add_argument("--no-plots", action="store_true", help="Disable plotting.")

    p_multi = sub.add_parser("multi", help="Grid-search + backtest on a single Yahoo ticker.")
    p_multi.add_argument("--ticker", default="^GSPC")
    p_multi.add_argument("--start", default="2019-01-01")
    p_multi.add_argument("--end", default="2024-12-31")
    p_multi.add_argument("--no-opt", action="store_true", help="Disable grid-search optimization.")
    p_multi.add_argument("--lookbacks", default="21,42,63,126,252", help="Comma-separated lookbacks.")
    p_multi.add_argument("--thresholds", default="-0.05,0,0.05,0.10", help="Comma-separated thresholds.")
    p_multi.add_argument("--vol-targets", default="0.10,0.15", help="Comma-separated vol targets.")
    p_multi.add_argument("--walk-forward-splits", type=int, default=5)
    p_multi.add_argument("--save-dir", default="results")

    return p.parse_args()


def _csv_to_nums(s: str, cast=float):
    return tuple(cast(x.strip()) for x in s.split(",") if x.strip() != "")


def main():
    args = parse_args()
    if args.cmd == "single":
        run_single_asset_momentum(
            ticker=args.ticker,
            start=args.start,
            end=args.end,
            window=args.window,
            show_plots=not args.no_plots,
        )
    elif args.cmd == "multi":
        run_multi(
            ticker=args.ticker,
            start=args.start,
            end=args.end,
            optimize=not args.no_opt,
            lookbacks=_csv_to_nums(args.lookbacks, int),
            thresholds=_csv_to_nums(args.thresholds, float),
            vol_targets=_csv_to_nums(args.vol_targets, float),
            walk_forward_splits=args.walk_forward_splits,
            save_dir=args.save_dir,
        )


if __name__ == "__main__":
    main()

"""Command line interface for the Sales Forecaster.

Commands: train, predict, evaluate, backtest, demo, compare, batch.
"""

import argparse

from .data import DATA_PATH, load_sales, validate_sales
from .model import MODEL_KINDS, MODEL_PATH, save_bundle, train_all_categories


def _load_data(path):
    df = load_sales(path)
    validate_sales(df)
    return df


def cmd_train(args) -> int:
    df = _load_data(args.data)
    bundle = train_all_categories(df, args.model)
    save_bundle(bundle, args.output)
    print(f"Trained a {args.model} forecaster on {len(df)} rows "
          f"({df['date'].min().date()} to {df['date'].max().date()}).")
    print(f"Model saved to {args.output}.")
    for category, std in bundle["residual_std"].items():
        print(f"  {category}: residual std {std:.1f} units/day")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="saleforecast",
        description="Forecast next week's sales for Mugazi Kitchen.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Train the model and save it.")
    p_train.add_argument("--model", choices=MODEL_KINDS,
                         default="gradient_boosting",
                         help="Which model to train (default: gradient_boosting).")
    p_train.add_argument("--data", default=str(DATA_PATH),
                         help="Sales CSV to train on.")
    p_train.add_argument("--output", default=MODEL_PATH,
                         help="Where to save the trained model.")
    p_train.set_defaults(func=cmd_train)
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

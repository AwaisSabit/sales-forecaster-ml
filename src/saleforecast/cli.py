"""Command line interface for the Sales Forecaster.

Commands: train, predict, evaluate, backtest, demo, compare, batch.
"""

import argparse

from .backtest import BACKTEST_KINDS, render_backtest, walk_forward_backtest
from .batch import DEFAULT_OUT_DIR, batch_forecast, write_batch_outputs
from .compare import (
    REPORT_PATH,
    compare_all,
    render_comparison,
    write_comparison_report,
)
from .data import CATEGORIES, DATA_PATH, load_sales, time_split, validate_sales
from .demo import build_demo_forecast, render_demo
from .evaluate import evaluate_bundle, render_evaluation, summarise
from .model import MODEL_KINDS, MODEL_PATH, load_bundle, save_bundle, train_all_categories
from .predict import (
    forecast_with_intervals,
    promotion_uplift,
    render_forecast_table,
)


def _load_data(path):
    df = load_sales(path)
    validate_sales(df)
    return df


def _load_bundle(path):
    """Load a trained bundle, or None with a hint if it is missing."""
    try:
        return load_bundle(path)
    except FileNotFoundError:
        print(f"No trained model found at {path}.")
        print("Run 'saleforecast train' first.")
        return None


def cmd_predict(args) -> int:
    bundle = _load_bundle(args.model)
    if bundle is None:
        return 2
    try:
        forecast = forecast_with_intervals(
            bundle, days=args.days, totals=True, promotion=args.promotion)
    except ValueError as exc:
        print(f"Cannot forecast: {exc}")
        return 2
    print(f"Next {args.days} days — {bundle['kind']} forecaster, "
          f"trained up to {bundle['last_date'].date()}.")
    print(render_forecast_table(forecast))
    total = forecast[forecast["category"] != "total"]["units"].sum()
    print(f"Expected total: {total:.0f} units over {args.days} days.")
    if args.promotion:
        plain = forecast_with_intervals(bundle, days=args.days, totals=True)
        uplift = promotion_uplift(plain, forecast)
        print(f"A promotion week would add about {uplift['units']:.0f} "
              f"units ({uplift['percent']:.1f}%) — a modelled uplift, "
              "not a guarantee.")
    return 0


def cmd_backtest(args) -> int:
    df = _load_data(args.data)
    weekly, overall = walk_forward_backtest(
        df, args.model, weeks=args.weeks)
    print(render_backtest(weekly, overall, args.model, args.weeks))
    return 0


def cmd_evaluate(args) -> int:
    df = _load_data(args.data)
    train, test = time_split(df, test_days=args.test_days)
    bundle = train_all_categories(train, args.model)
    results = evaluate_bundle(bundle, train, test)
    summary = summarise(results)
    print(render_evaluation(summary, args.model, args.test_days))
    return 0


def cmd_demo(args) -> int:
    df = _load_data(args.data)
    bundle = None
    try:
        bundle = load_bundle(args.model)
    except FileNotFoundError:
        print("No saved model found — training a quick linear model "
              "for the demo.")
    forecast, model_name = build_demo_forecast(
        df, bundle, promotion=args.promotion)
    print(render_demo(forecast, model_name))
    if args.promotion:
        plain, _ = build_demo_forecast(df, bundle)
        uplift = promotion_uplift(plain, forecast)
        print(f"A promotion week would add about {uplift['units']:.0f} "
              f"units ({uplift['percent']:.1f}%) — a modelled uplift, "
              "not a guarantee.")
    return 0


def cmd_compare(args) -> int:
    df = _load_data(args.data)
    train, test = time_split(df, test_days=args.test_days)
    results = compare_all(train, test)
    print(render_comparison(results, args.test_days))
    path = write_comparison_report(results, args.test_days, path=args.report)
    print(f"Report written to {path}.")
    return 0


def cmd_batch(args) -> int:
    bundle = _load_bundle(args.model)
    if bundle is None:
        return 2
    category = None if args.category == "all" else args.category
    try:
        forecast = batch_forecast(
            bundle, days=args.days, category=category,
            promotion=args.promotion)
    except ValueError as exc:
        print(f"Cannot forecast: {exc}")
        return 2
    csv_path, json_path = write_batch_outputs(forecast, args.output_dir)
    label = category or "all categories"
    print(f"Forecast for {label}, next {args.days} days: "
          f"{len(forecast)} rows.")
    if args.promotion:
        plain = batch_forecast(bundle, days=args.days, category=category)
        uplift = promotion_uplift(plain, forecast)
        print(f"A promotion week would add about {uplift['units']:.0f} "
              f"units ({uplift['percent']:.1f}%) — a modelled uplift, "
              "not a guarantee.")
    print(f"CSV written to {csv_path}.")
    print(f"JSON written to {json_path}.")
    return 0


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

    p_predict = sub.add_parser(
        "predict", help="Forecast the next 7 days with intervals.")
    p_predict.add_argument("--model", default=MODEL_PATH,
                           help="Trained model to forecast from.")
    p_predict.add_argument("--days", type=int, default=7,
                           help="How many days ahead to forecast (default: 7).")
    p_predict.add_argument("--promotion", action="store_true",
                           help="Forecast as if every day were a promotion day, "
                                "and show the modelled uplift.")
    p_predict.set_defaults(func=cmd_predict)

    p_backtest = sub.add_parser(
        "backtest", help="Walk-forward backtest over the last 12 weeks.")
    p_backtest.add_argument("--model", choices=BACKTEST_KINDS,
                            default="gradient_boosting",
                            help="Which forecaster to backtest "
                                 "(default: gradient_boosting).")
    p_backtest.add_argument("--weeks", type=int, default=12,
                            help="How many recent weeks to replay (default: 12).")
    p_backtest.add_argument("--data", default=str(DATA_PATH),
                            help="Sales CSV to backtest on.")
    p_backtest.set_defaults(func=cmd_backtest)

    p_evaluate = sub.add_parser(
        "evaluate", help="Score the model on the held-out weeks.")
    p_evaluate.add_argument("--model", choices=MODEL_KINDS,
                            default="gradient_boosting",
                            help="Which model to evaluate "
                                 "(default: gradient_boosting).")
    p_evaluate.add_argument("--test-days", type=int, default=56,
                            help="Held-out days to score on (default: 56).")
    p_evaluate.add_argument("--data", default=str(DATA_PATH),
                            help="Sales CSV to evaluate on.")
    p_evaluate.set_defaults(func=cmd_evaluate)

    p_demo = sub.add_parser(
        "demo", help="Show a small demo forecast as a readable table.")
    p_demo.add_argument("--model", default=MODEL_PATH,
                        help="Saved model to use (trains a quick linear "
                             "model if it is missing).")
    p_demo.add_argument("--data", default=str(DATA_PATH),
                        help="Sales CSV to demo on.")
    p_demo.add_argument("--promotion", action="store_true",
                        help="Demo a promotion week, and show the modelled uplift.")
    p_demo.set_defaults(func=cmd_demo)

    p_compare = sub.add_parser(
        "compare", help="Compare all five forecasters on the same weeks.")
    p_compare.add_argument("--test-days", type=int, default=56,
                           help="Held-out days to compare on (default: 56).")
    p_compare.add_argument("--data", default=str(DATA_PATH),
                           help="Sales CSV to compare on.")
    p_compare.add_argument("--report", default=str(REPORT_PATH),
                           help="Where to write the comparison report.")
    p_compare.set_defaults(func=cmd_compare)

    p_batch = sub.add_parser(
        "batch", help="Forecast and write CSV + JSON results.")
    p_batch.add_argument("--model", default=MODEL_PATH,
                         help="Trained model to forecast from.")
    p_batch.add_argument("--category", choices=["all"] + CATEGORIES,
                         default="all",
                         help="One category, or all of them (default: all).")
    p_batch.add_argument("--days", type=int, default=7,
                         help="How many days ahead to forecast (default: 7).")
    p_batch.add_argument("--promotion", action="store_true",
                         help="Forecast as if every day were a promotion day, "
                              "and show the modelled uplift.")
    p_batch.add_argument("--output-dir", default=str(DEFAULT_OUT_DIR),
                         help="Folder for forecast.csv and forecast.json.")
    p_batch.set_defaults(func=cmd_batch)
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

"""Command-line entry point for SmartRepair ML."""
import argparse
import json
import pandas as pd
from smartrepair.data import download_data, load_data
from smartrepair.features import build_daily_table
from smartrepair.model import train_models, load_model
from smartrepair.recommend import recommend, CostAssumptions
from smartrepair.plots import create_plots

def main():
    parser = argparse.ArgumentParser(description="Smart Product Failure Prediction and Repair-or-Replace Recommendation")
    parser.add_argument("--download", action="store_true", help="download the five Microsoft sample CSV files")
    parser.add_argument("--build-features", action="store_true", help="build data/daily_features.csv")
    parser.add_argument("--train", action="store_true", help="train, calibrate and evaluate all classifiers")
    parser.add_argument("--demo", action="store_true", help="show example predictions and recommendations")
    parser.add_argument("--plots", action="store_true", help="generate evaluation charts")
    args = parser.parse_args()
    if args.download:
        download_data()
        print("Dataset downloaded into data/.")
    if args.build_features or args.train:
        table = build_daily_table(load_data())
        table.to_csv("data/daily_features.csv", index=False)
        print(f"Created {len(table):,} machine-day records.")
    if args.train:
        best, results = train_models(table)
        print(f"Selected model: {best}")
        print(json.dumps(results, indent=2))
    if args.demo:
        saved = load_model()
        examples = pd.DataFrame([
            {"model": "model3", "age": 1, "volt_mean": 170, "volt_std": 8, "volt_7d": 170,
             "rotate_mean": 450, "rotate_std": 20, "rotate_7d": 450, "pressure_mean": 100,
             "pressure_std": 4, "pressure_7d": 100, "vibration_mean": 40, "vibration_std": 3,
             "vibration_7d": 40, "errors_1d": 0, "errors_7d": 1, "days_since_comp1": 80,
             "days_since_comp2": 100, "days_since_comp3": 90, "days_since_comp4": 110},
            {"model": "model4", "age": 19, "volt_mean": 170, "volt_std": 8, "volt_7d": 170,
             "rotate_mean": 450, "rotate_std": 20, "rotate_7d": 450, "pressure_mean": 100,
             "pressure_std": 4, "pressure_7d": 100, "vibration_mean": 40, "vibration_std": 3,
             "vibration_7d": 40, "errors_1d": 1, "errors_7d": 5, "days_since_comp1": 500,
             "days_since_comp2": 600, "days_since_comp3": 550, "days_since_comp4": 580}
        ])
        X = examples.reindex(columns=saved["features"])
        probabilities = saved["model"].predict_proba(X)[:, 1]
        costs = CostAssumptions(risk_threshold=saved["threshold"])
        for i, probability in enumerate(probabilities):
            print(f"Example {i+1}: failure risk={probability:.1%}; {recommend(float(probability), float(examples.iloc[i].age), costs)['recommendation']}")
    if args.plots:
        create_plots()
    if not any(vars(args).values()):
        parser.print_help()

if __name__ == "__main__":
    main()

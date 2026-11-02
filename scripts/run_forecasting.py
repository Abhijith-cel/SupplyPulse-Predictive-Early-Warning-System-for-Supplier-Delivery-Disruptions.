"""Backtest + forecast every product.  Usage: python -m scripts.run_forecasting [--no-db]"""
import sys
import time

from app.core.logging_config import setup_logging
from ml.forecasting import run_all, save_outputs, save_summary_to_db
from ml.preprocessing import load_processed

if __name__ == "__main__":
    setup_logging()
    t = load_processed()
    start = time.time()
    fc, m = run_all(t["sales_history"], t["products"]["product_id"],
                    progress=lambda i, n: print(f"\r  product {i}/{n}", end="", flush=True))
    print(f"\nDone in {time.time() - start:.0f}s")
    save_outputs(fc, m)
    g = m.groupby("model")[["mae", "rmse", "mape", "wape", "interval_coverage"]].mean().round(2)
    print("\nAverage backtest metrics across products (last 3 x 30-day windows)\n", g.to_string())
    best = m[m["is_best"]].drop_duplicates("product_id")["model"].value_counts()
    print("\nBest model per product (lowest RMSE):", best.to_dict())
    if "--no-db" not in sys.argv:
        try:
            print("Saved", save_summary_to_db(fc, m), "forecast summaries to the predictions table")
        except Exception as e:
            print("Could not write to database (CSV outputs are still saved):", e)
    print("Outputs: data/processed/forecasts.csv, data/processed/forecast_metrics.csv")

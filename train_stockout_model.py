"""Train, evaluate and save the stockout model.  Usage: python -m scripts.train_stockout_model [--no-db]"""
import sys

from app.core.logging_config import setup_logging
from ml.preprocessing import load_processed
from ml.stockout_prediction.model import BASELINE, PRIMARY, save_scores_to_db, score_current, train

if __name__ == "__main__":
    setup_logging()
    t = load_processed()
    print("Training (compares 12 XGBoost settings with chronological cross-validation, a few minutes)...")
    b = train(t)
    s = b["split"]
    print(f"\nQuestion: will a product's stock hit zero within the next {b['horizon_days']} days?")
    print(f"Chronological split: train {s['train_rows']} product-days (stockout rate {s['train_stockout_rate']:.1%}); "
          f"test {s['test_rows']} product-days from {s['test_cutoff']} (stockout rate {s['test_stockout_rate']:.1%}), "
          f"{s['embargo_days']}-day embargo between them")
    print("\nCross-validation inside the training period (used to choose settings):")
    for name, c in b["cv"].items():
        print(f"  {name:22} ROC-AUC {c['cv_auc']:.3f}   log loss {c['cv_log_loss']:.3f}")
    print("Chosen XGBoost settings:", b["best_params"])
    print("\nFINAL TEST RESULTS (newest days, touched once):")
    print(f"{'model':22}{'accuracy':>9}{'precision':>10}{'recall':>8}{'F1':>7}{'ROC-AUC':>9}{'95% CI':>16}{'Brier':>8}")
    for name in (BASELINE, PRIMARY):
        m = b["metrics"][name]
        lo, hi = m["roc_auc_ci95"]
        tag = " *" if name == PRIMARY else ""
        print(f"{name + tag:22}{m['accuracy']:>9.3f}{m['precision']:>10.3f}{m['recall']:>8.3f}{m['f1']:>7.3f}"
              f"{m['roc_auc']:>9.3f}{f'[{lo:.3f}-{hi:.3f}]':>16}{m['brier']:>8.3f}")
    print(f"(always predicting 'no stockout' would give accuracy {b['metrics'][PRIMARY]['majority_class_accuracy']:.3f}, "
          f"so accuracy alone is misleading here)")
    for label, auc in b["rule_baselines_auc"].items():
        print(f"Simple rule, {label}: ROC-AUC {auc:.3f}")
    cm = b["metrics"][PRIMARY]["confusion_matrix"]
    print(f"\nXGBoost confusion matrix: TN={cm['tn']} FP={cm['fp']} FN={cm['fn']} TP={cm['tp']} "
          f"(threshold {b['thresholds'][PRIMARY]:.2f})")
    print("Do the risk levels mean something? (XGBoost, test days)")
    for r in b["metrics"][PRIMARY]["risk_levels"]:
        rate = "n/a" if r["actual_stockout_rate"] is None else f"{r['actual_stockout_rate']:.1%}"
        print(f"  {r['level']:7} rows={r['rows']:>6}  actually ran out={rate}")
    print("Top features:", list(b["importance"].items())[:6])
    scores = score_current(t, b)
    scores.to_csv("data/processed/current_stockout_scores.csv", index=False)
    print(f"\nScored {len(scores)} product-warehouse pairs on {scores['date'].max():%Y-%m-%d}: "
          f"{scores['risk_level'].value_counts().to_dict()}")
    if "--no-db" not in sys.argv:
        try:
            print("Saved", save_scores_to_db(scores, b["version"]), "stockout predictions to the predictions table")
        except Exception as e:
            print("Could not write to database (files are still saved):", e)
    print("Model saved to models/stockout_prediction_model.joblib")
    print("Note: all results use synthetic data and do not predict real-world accuracy.")

"""Run the preprocessing pipeline.  Usage: python -m scripts.run_preprocessing"""
from app.core.logging_config import setup_logging
from ml.preprocessing import run_pipeline

if __name__ == "__main__":
    setup_logging()
    r = run_pipeline()
    print("\nCLEANING (rows removed / fixed per table)")
    for t, s in r["cleaning"].items():
        print(f"  {t:16} in={s['rows_in']:>7} out={s['rows_out']:>7} dup={s['exact_duplicates'] + s['duplicate_keys']} "
              f"bad_dates={s['invalid_dates']} bad_nums={s['invalid_numbers']} missing={s['missing_required']} "
              f"negative={s['negative_values']} imputed={s['imputed_values']}")
    print("\nVALIDATION")
    for v in r["validation"]:
        print(f"  [{'OK ' if v['violations'] == 0 else 'FIX'}] {v['check']}: {v['violations']} violations ({v['action']})")
    print("\nOUTLIERS FLAGGED (kept in data):", r["outliers_flagged"])
    print("Processed files written to data/processed/")

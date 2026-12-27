"""Run from the project root with python train.py."""
import json
import joblib
import pandas as pd
import sklearn

from src.data import CAT, FEATURES, MODEL, NUM, REPORT, load
from src.evaluation import scores
from src.modeling import SEED, candidates, compare, grouped_folds
from src.plots import explore, diagnostics


def main():
    REPORT.mkdir(exist_ok=True)
    MODEL.parent.mkdir(exist_ok=True)
    frame = load()
    x, y = frame[FEATURES], frame.churn
    train, test = next(grouped_folds(x, y, SEED))
    a, b = x.iloc[train], y.iloc[train]
    holdout = x.iloc[test]
    audit = dict(rows=len(frame), missing=int(frame.isna().sum().sum()),
                 duplicate_rows=int(frame.duplicated().sum()),
                 repeated_profiles=int(x.duplicated().sum()),
                 charge_code_10=int((x.charge_amount == 10).sum()),
                 train=len(train), test=len(test), train_churn=int(b.sum()),
                 test_churn=int(y.iloc[test].sum()), overlapping_profiles=0)
    print(audit, flush=True)
    (REPORT / "audit.json").write_text(json.dumps(audit, indent=2))
    a.describe().T.to_csv(REPORT / "training_summary.csv")
    explore(a, b)
    models = candidates(NUM, CAT)
    table, folds = compare(a, b, models)
    table.to_csv(REPORT / "comparison.csv", index=False)
    folds.to_csv(REPORT / "folds.csv", index=False)
    print(table.round(4).to_string(index=False), flush=True)
    winner = table.loc[table.model != "Base rate", "model"].iloc[0]
    pipeline = models[winner].fit(a, b)
    probability = pipeline.predict_proba(holdout)[:, 1]
    metrics = scores(y.iloc[test], probability)
    result = dict(model=winner, threshold=0.5, **metrics)
    (REPORT / "test.json").write_text(json.dumps(result, indent=2))
    print(result, flush=True)
    diagnostics(table, y.iloc[test], probability, winner)
    bounds = {k: [int(a[k].min()), int(a[k].median()), int(a[k].max())] for k in NUM}
    joblib.dump(dict(model=pipeline, name=winner, bounds=bounds, threshold=0.5,
                     sklearn=sklearn.__version__), MODEL, compress=3)
    pd.testing.assert_series_equal(pd.Series(probability), pd.Series(
        joblib.load(MODEL)["model"].predict_proba(holdout)[:, 1]))


if __name__ == "__main__":
    main()

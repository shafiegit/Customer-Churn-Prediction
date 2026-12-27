"""Leakage-resistant preprocessing and grouped model comparison."""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .evaluation import scores

SEED = 42


def candidates(numeric, categorical):
    prep = ColumnTransformer([
        ("numbers", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("categories", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                     OneHotEncoder(handle_unknown="ignore")), categorical),
    ])
    estimators = {
        "Base rate": DummyClassifier(strategy="prior"),
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "Decision Tree": DecisionTreeClassifier(min_samples_leaf=5, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=250, min_samples_leaf=2,
                                                n_jobs=2, random_state=SEED),
        "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
    }
    return {name: Pipeline([("prepare", clone(prep)), ("classifier", estimator)])
            for name, estimator in estimators.items()}


def grouped_folds(x, y, seed):
    # Equal predictor profiles must stay together even if their outcomes differ.
    groups = pd.util.hash_pandas_object(x, index=False)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for fit, valid in splitter.split(x, y, groups):
        if set(groups.iloc[fit]).intersection(groups.iloc[valid]):
            raise ValueError("Overlapping customer profiles")
        yield fit, valid


def compare(x, y, models):
    folds = list(grouped_folds(x, y, SEED + 1))
    records, summary = [], []
    for name, pipeline in models.items():
        oof = np.full(len(y), np.nan)
        training_ap, validation_ap = [], []
        for number, (fit, valid) in enumerate(folds, 1):
            fitted = clone(pipeline).fit(x.iloc[fit], y.iloc[fit])
            oof[valid] = fitted.predict_proba(x.iloc[valid])[:, 1]
            train = scores(y.iloc[fit], fitted.predict_proba(x.iloc[fit])[:, 1])
            val = scores(y.iloc[valid], oof[valid])
            training_ap.append(train["average_precision"])
            validation_ap.append(val["average_precision"])
            records.append(dict(model=name, fold=number, train_ap=training_ap[-1], **val))
        if not np.isfinite(oof).all():
            raise ValueError("Missing validation scores")
        summary.append(dict(model=name, mean_ap=np.mean(validation_ap),
                            sd_ap=np.std(validation_ap, ddof=1), train_ap=np.mean(training_ap),
                            **scores(y, oof)))
    return pd.DataFrame(summary).sort_values("mean_ap", ascending=False), pd.DataFrame(records)

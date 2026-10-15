"""Spike #8 (Area C): time a plain sklearn pipeline on the fixture and the car dataset.

Throwaway script, kept so the numbers in docs/spikes/0001-sprint0-feasibility.md can
be rerun. Not imported by src/.

Usage:
    uv run python experiments/8-area-c-pipeline-timing.py
    uv run python experiments/8-area-c-pipeline-timing.py --dataset data/all_ultimate_cars.csv \
        --target Avg_Cost --drop Model
"""

import argparse
import platform
import sys
import time

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", default="tests/fixtures/cars_small.csv")
parser.add_argument("--target", default="price")
parser.add_argument("--drop", nargs="*", default=[], help="identifier columns to drop")
parser.add_argument(
    "--log-target", action="store_true", help="fit on log1p(target), score in dollars"
)
args = parser.parse_args()

t_load = time.perf_counter()
df = pd.read_csv(args.dataset, encoding="utf-8-sig")
y = pd.to_numeric(
    df[args.target].astype(str).str.replace(r"[$,\s]", "", regex=True), errors="coerce"
)
keep = y.notna()
X = df.loc[keep].drop(columns=[args.target, *args.drop])
y = y[keep]
load_s = time.perf_counter() - t_load

numeric = X.select_dtypes("number").columns.tolist()
categorical = [c for c in X.columns if c not in numeric]

print(
    f"python {platform.python_version()}, sklearn {sklearn.__version__}, pandas {pd.__version__}, {sys.platform}"
)
print(
    f"{args.dataset}: {len(df)} rows, {df.shape[1]} cols; dropped {(~keep).sum()} rows with no target"
)
print(f"numeric={numeric}")
print(f"categorical={categorical}")
print(f"log_target={args.log_target}")
print(f"target: median={y.median():.0f} max={y.max():.0f} skew={y.skew():.2f}")


def wrap(pipe: Pipeline):
    # Fit on log1p(y) but predict and score in the original units.
    if not args.log_target:
        return pipe
    return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)


P = "regressor__" if args.log_target else ""


def preprocessor() -> ColumnTransformer:
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer([("num", num, numeric), ("cat", cat, categorical)])


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)
cv = KFold(n_splits=3, shuffle=True, random_state=SEED)
scoring = {"mae": "neg_mean_absolute_error", "r2": "r2"}

models = {
    "Dummy (mean)": DummyRegressor(),
    "Ridge": Ridge(),
    "RandomForest": RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=-1),
}

rows = []
t_all = time.perf_counter()
for name, est in models.items():
    t0 = time.perf_counter()
    pipe = wrap(Pipeline([("prep", preprocessor()), ("model", est)]))
    cvr = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring)
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    rows.append(
        {
            "model": name,
            "cv_mae": -cvr["test_mae"].mean(),
            "cv_r2": cvr["test_r2"].mean(),
            "cv_r2_std": cvr["test_r2"].std(),
            "test_mae": mean_absolute_error(y_test, pred),
            "test_rmse": root_mean_squared_error(y_test, pred),
            "test_r2": r2_score(y_test, pred),
            "seconds": time.perf_counter() - t0,
        }
    )
plain_s = time.perf_counter() - t_all

# Worst case for the planned search budget: 10 combos x 3 folds on the full pipeline.
t0 = time.perf_counter()
grid = GridSearchCV(
    wrap(
        Pipeline(
            [
                ("prep", preprocessor()),
                ("model", RandomForestRegressor(random_state=SEED, n_jobs=-1)),
            ]
        )
    ),
    param_grid={
        f"{P}model__n_estimators": [100, 200],
        f"{P}model__max_depth": [5, 10, 20, 40, None],
    },
    cv=cv,
    scoring="neg_mean_absolute_error",
)
grid.fit(X_train, y_train)
grid_s = time.perf_counter() - t0

pd.set_option("display.width", 160)
print(pd.DataFrame(rows).round(3).to_string(index=False))
print(f"load+parse: {load_s:.2f}s | 3 models (CV + fit + predict): {plain_s:.2f}s")
print(f"GridSearchCV 10 combos x 3 folds (RandomForest): {grid_s:.2f}s, best={grid.best_params_}")

# How much of the error comes from a handful of extreme prices.
top = y_test.nlargest(5)
print(f"test set top-5 prices: {top.astype(int).tolist()}")
mask = ~y_test.index.isin(top.index)
best = pipe.predict(X_test)  # last fitted model is RandomForest
print(
    "RandomForest test R2 without top-5 prices: "
    f"{r2_score(y_test[mask], best[mask]):.3f}, MAE {mean_absolute_error(y_test[mask], best[mask]):.0f}"
)
print(f"log1p target sanity: skew {np.log1p(y).skew():.2f}")

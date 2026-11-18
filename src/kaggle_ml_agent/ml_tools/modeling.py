"""Baselines and the bounded CV search on the full pipeline.

Owner: Area C (Kyle).
Requirements: FR-007 (baselines), FR-012 (CV plan), FR-013 (fit and predict),
NFR-002 (search runs on the whole pipeline), NFR-003 (bounded choices),
NFR-004 (seed 42), NFR-009 (search budget).

Estimators are picked by name from a fixed allow-list, never built from model text.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from sklearn.base import BaseEstimator, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Lasso, LogisticRegression, Ridge
from sklearn.model_selection import GridSearchCV, KFold, ParameterGrid, StratifiedKFold
from sklearn.pipeline import Pipeline

from kaggle_ml_agent.agents.models import TaskType

from .registry import register_tool
from .schemas import CVScore, DataSplit, FitResult, FittedModel, ParamValue

# The calibration's search budget: at most 10 combinations, 3-fold CV by default.
MAX_PARAM_COMBINATIONS = 10
DEFAULT_CV_FOLDS = 3

Factory = Callable[[int], BaseEstimator]

# Names match Area A's `Estimator` / `Baseline` literals. LightGBM is under Could in
# docs/scope.md and is not wired up yet.
ESTIMATORS: dict[tuple[str, TaskType], Factory] = {
    ("DummyRegressor", TaskType.REGRESSION): lambda _: DummyRegressor(strategy="mean"),
    ("DummyClassifier", TaskType.CLASSIFICATION): lambda _: DummyClassifier(strategy="prior"),
    ("Ridge", TaskType.REGRESSION): lambda seed: Ridge(random_state=seed),
    ("Lasso", TaskType.REGRESSION): lambda seed: Lasso(random_state=seed),
    ("LogisticRegression", TaskType.CLASSIFICATION): lambda seed: LogisticRegression(
        max_iter=1000, random_state=seed
    ),
    ("RandomForest", TaskType.REGRESSION): lambda seed: RandomForestRegressor(random_state=seed),
    ("RandomForest", TaskType.CLASSIFICATION): lambda seed: RandomForestClassifier(
        random_state=seed
    ),
}

# Scorer names as sklearn knows them. The first one picks the refit winner.
DEFAULT_SCORING: dict[TaskType, list[str]] = {
    TaskType.REGRESSION: ["neg_mean_absolute_error", "neg_root_mean_squared_error", "r2"],
    TaskType.CLASSIFICATION: ["balanced_accuracy", "accuracy", "f1_macro"],
}

# Short names so CV scores line up with the test metrics from `evaluate`.
SCORE_NAMES = {"neg_mean_absolute_error": "mae", "neg_root_mean_squared_error": "rmse"}


def _score_name(scorer: str) -> str:
    return SCORE_NAMES.get(scorer, scorer.removeprefix("neg_"))


def make_estimator(name: str, task: TaskType, seed: int = 42) -> BaseEstimator:
    """Build an allow-listed estimator for a task.

    Args:
        name: Estimator name, for example `Ridge` or `RandomForest`.
        task: Regression or classification.
        seed: `random_state` for estimators that take one.

    Returns:
        A new, unfitted estimator.

    Raises:
        ValueError: If the name is unknown or doesn't fit the task.
    """
    factory = ESTIMATORS.get((name, task))
    if factory is None:
        allowed = sorted(n for n, t in ESTIMATORS if t is task)
        raise ValueError(f"Estimator '{name}' is not allowed for {task.value}. Allowed: {allowed}")
    return factory(seed)


@register_tool("build_baseline")
def build_baseline(task: TaskType) -> str:
    """Name the FR-007 naive baseline for a task.

    Args:
        task: Regression or classification.

    Returns:
        `DummyRegressor` (predicts the training mean) or `DummyClassifier`
        (predicts class priors). Pass it to `search_and_fit` with no grid.
    """
    return "DummyRegressor" if task is TaskType.REGRESSION else "DummyClassifier"


def _prefixed_grid(
    estimator: BaseEstimator, param_grid: dict[str, list[ParamValue]]
) -> dict[str, list[ParamValue]]:
    valid = set(estimator.get_params())
    unknown = sorted(k for k in param_grid if k.removeprefix("model__") not in valid)
    if unknown:
        raise ValueError(f"Unknown parameters for {type(estimator).__name__}: {unknown}")
    return {f"model__{k.removeprefix('model__')}": list(v) for k, v in param_grid.items()}


def _cv_scores(search: GridSearchCV, scoring: list[str], folds: int) -> dict[str, CVScore]:
    results: dict[str, Any] = search.cv_results_
    best = search.best_index_
    scores = {}
    for scorer in scoring:
        # sklearn maximizes, so error metrics come back negative. Report them positive.
        sign = -1.0 if scorer.startswith("neg_") else 1.0
        values = [sign * float(results[f"split{i}_test_{scorer}"][best]) for i in range(folds)]
        scores[_score_name(scorer)] = CVScore(
            mean=sign * float(results[f"mean_test_{scorer}"][best]),
            std=float(results[f"std_test_{scorer}"][best]),
            folds=values,
        )
    return scores


def _train_scores(search: GridSearchCV, scoring: list[str]) -> dict[str, float]:
    """Mean score on the CV *training* folds for the winning parameters.

    With `return_train_score=True`, GridSearchCV also scores each fold's model on
    the rows it was fit on (`mean_train_<scorer>`). Comparing that with the
    held-out `mean_test_<scorer>` is the standard over/underfitting signal. Same
    sign flip and short names as `_cv_scores`, so `diagnose` can compare them
    directly. These are not the final test-set scores; those come from `evaluate`.
    """
    results: dict[str, Any] = search.cv_results_
    # Row of cv_results_ for the parameter combination the refit picked.
    best = search.best_index_
    return {
        _score_name(s): (-1.0 if s.startswith("neg_") else 1.0)
        * float(results[f"mean_train_{s}"][best])
        for s in scoring
    }


@register_tool("search_and_fit")
def search_and_fit(
    split: DataSplit,
    preprocessor: ColumnTransformer,
    estimator: str,
    param_grid: dict[str, list[ParamValue]] | None = None,
    cv_folds: int = DEFAULT_CV_FOLDS,
    scoring: list[str] | None = None,
    max_combinations: int = MAX_PARAM_COMBINATIONS,
) -> FittedModel:
    """Grid-search preprocessing + estimator together, then refit on all training rows.

    The search runs on the whole Pipeline, so imputers, encoders and scalers are fit
    on each CV training fold only (FR-012, NFR-002). Only `split.X_train` is used.

    Args:
        split: Output of `split_data`. Its task type and seed are reused.
        preprocessor: Output of `build_preprocessor`. Cloned, never fitted in place.
        estimator: Allow-listed estimator name (see `ESTIMATORS`).
        param_grid: Estimator parameters to search, with or without a `model__`
            prefix. None or empty fits the estimator's defaults once.
        cv_folds: Number of CV folds.
        scoring: sklearn scorer names. The first picks the winner. Defaults to
            MAE/RMSE/R² for regression and balanced accuracy/accuracy/F1 for
            classification.
        max_combinations: Search budget (NFR-009).

    Returns:
        The refit pipeline and a `FitResult` with the best parameters, per-fold
        CV scores and mean train-fold scores for every metric.

    Raises:
        ValueError: If the estimator is not allowed, a parameter is unknown, the grid
            is over budget, or `cv_folds` is under 2.
    """
    task = split.summary.task_type
    seed = split.summary.random_state
    if cv_folds < 2:
        raise ValueError(f"cv_folds must be at least 2, got {cv_folds}")
    model = make_estimator(estimator, task, seed)
    grid = _prefixed_grid(model, param_grid or {})
    n_combinations = len(ParameterGrid(grid))
    if n_combinations > max_combinations:
        raise ValueError(
            f"Grid has {n_combinations} combinations; the budget is {max_combinations}."
        )
    scorers = list(scoring or DEFAULT_SCORING[task])

    stratified = task is TaskType.CLASSIFICATION and split.summary.stratified
    splitter = StratifiedKFold if stratified else KFold
    cv = splitter(n_splits=cv_folds, shuffle=True, random_state=seed)
    pipeline = Pipeline([("prep", clone(preprocessor)), ("model", model)])
    # Train-fold scores feed the over/underfitting check in `diagnose` (FR-015).
    search = GridSearchCV(
        pipeline,
        grid,
        scoring=scorers,
        refit=scorers[0],
        cv=cv,
        error_score="raise",
        return_train_score=True,
    )

    started = time.perf_counter()
    search.fit(split.X_train, split.y_train)
    elapsed = time.perf_counter() - started

    best_params = {k.removeprefix("model__"): v for k, v in search.best_params_.items()}
    result = FitResult(
        estimator=estimator,
        task_type=task,
        best_params=best_params,
        n_combinations=n_combinations,
        cv_strategy=splitter.__name__,
        cv_folds=cv_folds,
        primary_metric=_score_name(scorers[0]),
        cv_scores=_cv_scores(search, scorers, cv_folds),
        train_scores=_train_scores(search, scorers),
        fit_seconds=round(elapsed, 3),
    )
    return FittedModel(pipeline=search.best_estimator_, result=result)

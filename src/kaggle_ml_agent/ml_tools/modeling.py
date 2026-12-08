"""Baselines and the bounded CV search on the full pipeline.

Owner: Area C (Kyle).
Requirements: FR-007 (baselines), FR-010 (target transform), FR-012 (CV plan),
FR-013 (fit and predict),
NFR-002 (search runs on the whole pipeline), NFR-003 (bounded choices),
NFR-004 (seed 42), NFR-009 (search budget).

Estimators are picked by name from a fixed allow-list, never built from model text.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any, TypeGuard

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Lasso, LogisticRegression, Ridge
from sklearn.metrics import get_scorer
from sklearn.model_selection import GridSearchCV, KFold, ParameterGrid, StratifiedKFold
from sklearn.pipeline import Pipeline

from kaggle_ml_agent.agents.models import TaskType

from .registry import register_tool
from .schemas import CVScore, DataSplit, FitResult, FittedModel, ParamValue, TargetTransform

# The calibration's search budget: at most 10 combinations, 3-fold CV by default.
MAX_PARAM_COMBINATIONS = 10
MAX_RUN_PARAM_COMBINATIONS = 10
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
    ("RandomForest", TaskType.REGRESSION): lambda seed: RandomForestRegressor(
        random_state=seed, n_estimators=100, max_depth=20
    ),
    ("RandomForest", TaskType.CLASSIFICATION): lambda seed: RandomForestClassifier(
        random_state=seed, n_estimators=100, max_depth=20
    ),
}

# Scorer names as sklearn knows them. The first one picks the refit winner.
DEFAULT_SCORING: dict[TaskType, list[str]] = {
    TaskType.REGRESSION: ["neg_mean_absolute_error", "neg_root_mean_squared_error", "r2"],
    TaskType.CLASSIFICATION: ["balanced_accuracy", "accuracy", "f1_macro"],
}

# Short names so CV scores line up with the test metrics from `evaluate`.
SCORE_NAMES = {"neg_mean_absolute_error": "mae", "neg_root_mean_squared_error": "rmse"}


def _is_number(value: ParamValue) -> TypeGuard[int | float]:
    """Return whether a parameter value is an integer or float, excluding booleans."""
    return type(value) in {int, float}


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
    estimator: BaseEstimator, param_grid: dict[str, list[ParamValue]], prefix: str = "model__"
) -> dict[str, list[ParamValue]]:
    valid = set(estimator.get_params())
    unknown = sorted(k for k in param_grid if k.removeprefix("model__") not in valid)
    if unknown:
        raise ValueError(f"Unknown parameters for {type(estimator).__name__}: {unknown}")
    return {f"{prefix}{k.removeprefix('model__')}": list(v) for k, v in param_grid.items()}


def validate_param_grid(
    estimator: str, task: TaskType, param_grid: dict[str, list[ParamValue]]
) -> int:
    """Validate planner supplied parameter names, values, and cost bounds.

    Args:
        estimator: Allow-listed model name.
        task: Regression or classification.
        param_grid: Unprefixed or pipeline-prefixed sklearn options.

    Returns:
        Number of grid combinations, with an empty grid counting as one fit.

    Raises:
        ValueError: If an option is unsupported, duplicated, empty, or too costly.
    """
    # make_estimator rejects anything off the allow-list, and _prefixed_grid rejects
    # parameter names sklearn doesn't know for that estimator.
    model = make_estimator(estimator, task)
    _prefixed_grid(model, param_grid)
    # A tighter allow-list on top: only parameters with a known, bounded cost. sklearn
    # accepts many more (n_jobs, warm_start, ...) that a planner shouldn't set.
    allowed_parameters = {
        "Ridge": {"alpha", "fit_intercept", "positive", "solver", "tol", "max_iter"},
        "Lasso": {"alpha", "fit_intercept", "positive", "selection", "tol", "max_iter"},
        "LogisticRegression": {"C", "fit_intercept", "solver", "penalty", "tol", "max_iter"},
        "RandomForest": {
            "n_estimators",
            "max_depth",
            "min_samples_split",
            "min_samples_leaf",
            "max_features",
            "max_leaf_nodes",
            "bootstrap",
            "max_samples",
            "criterion",
        },
        "DummyRegressor": {"strategy", "quantile"},
        "DummyClassifier": {"strategy", "constant"},
    }[estimator]
    normalized: dict[str, list[ParamValue]] = {}
    for key, values in param_grid.items():
        bare = key.removeprefix("model__")
        if bare not in allowed_parameters:
            raise ValueError(f"Parameter {bare!r} is not enabled for bounded {estimator} searches.")
        if not values:
            raise ValueError(f"Parameter {bare!r} has no candidate values.")
        if len(values) > MAX_PARAM_COMBINATIONS:
            raise ValueError(
                f"Parameter {bare!r} has more than {MAX_PARAM_COMBINATIONS} candidate values."
            )
        # repr rather than set(values), because Python treats 1 and True as equal and a set
        # would merge them.
        if len(values) != len({repr(value) for value in values}):
            raise ValueError(f"Parameter {bare!r} contains duplicate values.")
        normalized[bare] = values

        if estimator == "RandomForest":
            valid = True
            if bare == "n_estimators":
                valid = all(type(v) is int and 1 <= v <= 500 for v in values)
            elif bare == "max_depth":
                valid = all(type(v) is int and 1 <= v <= 40 for v in values)
            elif bare in {"min_samples_split", "min_samples_leaf"}:
                minimum = 2 if bare == "min_samples_split" else 1
                valid = all(
                    (type(v) is int and minimum <= v <= 100)
                    or (
                        _is_number(v)
                        and type(v) is float
                        and 0 < v <= (1 if bare == "min_samples_split" else 0.5)
                    )
                    for v in values
                )
            elif bare == "max_features":
                valid = all(
                    v in {"sqrt", "log2"} or (_is_number(v) and 0 < float(v) <= 1) for v in values
                )
            if not valid:
                raise ValueError(
                    f"{estimator}.{bare} contains a value outside the supported bounds."
                )
        elif estimator in {"Ridge", "Lasso"} and bare == "alpha":
            if not all(_is_number(v) and 0 < float(v) <= 1_000_000 for v in values):
                raise ValueError(f"{estimator}.alpha values must be in (0, 1000000].")
        elif estimator == "LogisticRegression":
            if bare == "C" and not all(_is_number(v) and 0 < float(v) <= 10_000 for v in values):
                raise ValueError("LogisticRegression.C values must be in (0, 10000].")
            if bare == "max_iter" and not all(type(v) is int and 1 <= v <= 5000 for v in values):
                raise ValueError("LogisticRegression.max_iter values must be between 1 and 5000.")
            if bare == "solver" and not all(
                v in {"lbfgs", "liblinear", "newton-cg", "newton-cholesky", "sag", "saga"}
                for v in values
            ):
                raise ValueError("LogisticRegression.solver contains an unsupported value.")
        elif estimator in {"Ridge", "Lasso"}:
            if bare == "max_iter" and not all(
                (v is None if estimator == "Ridge" else False)
                or (type(v) is int and 1 <= v <= 5000)
                for v in values
            ):
                raise ValueError(f"{estimator}.max_iter values must be between 1 and 5000.")
            if bare == "tol" and not all(_is_number(v) and 0 < float(v) <= 1 for v in values):
                raise ValueError(f"{estimator}.tol values must be in (0, 1].")
            if bare == "solver" and not all(
                v in {"auto", "svd", "cholesky", "lsqr", "sparse_cg", "sag", "saga", "lbfgs"}
                for v in values
            ):
                raise ValueError("Ridge.solver contains an unsupported value.")
            if bare == "selection" and not all(v in {"cyclic", "random"} for v in values):
                raise ValueError("Lasso.selection supports cyclic or random.")
        elif estimator == "RandomForest":
            if bare == "max_leaf_nodes" and not all(
                v is None or (type(v) is int and 2 <= v <= 1000) for v in values
            ):
                raise ValueError(
                    "RandomForest.max_leaf_nodes values must be None or between 2 and 1000."
                )
            if bare == "bootstrap" and not all(type(v) is bool for v in values):
                raise ValueError("RandomForest.bootstrap values must be boolean.")
            if bare == "max_samples" and not all(
                v is None or (_is_number(v) and 0 < float(v) <= 1) for v in values
            ):
                raise ValueError("RandomForest.max_samples values must be None or in (0, 1].")
            if bare == "criterion":
                choices = (
                    {"squared_error", "absolute_error", "friedman_mse"}
                    if task is TaskType.REGRESSION
                    else {"gini", "entropy", "log_loss"}
                )
                if not all(v in choices for v in values):
                    raise ValueError("RandomForest.criterion contains a task-incompatible value.")
        if bare in {"fit_intercept", "positive", "bootstrap"} and not all(
            type(v) is bool for v in values
        ):
            raise ValueError(f"{estimator}.{bare} values must be boolean.")
        if (
            estimator == "LogisticRegression"
            and bare == "penalty"
            and not all(v in {None, "l1", "l2"} for v in values)
        ):
            raise ValueError("LogisticRegression.penalty supports only l1, l2, or None.")
    # The grid multiplies: 2 parameters with 3 values each is 9 combinations.
    n_combinations = len(ParameterGrid(normalized))
    if n_combinations > MAX_PARAM_COMBINATIONS:
        raise ValueError(
            f"Grid has {n_combinations} combinations; the budget is {MAX_PARAM_COMBINATIONS}."
        )
    # Some values are only invalid together (an l1 penalty with the lbfgs solver), so
    # check every combination the grid will try.
    for combo in ParameterGrid(normalized):
        if estimator == "LogisticRegression":
            solver = combo.get("solver", "lbfgs")
            penalty = combo.get("penalty", "l2")
            compatible = penalty != "l1" or solver in {"liblinear", "saga"}
            compatible = compatible and not (penalty is None and solver == "liblinear")
            if not compatible:
                raise ValueError(
                    "LogisticRegression penalty and solver combination is unsupported."
                )
        elif estimator == "Ridge":
            if combo.get("solver", "auto") == "lbfgs" and not combo.get("positive", False):
                raise ValueError("Ridge solver='lbfgs' requires positive=True.")
        elif estimator == "RandomForest":
            if combo.get("max_samples") is not None and not combo.get("bootstrap", True):
                raise ValueError("RandomForest max_samples requires bootstrap=True.")
    return n_combinations


def _with_target_transform(
    model: BaseEstimator, transform: TargetTransform, split: DataSplit
) -> BaseEstimator:
    """Wrap a regressor so it learns log1p(y) and predicts back on y's scale.

    Why: prices and other right-skewed targets have a long tail of huge values.
    Fitting on log1p(y) turns multiplicative effects ("10% more horsepower, 10%
    higher price") into additive ones a linear model can learn, and stops a few
    expensive rows from dominating the squared-error loss.

    How: `TransformedTargetRegressor` applies `func` to y before `fit` and
    `inverse_func` to the output of `predict`. Everything outside the wrapper
    (GridSearchCV scorers, `evaluate`) only ever sees predictions in y's own units,
    so errors stay in dollars rather than log-dollars.

    Leakage: log1p is a fixed formula with nothing learned from the data, so it
    can't leak test information, and it still only runs inside each CV fold.
    """
    if transform == "none":
        return model
    # A log transform of class labels makes no sense.
    if split.summary.task_type is not TaskType.REGRESSION:
        raise ValueError(f"target_transform={transform!r} only applies to regression.")
    # log1p(y) = log(1 + y) is only defined for y > -1. Checked on the training
    # rows, the only target values the model is fit on. Failing here gives a clear
    # message instead of NaNs halfway through the search.
    low = float(split.y_train.min())
    if low <= -1:
        raise ValueError(
            f"target_transform='log1p' needs every target above -1; the training minimum is {low}."
        )
    # log1p / expm1 rather than log / exp: they're accurate near 0 and accept a
    # target of exactly 0 (log(0) is -inf).
    # check_inverse=False: expm1(log1p(y)) == y up to float error, no need to sample it.
    return TransformedTargetRegressor(
        regressor=model, func=np.log1p, inverse_func=np.expm1, check_inverse=False
    )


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
    target_transform: TargetTransform = "none",
    cv_strategy: str | None = None,
) -> FittedModel:
    """Grid-search preprocessing + estimator together, then refit on all training rows.

    The search runs on the whole Pipeline, so imputers, encoders and scalers are fit
    on each CV training fold only (FR-012, NFR-002). Only `split.X_train` is used.

    With `target_transform="log1p"` the regressor is fit on `log1p(y)` inside a
    `TransformedTargetRegressor`, and predictions are turned back with `expm1`, so CV
    scores, test metrics and predictions are all on the target's original scale.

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
        target_transform: `"none"` or `"log1p"` (regression only), usually
            `PreprocessingConfig.target_transform`.
        cv_strategy: `"KFold"` or `"StratifiedKFold"`; None follows the split policy.

    Returns:
        The refit pipeline and a `FitResult` with the best parameters, per-fold
        CV scores and mean train-fold scores for every metric.

    Raises:
        ValueError: If the estimator is not allowed, a parameter is unknown, the grid
            is over budget, `cv_folds` is outside 2 to 5, or the target transform doesn't
            fit the task or the target (log1p needs every target above -1).
    """
    task = split.summary.task_type
    seed = split.summary.random_state
    # The plan schema allows 3 or 5 folds; this also guards direct callers.
    if not 2 <= cv_folds <= 5:
        raise ValueError(f"cv_folds must be between 2 and 5, got {cv_folds}")
    if max_combinations > MAX_PARAM_COMBINATIONS:
        raise ValueError(
            f"max_combinations cannot exceed {MAX_PARAM_COMBINATIONS}, got {max_combinations}."
        )
    base_model = make_estimator(estimator, task, seed)
    model = _with_target_transform(base_model, target_transform, split)
    # GridSearchCV addresses parameters by path through the pipeline. Plain:
    #   Pipeline -> "model" (Ridge)                        -> "model__alpha"
    # With the log wrapper:
    #   Pipeline -> "model" (TransformedTargetRegressor)
    #            -> "regressor" (Ridge)                    -> "model__regressor__alpha"
    # Callers (and the plan) always write plain names like "alpha"; we add the
    # right prefix here and strip it again from best_params below.
    prefix = "model__" if model is base_model else "model__regressor__"
    # Validate keys against the bare estimator, which is where they really live.
    grid = _prefixed_grid(base_model, param_grid or {}, prefix)
    # Same validation the plan gate ran, repeated so a direct call can't skip it.
    n_combinations = validate_param_grid(estimator, task, param_grid or {})
    max_features_values = (param_grid or {}).get(
        "max_features", (param_grid or {}).get("model__max_features", [])
    )
    if any(type(value) is int and value > split.X_train.shape[1] for value in max_features_values):
        raise ValueError(
            f"RandomForest.max_features exceeds the {split.X_train.shape[1]} available features."
        )
    if n_combinations > max_combinations:
        raise ValueError(
            f"Grid has {n_combinations} combinations; the budget is {max_combinations}."
        )
    scorers = list(scoring or DEFAULT_SCORING[task])
    for scorer in scorers:
        try:
            get_scorer(scorer)
        except ValueError as exc:
            raise ValueError(f"Unsupported sklearn scoring metric {scorer!r}.") from exc

    # An explicit strategy from the plan wins; otherwise follow the split, so
    # stratified classification gets StratifiedKFold.
    strategies = {"KFold": KFold, "StratifiedKFold": StratifiedKFold}
    if cv_strategy is not None and cv_strategy not in strategies:
        raise ValueError(f"Unsupported CV strategy {cv_strategy!r}; use KFold or StratifiedKFold.")
    stratified = task is TaskType.CLASSIFICATION and split.summary.stratified
    splitter = (
        strategies[cv_strategy] if cv_strategy else (StratifiedKFold if stratified else KFold)
    )
    if splitter is StratifiedKFold and task is not TaskType.CLASSIFICATION:
        raise ValueError("StratifiedKFold only applies to classification.")
    if splitter is StratifiedKFold and int(split.y_train.value_counts().min()) < cv_folds:
        raise ValueError(
            f"StratifiedKFold with {cv_folds} folds needs at least {cv_folds} rows per class."
        )
    # Shuffled and seeded from the split, so the same --seed gives the same folds.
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

    # Back to plain names, so best_params looks the same with or without the wrapper.
    best_params = {k.removeprefix(prefix): v for k, v in search.best_params_.items()}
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
        target_transform=target_transform,
        fit_seconds=round(elapsed, 3),
    )
    return FittedModel(pipeline=search.best_estimator_, result=result)

"""Feature importances and model diagnostics for fitted, evaluated models.

Owner: Area C (Kyle).
Requirements: FR-015 (model diagnostics), FR-4.2 (feature importances, scope
calibration), NFR-003 (deterministic checks only).

Everything here reads results that already exist (a fitted pipeline, evaluation
reports). Nothing is refit and no test rows are touched, so it adds no leakage risk.
The thresholds are fixed constants, the same style as the outcome gate in
`agents/supervisors.py`.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from kaggle_ml_agent.agents.models import TaskType

from .registry import register_tool
from .schemas import (
    DiagnosticsReport,
    EvaluationReport,
    FeatureImportance,
    FeatureImportanceReport,
    FittedModel,
    ImportanceMethod,
    ModelDiagnostics,
)

# Metrics where lower is better. Every other metric `evaluate` reports is higher-better.
ERROR_METRICS = frozenset({"mae", "rmse"})

# Fold std above this is unstable on 0-to-1 scores. Same limit as the outcome gate.
FOLD_STD_LIMIT = 0.10
# For error metrics, which have no fixed scale: fold std as a share of the mean.
FOLD_RELATIVE_STD_LIMIT = 0.10
# Train score this far above the CV score counts as overfitting (0-to-1 scores).
OVERFIT_GAP = 0.15
# For error metrics: CV error this many times the train error counts as overfitting.
OVERFIT_ERROR_RATIO = 1.5
# A train score within this of the baseline's CV score counts as underfitting.
UNDERFIT_MARGIN = 0.05
# For error metrics: train error at least this share of the baseline's CV error.
UNDERFIT_ERROR_RATIO = 0.95
# A test score this far outside the CV mean (beyond 2 fold stds) doesn't match CV.
TEST_CV_TOLERANCE = 0.05
TEST_CV_RELATIVE_TOLERANCE = 0.15
# Fewer test rows than this makes any single test score shaky.
MIN_TRUSTED_TEST_ROWS = 30


def _column_widths(prep: ColumnTransformer) -> list[tuple[str, int]]:
    """Map each input column to how many encoded features it became, in output order.

    The model only sees the ColumnTransformer's output matrix. One-hot encoding
    turns a single input column like `color` into several outputs (`color_red`,
    `color_blue`, ...), so to report importance per *input* column we need to
    know how many consecutive outputs belong to each column. The output order is
    the order of `transformers_`, then the column order inside each transformer,
    which is exactly the order this loop walks.
    """
    widths: list[tuple[str, int]] = []
    # `transformers_` (with the underscore) is the fitted list. It includes the
    # `remainder` entry, which is "drop" here and produces no outputs.
    for _, transformer, columns in prep.transformers_:
        if transformer == "drop" or not len(columns):
            continue
        # Each branch is a Pipeline (impute -> scale or impute -> encode). Only the
        # last step decides how many output columns there are.
        last = transformer.steps[-1][1] if isinstance(transformer, Pipeline) else transformer
        if isinstance(last, OneHotEncoder):
            # drop=None, so each category is one output column. `categories_[i]`
            # holds the categories learned for the i-th input column.
            widths += [
                (str(c), len(cats)) for c, cats in zip(columns, last.categories_, strict=True)
            ]
        else:
            # Imputers, scalers and the ordinal encoder are one-in, one-out.
            widths += [(str(c), 1) for c in columns]
    return widths


def _raw_importances(model: object) -> tuple[ImportanceMethod, np.ndarray] | None:
    """Pull one non-negative number per encoded feature out of the fitted model.

    Duck-typed on sklearn's attribute names rather than the estimator class, so any
    allow-listed model that exposes one of them works without changes here.
    """
    if hasattr(model, "feature_importances_"):
        # Tree ensembles: mean decrease in impurity, already non-negative.
        return "impurity", np.asarray(model.feature_importances_, dtype=float)
    if hasattr(model, "coef_"):
        # Linear models: the sign says direction, not importance, so use the
        # magnitude. Bigger |coef| means the prediction moves more per unit change.
        coef = np.abs(np.asarray(model.coef_, dtype=float))
        # Multiclass models have one row per class; average their magnitudes.
        # Binary LogisticRegression and regressors give a single row or a 1-D array.
        return "coefficient", coef.mean(axis=0) if coef.ndim == 2 else coef
    # DummyRegressor / DummyClassifier ignore the features entirely.
    return None


def _ranked(names: Sequence[str], values: np.ndarray) -> list[FeatureImportance]:
    """Normalize to shares of the total and sort, most important first."""
    total = float(values.sum())
    # Shares make impurity and coefficient results read the same way (0 to 1,
    # summing to 1). If everything is 0, leave it at 0 rather than divide by 0.
    shares = values / total if total > 0 else values
    pairs = [
        FeatureImportance(feature=n, importance=float(v))
        for n, v in zip(names, shares, strict=True)
    ]
    # Python's sort is stable, so ties keep the preprocessor's order and two runs
    # always list features the same way.
    return sorted(pairs, key=lambda f: -f.importance)


@register_tool("feature_importances")
def feature_importances(fitted: FittedModel) -> FeatureImportanceReport:
    """Read the fitted model's own importances and map them back to input columns.

    RandomForest gives impurity importances. Ridge, Lasso and LogisticRegression give
    coefficient magnitudes, which only rank features fairly when numeric columns are
    scaled. Dummy baselines have none and say so. Nothing is refit.

    Args:
        fitted: Output of `search_and_fit`.

    Returns:
        Importances per input column (one-hot outputs added together) and per
        encoded feature, each normalized to sum to 1.
    """
    estimator = fitted.result.estimator
    # `search_and_fit` always builds Pipeline([("prep", ...), ("model", ...)]) and
    # refits it on all of X_train, so both steps here are already fitted.
    model = fitted.pipeline.named_steps["model"]
    # With target_transform="log1p" the model step is a TransformedTargetRegressor,
    # which has no importances of its own; the fitted estimator inside it does.
    model = getattr(model, "regressor_", model)
    prep: ColumnTransformer = fitted.pipeline.named_steps["prep"]
    raw = _raw_importances(model)
    if raw is None:
        # Not an error: a baseline simply has nothing to report (FR-014 style,
        # "unavailable with a reason" instead of zeros).
        return FeatureImportanceReport(
            estimator=estimator,
            method=None,
            unavailable_reason=f"{type(model).__name__} has no feature importances",
        )
    method, values = raw
    # Names like "numeric__x" and "categorical__color_red", one per model input.
    encoded = [str(n) for n in prep.get_feature_names_out()]
    widths = _column_widths(prep)
    # Safety check before slicing: the model's importances, the encoded names and
    # the per-column widths must all describe the same matrix. A mismatch would
    # mean a preprocessing step we don't know how to map; report it instead of
    # silently attributing importance to the wrong column.
    if len(values) != len(encoded) or sum(w for _, w in widths) != len(encoded):
        return FeatureImportanceReport(
            estimator=estimator,
            method=method,
            unavailable_reason=(
                f"{len(values)} importances for {len(encoded)} encoded features; "
                "can't map them to columns"
            ),
        )
    # Walk the importances in output order and add up each column's block, e.g.
    # widths [("x", 1), ("color", 3)] sums values[0:1] for x and values[1:4] for color.
    per_column = []
    start = 0
    for _, width in widths:
        per_column.append(values[start : start + width].sum())
        start += width
    note = None
    if method == "coefficient":
        # A coefficient is "change in prediction per unit of the feature", so it is
        # only comparable across features that share a scale. With StandardScaler
        # every numeric feature is in standard deviations; without it, a feature
        # measured in dollars and one in years can't be ranked against each other.
        scaled = any(
            isinstance(t, Pipeline) and "scale" in t.named_steps for _, t, _ in prep.transformers_
        )
        note = "Coefficient magnitudes on standardized numeric and 0/1 encoded features"
        if not scaled:
            note = "Coefficient magnitudes on unscaled features; the ranking follows units"
    if float(values.sum()) == 0:
        # Overrides the note above: a ranking of all zeros means nothing.
        note = "Every importance is 0 (for example Lasso shrank all coefficients)"
    return FeatureImportanceReport(
        estimator=estimator,
        method=method,
        columns=_ranked([c for c, _ in widths], np.asarray(per_column)),
        encoded_features=_ranked(encoded, values),
        note=note,
    )


def _compare_metric(report: EvaluationReport) -> str:
    """R2 on regression, otherwise the metric the search picked the winner on.

    Matches the outcome gate's choice, so both tell the same story.
    """
    if report.task_type is TaskType.REGRESSION:
        return "r2"
    # Fallback for reports built by hand without a primary metric.
    return report.primary_metric or "balanced_accuracy"


def _better(a: float, b: float, higher: bool) -> float:
    """How much better `a` is than `b`; positive means better.

    Lets every comparison below be written once, whether the metric is R² (higher
    is better) or MAE (lower is better).
    """
    return a - b if higher else b - a


def _diagnose_one(
    report: EvaluationReport, metric: str, higher: bool, baseline: EvaluationReport | None
) -> ModelDiagnostics:
    """Compute every FR-015 indicator for one model on one metric.

    Three scores per model, from least to most honest:
      - train: mean score on the CV training folds (the rows it learned from),
      - cv: mean score on the held-out CV folds (rows it didn't see in that fold),
      - test: score on the final held-out test set.
    Each flag compares two of them. A flag stays None when either side is missing,
    so "not checked" is never confused with "checked and fine".

    `baseline` is None when diagnosing the baseline itself, so the baseline gets no
    underfitting or improvement-over-baseline fields.
    """
    test = report.value(metric)
    cv = report.cv_scores.get(metric)
    train = report.train_scores.get(metric)
    diag = ModelDiagnostics(estimator=report.estimator, test_score=test)

    # 1. Fold stability: do the CV folds agree with each other?
    if cv is not None:
        diag.cv_mean, diag.cv_std, diag.cv_folds = cv.mean, cv.std, list(cv.folds)
        if higher:
            # 0-to-1 scores share one scale, so an absolute limit works.
            diag.unstable_folds = cv.std > FOLD_STD_LIMIT
        else:
            # Errors are in the target's units (dollars, km/h ...), so compare the
            # spread with the size of the error itself (coefficient of variation).
            diag.unstable_folds = cv.mean > 0 and cv.std / cv.mean > FOLD_RELATIVE_STD_LIMIT
        if diag.unstable_folds:
            diag.notes.append(f"{metric} varies across folds (std {cv.std:.3f})")

    # 2. Overfitting: much better on rows it trained on than on rows it didn't.
    diag.train_score = train
    if train is not None and cv is not None:
        if higher:
            diag.overfitting = train - cv.mean > OVERFIT_GAP
        else:
            # max(..., 1e-12) keeps a perfect train fit (error 0) from making the
            # comparison meaningless; any CV error then counts as a big gap.
            diag.overfitting = cv.mean > OVERFIT_ERROR_RATIO * max(train, 1e-12)
        if diag.overfitting:
            diag.notes.append(f"train {metric} {train:.3f} vs CV {cv.mean:.3f}")

    # 3. Underfitting: even on its own training rows it barely beats guessing.
    # Compared with the baseline's CV score, because the baseline is what "no
    # learning at all" looks like on this data.
    base_cv = baseline.cv_scores.get(metric) if baseline is not None else None
    if train is not None and base_cv is not None:
        if higher:
            diag.underfitting = train - base_cv.mean < UNDERFIT_MARGIN
        else:
            diag.underfitting = train >= UNDERFIT_ERROR_RATIO * base_cv.mean
        if diag.underfitting:
            diag.notes.append(f"even train {metric} {train:.3f} is close to the baseline")

    # 4. Test vs CV: CV is an estimate of test performance. A test score outside
    # the range the folds suggest (mean +/- 2 std, plus a small tolerance so a
    # zero-std CV isn't flagged for any tiny difference) means one of them is luck.
    if test is not None and cv is not None:
        tolerance = TEST_CV_TOLERANCE if higher else TEST_CV_RELATIVE_TOLERANCE * abs(cv.mean)
        diag.test_matches_cv = abs(test - cv.mean) <= 2 * cv.std + tolerance
        if not diag.test_matches_cv:
            diag.notes.append(f"test {metric} {test:.3f} is far from CV {cv.mean:.3f}")

    # 5. Baseline comparison on the test set (FR-007: a model must beat the dummy).
    base_test = baseline.value(metric) if baseline is not None else None
    if test is not None and base_test is not None:
        diag.improvement_over_baseline = _better(test, base_test, higher)
        diag.beats_baseline = diag.improvement_over_baseline > 0
    return diag


def _trade_offs(
    best: EvaluationReport, others: Sequence[EvaluationReport], metric: str
) -> list[str]:
    """List the other test metrics where some other candidate beats `best`.

    FR-015 says not to rank on one metric without showing the trade-offs. `best`
    won on `metric`; this checks every other metric it was scored on and, for each,
    names the strongest rival if that rival is actually better.
    """
    lines = []
    for m in best.metrics:
        own = m.value
        # Skip the ranking metric (best already wins it) and unavailable metrics.
        if m.name == metric or own is None:
            continue
        higher = m.name not in ERROR_METRICS
        rivals = [(o.estimator, v) for o in others if (v := o.value(m.name)) is not None]
        if not rivals:
            continue
        # The rival that beats `best` by the most on this metric.
        name, score = max(rivals, key=lambda p: _better(p[1], own, higher))
        if _better(score, own, higher) > 0:
            lines.append(f"{name} has better {m.name} ({score:.3f} vs {best.estimator} {own:.3f})")
    return lines


def _ranking_key(diag: ModelDiagnostics, higher: bool) -> tuple[bool, float]:
    """Sort key: best test score first, models without a test score last.

    The first element puts missing scores at the end (False sorts before True).
    The second flips the sign for higher-is-better metrics so an ascending sort
    still puts the best model first.
    """
    if diag.test_score is None:
        return (True, 0.0)
    return (False, -diag.test_score if higher else diag.test_score)


@register_tool("diagnose")
def diagnose(
    baseline: EvaluationReport,
    candidates: Sequence[EvaluationReport],
    metric: str | None = None,
) -> DiagnosticsReport:
    """FR-015: compare candidates with the baseline and say whether to trust the winner.

    For each model it reports, on one metric: test score, CV mean, std and folds,
    train score, gain over the baseline, and flags for unstable folds, overfitting
    (train much better than CV), underfitting (train barely better than the
    baseline) and a test score that disagrees with CV. The best candidate is
    trustworthy only if it beats the baseline, none of its flags are set, and the
    test set has at least `MIN_TRUSTED_TEST_ROWS` rows. Other test metrics where a
    different candidate wins are listed as trade-offs.

    Args:
        baseline: `evaluate` output for the Dummy baseline.
        candidates: `evaluate` output for each candidate model.
        metric: Metric to rank on. Defaults to R² for regression and the search's
            primary metric for classification, the same as the outcome gate.

    Returns:
        A `DiagnosticsReport` with candidates ranked best first.

    Raises:
        ValueError: If there are no candidates or task types are mixed.
    """
    if not candidates:
        raise ValueError("diagnose needs at least one candidate.")
    # Regression and classification metrics can't be compared, so mixing them is
    # a caller bug, not something to diagnose.
    mixed = sorted({r.estimator for r in candidates if r.task_type is not baseline.task_type})
    if mixed:
        raise ValueError(
            f"Candidates {mixed} weren't evaluated as {baseline.task_type.value} like the baseline."
        )
    metric = metric or _compare_metric(baseline)
    higher = metric not in ERROR_METRICS
    base_diag = _diagnose_one(baseline, metric, higher, None)
    diags = [_diagnose_one(r, metric, higher, baseline) for r in candidates]
    # Sort indexes rather than the diagnostics themselves, so `order` also tells us
    # which EvaluationReport goes with each ranked entry (needed for trade-offs).
    order = sorted(range(len(diags)), key=lambda i: _ranking_key(diags[i], higher))
    ranked = [diags[i] for i in order]

    # The verdict is about the winner only: is the model we'd pick trustworthy?
    # Every failed check adds a human-readable reason; no reasons means trustworthy.
    top = ranked[0]
    reasons: list[str] = []
    best: str | None = top.estimator if top.test_score is not None else None
    if best is None:
        # Ranking puts missing scores last, so if the top has none, nobody does.
        reasons.append(f"No candidate has a test {metric}")
    else:
        # `is not True` on purpose: None (couldn't compare) counts as a failure too.
        if top.beats_baseline is not True:
            reasons.append(f"{best} doesn't beat {baseline.estimator} on test {metric}")
        for flag, text in (
            (top.unstable_folds, f"{best} {metric} is unstable across CV folds"),
            (top.overfitting, f"{best} looks overfit (train much better than CV)"),
            (top.underfitting, f"{best} looks underfit (train barely beats the baseline)"),
            (top.test_matches_cv is False, f"{best} test {metric} disagrees with CV"),
        ):
            # Flags that are None (not checked) don't count against the model.
            if flag:
                reasons.append(text)
    # Every model is scored on the same test rows, so the baseline's count is the
    # test-set size. A handful of rows makes any single test score noisy.
    if baseline.n_test < MIN_TRUSTED_TEST_ROWS:
        reasons.append(f"Only {baseline.n_test} test rows (fewer than {MIN_TRUSTED_TEST_ROWS})")
    trade_offs = []
    if best is not None:
        best_report = candidates[order[0]]
        others = [candidates[i] for i in order[1:]]
        trade_offs = _trade_offs(best_report, others, metric)
    return DiagnosticsReport(
        metric=metric,
        higher_is_better=higher,
        baseline=base_diag,
        candidates=ranked,
        best=best,
        trade_offs=trade_offs,
        trustworthy=not reasons,
        reasons=reasons,
    )

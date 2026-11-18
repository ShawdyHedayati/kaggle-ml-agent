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
    """Map each input column to how many encoded features it became, in output order."""
    widths: list[tuple[str, int]] = []
    for _, transformer, columns in prep.transformers_:
        if transformer == "drop" or not len(columns):
            continue
        last = transformer.steps[-1][1] if isinstance(transformer, Pipeline) else transformer
        if isinstance(last, OneHotEncoder):
            # drop=None, so each category is one output column.
            widths += [
                (str(c), len(cats)) for c, cats in zip(columns, last.categories_, strict=True)
            ]
        else:
            widths += [(str(c), 1) for c in columns]
    return widths


def _raw_importances(model: object) -> tuple[ImportanceMethod, np.ndarray] | None:
    if hasattr(model, "feature_importances_"):
        return "impurity", np.asarray(model.feature_importances_, dtype=float)
    if hasattr(model, "coef_"):
        coef = np.abs(np.asarray(model.coef_, dtype=float))
        # Multiclass models have one row per class; average their magnitudes.
        return "coefficient", coef.mean(axis=0) if coef.ndim == 2 else coef
    return None


def _ranked(names: Sequence[str], values: np.ndarray) -> list[FeatureImportance]:
    total = float(values.sum())
    shares = values / total if total > 0 else values
    pairs = [
        FeatureImportance(feature=n, importance=float(v))
        for n, v in zip(names, shares, strict=True)
    ]
    # Ties keep the preprocessor's order, so the result is deterministic.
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
    model = fitted.pipeline.named_steps["model"]
    prep: ColumnTransformer = fitted.pipeline.named_steps["prep"]
    raw = _raw_importances(model)
    if raw is None:
        return FeatureImportanceReport(
            estimator=estimator,
            method=None,
            unavailable_reason=f"{type(model).__name__} has no feature importances",
        )
    method, values = raw
    encoded = [str(n) for n in prep.get_feature_names_out()]
    widths = _column_widths(prep)
    if len(values) != len(encoded) or sum(w for _, w in widths) != len(encoded):
        return FeatureImportanceReport(
            estimator=estimator,
            method=method,
            unavailable_reason=(
                f"{len(values)} importances for {len(encoded)} encoded features; "
                "can't map them to columns"
            ),
        )
    per_column = []
    start = 0
    for _, width in widths:
        per_column.append(values[start : start + width].sum())
        start += width
    note = None
    if method == "coefficient":
        scaled = any(
            isinstance(t, Pipeline) and "scale" in t.named_steps for _, t, _ in prep.transformers_
        )
        note = "Coefficient magnitudes on standardized numeric and 0/1 encoded features"
        if not scaled:
            note = "Coefficient magnitudes on unscaled features; the ranking follows units"
    if float(values.sum()) == 0:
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
    return report.primary_metric or "balanced_accuracy"


def _better(a: float, b: float, higher: bool) -> float:
    """How much better `a` is than `b`; positive means better."""
    return a - b if higher else b - a


def _diagnose_one(
    report: EvaluationReport, metric: str, higher: bool, baseline: EvaluationReport | None
) -> ModelDiagnostics:
    test = report.value(metric)
    cv = report.cv_scores.get(metric)
    train = report.train_scores.get(metric)
    diag = ModelDiagnostics(estimator=report.estimator, test_score=test)
    if cv is not None:
        diag.cv_mean, diag.cv_std, diag.cv_folds = cv.mean, cv.std, list(cv.folds)
        if higher:
            diag.unstable_folds = cv.std > FOLD_STD_LIMIT
        else:
            diag.unstable_folds = cv.mean > 0 and cv.std / cv.mean > FOLD_RELATIVE_STD_LIMIT
        if diag.unstable_folds:
            diag.notes.append(f"{metric} varies across folds (std {cv.std:.3f})")
    diag.train_score = train
    if train is not None and cv is not None:
        if higher:
            diag.overfitting = train - cv.mean > OVERFIT_GAP
        else:
            diag.overfitting = cv.mean > OVERFIT_ERROR_RATIO * max(train, 1e-12)
        if diag.overfitting:
            diag.notes.append(f"train {metric} {train:.3f} vs CV {cv.mean:.3f}")
    base_cv = baseline.cv_scores.get(metric) if baseline is not None else None
    if train is not None and base_cv is not None:
        if higher:
            diag.underfitting = train - base_cv.mean < UNDERFIT_MARGIN
        else:
            diag.underfitting = train >= UNDERFIT_ERROR_RATIO * base_cv.mean
        if diag.underfitting:
            diag.notes.append(f"even train {metric} {train:.3f} is close to the baseline")
    if test is not None and cv is not None:
        tolerance = TEST_CV_TOLERANCE if higher else TEST_CV_RELATIVE_TOLERANCE * abs(cv.mean)
        diag.test_matches_cv = abs(test - cv.mean) <= 2 * cv.std + tolerance
        if not diag.test_matches_cv:
            diag.notes.append(f"test {metric} {test:.3f} is far from CV {cv.mean:.3f}")
    base_test = baseline.value(metric) if baseline is not None else None
    if test is not None and base_test is not None:
        diag.improvement_over_baseline = _better(test, base_test, higher)
        diag.beats_baseline = diag.improvement_over_baseline > 0
    return diag


def _trade_offs(
    best: EvaluationReport, others: Sequence[EvaluationReport], metric: str
) -> list[str]:
    lines = []
    for m in best.metrics:
        own = m.value
        if m.name == metric or own is None:
            continue
        higher = m.name not in ERROR_METRICS
        rivals = [(o.estimator, v) for o in others if (v := o.value(m.name)) is not None]
        if not rivals:
            continue
        name, score = max(rivals, key=lambda p: _better(p[1], own, higher))
        if _better(score, own, higher) > 0:
            lines.append(f"{name} has better {m.name} ({score:.3f} vs {best.estimator} {own:.3f})")
    return lines


def _ranking_key(diag: ModelDiagnostics, higher: bool) -> tuple[bool, float]:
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
    mixed = sorted({r.estimator for r in candidates if r.task_type is not baseline.task_type})
    if mixed:
        raise ValueError(
            f"Candidates {mixed} weren't evaluated as {baseline.task_type.value} like the baseline."
        )
    metric = metric or _compare_metric(baseline)
    higher = metric not in ERROR_METRICS
    base_diag = _diagnose_one(baseline, metric, higher, None)
    diags = [_diagnose_one(r, metric, higher, baseline) for r in candidates]
    order = sorted(range(len(diags)), key=lambda i: _ranking_key(diags[i], higher))
    ranked = [diags[i] for i in order]

    top = ranked[0]
    reasons: list[str] = []
    best: str | None = top.estimator if top.test_score is not None else None
    if best is None:
        reasons.append(f"No candidate has a test {metric}")
    else:
        if top.beats_baseline is not True:
            reasons.append(f"{best} doesn't beat {baseline.estimator} on test {metric}")
        for flag, text in (
            (top.unstable_folds, f"{best} {metric} is unstable across CV folds"),
            (top.overfitting, f"{best} looks overfit (train much better than CV)"),
            (top.underfitting, f"{best} looks underfit (train barely beats the baseline)"),
            (top.test_matches_cv is False, f"{best} test {metric} disagrees with CV"),
        ):
            if flag:
                reasons.append(text)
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

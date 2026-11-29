"""Tests for the plan and pre-execution gates."""

from __future__ import annotations

import pytest

from kaggle_ml_agent.agents.models import Decision
from kaggle_ml_agent.agents.plan_generator import offline_plan
from kaggle_ml_agent.agents.supervisors import review_plan, review_pre_execution


def test_plan_gate_accepts_the_offline_plan(churn_profile, house_profile, config):
    """The offline planner should never make a plan its own gate rejects."""
    churn = offline_plan(churn_profile, config)
    house = offline_plan(house_profile, config)
    assert review_plan(churn, churn_profile, config).decision is Decision.ACCEPT
    assert review_plan(house, house_profile, config).decision is Decision.ACCEPT


def test_plan_gate_catches_unstratified_cv_on_imbalanced_data(churn_profile, config):
    """The spike finding, as a test."""
    plan = offline_plan(churn_profile, config)
    plan.cv.strategy = "KFold"
    review = review_plan(plan, churn_profile, config)
    assert review.decision is Decision.REVISE
    assert any("StratifiedKFold" in r for r in review.recommendations)


@pytest.mark.parametrize(
    ("field", "value", "evidence"),
    [
        ("strategy", "GroupKFold", "GroupKFold is unsupported"),
        ("search_method", "RandomizedSearchCV", "not supported by the executor"),
    ],
)
def test_plan_gate_rejects_executor_choices_without_implementation(
    house_profile, config, field, value, evidence
):
    plan = offline_plan(house_profile, config)
    setattr(plan.cv, field, value)
    review = review_plan(plan, house_profile, config)
    assert review.decision is Decision.REVISE
    assert any(evidence in line for line in review.evidence)
    assert review.recommendations


def test_plan_gate_rejects_run_wide_budget_before_execution(house_profile, config):
    plan = offline_plan(house_profile, config)
    plan.candidates[0].param_grid = {"alpha": [0.1 * i for i in range(1, 11)]}
    review = review_plan(plan, house_profile, config)
    assert review.decision is Decision.REVISE
    assert any("run-wide budget" in line for line in review.evidence)


def test_plan_gate_rejects_an_exclusion_that_is_not_applied_by_profile(house_profile, config):
    plan = offline_plan(house_profile, config)
    plan.framing.excluded_columns = ["unknown_feature"]
    review = review_plan(plan, house_profile, config)
    assert review.decision is Decision.REVISE
    assert any("not profile features" in line for line in review.evidence)


def test_plan_gate_rejects_duplicate_candidates(house_profile, config):
    plan = offline_plan(house_profile, config)
    plan.candidates[1].estimator = plan.candidates[0].estimator
    review = review_plan(plan, house_profile, config)
    assert review.decision is Decision.REVISE
    assert any("duplicated" in line for line in review.evidence)


def test_plan_gate_catches_unstratified_split(churn_profile, config):
    plan = offline_plan(churn_profile, config)
    plan.split.stratify = False
    assert review_plan(plan, churn_profile, config).decision is Decision.REVISE


def test_plan_gate_allows_plain_kfold_on_balanced_data(churn_profile, config):
    """Stratification is the fix for imbalance, so a 50/50 target is fine."""
    balanced = churn_profile.model_copy(update={"minority_class_fraction": 0.48})
    plan = offline_plan(balanced, config)
    plan.cv.strategy = "KFold"
    plan.split.stratify = True
    assert review_plan(plan, balanced, config).decision is Decision.ACCEPT


def test_plan_gate_catches_mismatched_baseline(house_profile, config):
    plan = offline_plan(house_profile, config)
    plan.baseline = "DummyClassifier"
    review = review_plan(plan, house_profile, config)
    assert review.decision is Decision.REVISE
    assert any("DummyRegressor" in r for r in review.recommendations)


def test_plan_gate_catches_a_regression_model_on_classification(churn_profile, config):
    plan = offline_plan(churn_profile, config)
    plan.candidates[0].estimator = "Ridge"
    review = review_plan(plan, churn_profile, config)
    assert review.decision is Decision.REVISE
    assert any("Ridge" in e for e in review.evidence)


def test_plan_gate_catches_a_classification_model_on_regression(house_profile, config):
    plan = offline_plan(house_profile, config)
    plan.candidates[0].estimator = "LogisticRegression"
    review = review_plan(plan, house_profile, config)
    assert review.decision is Decision.REVISE
    assert any("LogisticRegression" in e for e in review.evidence)


def test_plan_gate_allows_trees_on_both_tasks(churn_profile, house_profile, config):
    # RandomForest, since LightGBM isn't one Area C can fit yet (#41).
    for profile in (churn_profile, house_profile):
        plan = offline_plan(profile, config)
        assert plan.candidates[1].estimator == "RandomForest"
        assert review_plan(plan, profile, config).decision is Decision.ACCEPT


def test_plan_gate_counts_the_grid_not_the_parameters(house_profile, config):
    """Two parameters with four values each is 16 fits, not 2."""
    plan = offline_plan(house_profile, config)
    plan.candidates[1].param_grid = {
        "n_estimators": [50, 100, 200, 400],
        "max_depth": [5, 10, 20, 30],
    }
    review = review_plan(plan, house_profile, config)
    assert review.decision is Decision.REVISE
    assert "16 combinations" in review.evidence[0]


def test_plan_gate_catches_missing_scaling(house_profile, config):
    plan = offline_plan(house_profile, config)
    plan.preprocessing.apply_scaling = False
    assert review_plan(plan, house_profile, config).decision is Decision.REVISE


def test_plan_gate_catches_a_seed_that_does_not_match_the_run(house_profile, config):
    """NFR-4. A plan with its own seed breaks reproducibility."""
    plan = offline_plan(house_profile, config)
    plan.split.random_state = 999
    review = review_plan(plan, house_profile, config)
    assert review.decision is Decision.REVISE
    assert any("999" in e for e in review.evidence)


def test_plan_gate_catches_classification_metrics_on_regression(house_profile, config):
    plan = offline_plan(house_profile, config)
    plan.cv.scoring = ["accuracy", "f1_macro"]
    assert review_plan(plan, house_profile, config).decision is Decision.REVISE


def test_plan_gate_rejects_once_the_budget_is_spent(churn_profile, config):
    """FR-008 wants exhausted revisions to be a terminal outcome."""
    plan = offline_plan(churn_profile, config)
    plan.cv.strategy = "KFold"
    review = review_plan(plan, churn_profile, config, iteration=config.max_iterations)
    assert review.decision is Decision.REJECT
    assert any("budget" in e for e in review.evidence)


def test_plan_gate_rejects_on_the_last_plan_attempt(churn_profile, config):
    """max_iterations counts plan attempts, same as the graph, so the last one can't revise."""
    plan = offline_plan(churn_profile, config)
    plan.cv.strategy = "KFold"
    second_to_last = review_plan(plan, churn_profile, config, config.max_iterations - 2)
    last = review_plan(plan, churn_profile, config, config.max_iterations - 1)
    assert second_to_last.decision is Decision.REVISE
    assert last.decision is Decision.REJECT


@pytest.mark.parametrize("profile_name", ["churn_profile", "house_profile"])
def test_plan_gate_sends_back_a_model_area_c_cant_fit(profile_name, request, config):
    """#41. LightGBM passes the schema but isn't in Kyle's allow-list yet."""
    profile = request.getfixturevalue(profile_name)
    plan = offline_plan(profile, config)
    plan.candidates[-1].estimator = "LightGBM"
    review = review_plan(plan, profile, config)
    assert review.decision is Decision.REVISE
    assert any("can't fit LightGBM" in e for e in review.evidence)
    assert any("RandomForest" in r for r in review.recommendations)


def test_accepts_a_good_plan(churn_profile, churn_csv, config):
    review = review_pre_execution(churn_csv, offline_plan(churn_profile, config))
    assert review.decision is Decision.ACCEPT
    assert review.gate == "pre_execution"


def test_handles_an_excel_bom(churn_profile, churn_csv, config):
    """Excel puts a BOM at the start. The first column still has to match."""
    bom_csv = churn_csv.with_name("churn_bom.csv")
    bom_csv.write_bytes(b"\xef\xbb\xbf" + churn_csv.read_bytes())
    plan = offline_plan(churn_profile, config)
    plan.framing.excluded_columns = ["customer_id"]
    review = review_pre_execution(bom_csv, plan)
    assert review.decision is Decision.ACCEPT


def test_rejects_missing_file(churn_profile, tmp_path, config):
    review = review_pre_execution(tmp_path / "nope.csv", offline_plan(churn_profile, config))
    assert review.decision is Decision.REJECT


def test_rejects_a_directory(churn_profile, tmp_path, config):
    review = review_pre_execution(tmp_path, offline_plan(churn_profile, config))
    assert review.decision is Decision.REJECT


def test_revises_when_target_missing(house_profile, churn_csv, config):
    """Fixable, so revise rather than reject. ask_user supplies the name."""
    review = review_pre_execution(churn_csv, offline_plan(house_profile, config))
    assert review.decision is Decision.REVISE
    assert "sale_price" in review.evidence[0]


def test_suggests_a_case_fix(churn_profile, churn_csv, config):
    plan = offline_plan(churn_profile, config)
    plan.framing.target_column = "CHURNED_NEXT_30D"
    review = review_pre_execution(churn_csv, plan)
    assert review.decision is Decision.REVISE
    assert "case" in review.recommendations[0]


def test_flags_target_in_excluded(churn_profile, churn_csv, config):
    plan = offline_plan(churn_profile, config)
    plan.framing.excluded_columns = ["churned_next_30d"]
    review = review_pre_execution(churn_csv, plan)
    assert review.decision is Decision.REVISE


def test_flags_unknown_excluded_column(churn_profile, churn_csv, config):
    plan = offline_plan(churn_profile, config)
    plan.framing.excluded_columns = ["not_a_real_column"]
    review = review_pre_execution(churn_csv, plan)
    assert review.decision is Decision.REVISE


def test_plan_gate_catches_accuracy_first_on_imbalanced_data(churn_profile, config):
    """Tommy's accuracy trap. The first metric picks the winner."""
    plan = offline_plan(churn_profile, config)
    plan.cv.scoring = ["accuracy", "f1_macro"]
    review = review_plan(plan, churn_profile, config)
    assert review.decision is Decision.REVISE
    assert any("f1_macro or roc_auc" in r for r in review.recommendations)


def test_plan_gate_allows_accuracy_first_on_balanced_data(churn_profile, config):
    balanced = churn_profile.model_copy(update={"minority_class_fraction": 0.48})
    plan = offline_plan(balanced, config)
    assert plan.cv.scoring[0] == "accuracy"
    assert review_plan(plan, balanced, config).decision is Decision.ACCEPT


def test_plan_gate_scales_the_line_for_multi_class(churn_profile, config):
    """15% isn't imbalanced with 10 classes, an even share is 10%."""
    ten_classes = churn_profile.model_copy(
        update={"minority_class_fraction": 0.15, "n_classes": 10}
    )
    plan = offline_plan(ten_classes, config)
    plan.cv.strategy = "KFold"
    plan.split.stratify = True
    assert review_plan(plan, ten_classes, config).decision is Decision.ACCEPT


def test_plan_gate_still_catches_a_tiny_class_in_multi_class(churn_profile, config):
    ten_classes = churn_profile.model_copy(
        update={"minority_class_fraction": 0.02, "n_classes": 10}
    )
    plan = offline_plan(ten_classes, config)
    plan.cv.strategy = "KFold"
    assert review_plan(plan, ten_classes, config).decision is Decision.REVISE


def test_plan_gate_catches_a_first_metric_evaluate_does_not_report(churn_profile, config):
    """#22. The outcome gate compares on this, so Area C has to report it."""
    plan = offline_plan(churn_profile, config)
    plan.cv.scoring = ["neg_log_loss", "accuracy", "f1_macro"]
    review = review_plan(plan, churn_profile, config)
    assert review.decision is Decision.REVISE
    assert any("doesn't report" in e for e in review.evidence)


def test_plan_gate_rejects_a_changed_feature_task_or_target(house_profile, config):
    plan = offline_plan(house_profile, config)
    plan.framing.target_column = "other_target"
    review = review_plan(plan, house_profile, config)
    assert review.decision is Decision.REVISE
    assert any("requested target" in line for line in review.evidence)

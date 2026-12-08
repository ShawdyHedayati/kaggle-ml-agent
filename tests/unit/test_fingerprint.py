import hashlib
import math

import pytest
from pydantic import ValidationError

from kaggle_ml_agent.agents.models import TaskType
from kaggle_ml_agent.memory.fingerprint import (
    FINGERPRINT_PARTS,
    CachedSearch,
    FingerprintError,
    canonical_json,
    changed_parts,
    fingerprint,
    lock_digest,
    lookup,
)
from kaggle_ml_agent.memory.jsonl_memory import SEARCH_CACHE_FILE, JsonlRunStore
from kaggle_ml_agent.ml_tools.schemas import CVScore, FitResult

INPUT = "a" * 64
LOCK = "b" * 64
PLAN = {
    "plan": {"baseline": "dummy_regressor", "candidates": [{"estimator": "ridge"}]},
    "target_transform": "none",
    "numeric_columns": ["mileage", "year"],
}


def _fp(**overrides):
    args = {
        "input_sha256": INPUT,
        "code_version": "4aa2203",
        "lock_sha256": LOCK,
        "search_inputs": PLAN,
    }
    args.update(overrides)
    return fingerprint(**args)


def _result(estimator="ridge"):
    return FitResult(
        estimator=estimator,
        task_type=TaskType.REGRESSION,
        best_params={"alpha": 1.0},
        n_combinations=3,
        cv_strategy="KFold",
        cv_folds=3,
        primary_metric="rmse",
        cv_scores={"rmse": CVScore(mean=1.5, std=0.1, folds=[1.4, 1.5, 1.6])},
        fit_seconds=0.2,
    )


def _cache(run_id="r1", fp=None):
    return CachedSearch(
        run_id=run_id,
        fingerprint=fp or _fp(),
        results=[_result("dummy_regressor"), _result("ridge")],
    )


@pytest.fixture
def store(tmp_path):
    with JsonlRunStore(tmp_path) as s:
        yield s


# ---------- fingerprint ----------


def test_same_inputs_give_the_same_fingerprint():
    assert _fp() == _fp()
    assert _fp().key == _fp().key


def test_key_order_in_search_inputs_does_not_matter():
    reordered = {"numeric_columns": PLAN["numeric_columns"], **PLAN}
    assert _fp(search_inputs=reordered).plan_sha256 == _fp().plan_sha256


def test_plan_digest_is_sha256_of_canonical_json():
    expected = hashlib.sha256(canonical_json(PLAN).encode("utf-8")).hexdigest()
    assert _fp().plan_sha256 == expected


@pytest.mark.parametrize(
    ("override", "part"),
    [
        ({"input_sha256": "c" * 64}, "input_sha256"),
        ({"code_version": "834cf67"}, "code_version"),
        ({"lock_sha256": "d" * 64}, "lock_sha256"),
        ({"search_inputs": {**PLAN, "target_transform": "log1p"}}, "plan_sha256"),
    ],
)
def test_each_part_changes_the_key_and_is_named(override, part):
    changed = _fp(**override)
    assert changed.key != _fp().key
    assert changed_parts(_fp(), changed) == (part,)


def test_changed_parts_are_reported_in_a_fixed_order():
    changed = _fp(lock_sha256="d" * 64, input_sha256="c" * 64)
    assert changed_parts(_fp(), changed) == ("input_sha256", "lock_sha256")
    assert FINGERPRINT_PARTS == ("input_sha256", "code_version", "lock_sha256", "plan_sha256")


def test_non_json_search_inputs_are_rejected():
    with pytest.raises(FingerprintError, match="JSON-safe"):
        _fp(search_inputs={"plan": object()})
    with pytest.raises(FingerprintError, match="JSON-safe"):
        _fp(search_inputs={"alpha": math.nan})


def test_bad_digest_or_empty_code_version_is_rejected():
    with pytest.raises(ValidationError):
        _fp(input_sha256="not-a-digest")
    with pytest.raises(ValidationError):
        _fp(lock_sha256="A" * 64)
    with pytest.raises(ValidationError):
        _fp(code_version="")


def test_lock_digest_ignores_line_endings(tmp_path):
    lf = tmp_path / "lf.lock"
    crlf = tmp_path / "crlf.lock"
    lf.write_bytes(b'version = 1\n[[package]]\nname = "pandas"\n')
    crlf.write_bytes(b'version = 1\r\n[[package]]\r\nname = "pandas"\r\n')
    assert lock_digest(lf) == lock_digest(crlf)
    assert lock_digest(lf) == hashlib.sha256(lf.read_bytes()).hexdigest()


def test_lock_digest_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        lock_digest(tmp_path / "uv.lock")


# ---------- lookup ----------


def test_lookup_hit_returns_saved_results():
    found = lookup(_cache(), _fp())
    assert found.hit
    assert [r.estimator for r in found.results] == ["dummy_regressor", "ridge"]
    assert found.changed == ()


def test_lookup_miss_names_what_changed():
    found = lookup(_cache(), _fp(code_version="834cf67"))
    assert not found.hit
    assert found.results is None
    assert found.changed == ("code_version",)


def test_lookup_without_cache_is_a_miss_with_nothing_changed():
    found = lookup(None, _fp())
    assert not found.hit
    assert found.changed == ()


def test_cache_needs_at_least_one_result():
    with pytest.raises(ValidationError):
        CachedSearch(run_id="r1", fingerprint=_fp(), results=[])


# ---------- store ----------


def test_save_and_load_round_trip(store):
    run_id = store.create_run("r1")
    store.save_search_cache(_cache(run_id))
    loaded = store.load_search_cache(run_id)
    assert loaded == _cache(run_id)
    assert lookup(loaded, _fp()).hit
    assert not (store.root / run_id / f"{SEARCH_CACHE_FILE}.tmp").exists()


def test_save_replaces_earlier_cache(store):
    run_id = store.create_run("r1")
    store.save_search_cache(_cache(run_id))
    newer = _fp(code_version="834cf67")
    store.save_search_cache(_cache(run_id, fp=newer))
    assert store.load_search_cache(run_id).fingerprint == newer


def test_load_missing_cache_returns_none(store):
    run_id = store.create_run("r1")
    assert store.load_search_cache(run_id) is None


def test_save_to_unknown_run_raises(store):
    with pytest.raises(FileNotFoundError):
        store.save_search_cache(_cache("missing"))


def test_saving_cache_does_not_touch_the_log(store):
    run_id = store.create_run("r1")
    log = store.root / run_id / "execution_memory.jsonl"
    before = log.read_bytes()
    store.save_search_cache(_cache(run_id))
    assert log.read_bytes() == before

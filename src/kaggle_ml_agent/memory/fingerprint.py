"""Fingerprint cache, so a resumed run can skip a repeated model search.

Owner: Area D (Spencer).
Requirements: FR-019 (skip expensive search unless its inputs changed), NFR-005.

A `SearchFingerprint` digests what a search depends on: the input file, the code
version, `uv.lock`, and the plan. The search results are saved with it in
`search_cache.json`, and on resume `lookup` returns them only if all four still
match; otherwise it names what changed.

Only `FitResult`s are cached, not fitted models: loading a pickled model runs code
from the file, which hard rule 2 forbids. A hit still refits each model once with
its `best_params`, but skips the grid search.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, NamedTuple

from pydantic import BaseModel, Field

from kaggle_ml_agent.agents.models import SCHEMA_VERSION
from kaggle_ml_agent.ml_tools.schemas import FitResult

SHA256_PATTERN = r"^[0-9a-f]{64}$"

# Field order is the order `lookup` reports changes in.
FINGERPRINT_PARTS = ("input_sha256", "code_version", "lock_sha256", "plan_sha256")


class FingerprintError(ValueError):
    """The search inputs can't be fingerprinted because they aren't JSON-safe."""


class SearchFingerprint(BaseModel):
    """What a model search depended on, as one digest per FR-019 condition.

    Attributes:
        input_sha256: SHA-256 of the dataset file.
        code_version: Which code ran, for example a git commit hash.
        lock_sha256: SHA-256 of the dependency lockfile, line endings normalized.
        plan_sha256: SHA-256 of the search inputs as canonical JSON.
    """

    input_sha256: str = Field(pattern=SHA256_PATTERN)
    code_version: str = Field(min_length=1)
    lock_sha256: str = Field(pattern=SHA256_PATTERN)
    plan_sha256: str = Field(pattern=SHA256_PATTERN)

    @property
    def key(self: SearchFingerprint) -> str:
        """One SHA-256 over all four parts, for logs and quick comparison."""
        joined = "\n".join(getattr(self, part) for part in FINGERPRINT_PARTS)
        return hashlib.sha256(joined.encode("utf-8")).hexdigest()


class CachedSearch(BaseModel):
    """A run's search results, saved with the fingerprint they were computed under.

    Attributes:
        schema_version: Version of this record's shape.
        run_id: The run the search belongs to.
        fingerprint: What the search depended on.
        results: One `FitResult` per fitted model, baseline included.
    """

    schema_version: str = SCHEMA_VERSION
    run_id: str = Field(min_length=1)
    fingerprint: SearchFingerprint
    results: list[FitResult] = Field(min_length=1)


class CacheLookup(NamedTuple):
    """The outcome of `lookup`.

    Attributes:
        results: The saved results on a hit, otherwise None.
        changed: On a miss, the fingerprint parts that differ, in
            `FINGERPRINT_PARTS` order. Empty on a hit and when there is no cache.
    """

    results: list[FitResult] | None
    changed: tuple[str, ...]

    @property
    def hit(self: CacheLookup) -> bool:
        """Whether the saved results can be reused."""
        return self.results is not None


def canonical_json(value: Mapping[str, Any]) -> str:
    """Serialize search inputs the same way every time, so equal inputs digest equally.

    Keys are sorted and whitespace is fixed. NaN and infinity are rejected because
    they aren't valid JSON.

    Args:
        value: JSON-safe search inputs, for example
            `{"plan": plan.model_dump(mode="json"), "target_transform": "log1p"}`.

    Returns:
        The canonical JSON text.

    Raises:
        FingerprintError: If the value isn't JSON-safe.
    """
    try:
        return json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        )
    except (TypeError, ValueError) as exc:
        raise FingerprintError(f"Search inputs must be JSON-safe: {exc}") from exc


def lock_digest(path: Path | str) -> str:
    """Return the SHA-256 of a lockfile, with line endings normalized to LF.

    Git can check out `uv.lock` with CRLF on Windows and LF elsewhere. Normalizing
    keeps the same lockfile from looking like a dependency change between machines.

    Args:
        path: Path to the lockfile, usually `uv.lock` at the repository root.

    Returns:
        Hex SHA-256 digest.

    Raises:
        FileNotFoundError: If the lockfile doesn't exist.
    """
    data = Path(path).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def fingerprint(
    *,
    input_sha256: str,
    code_version: str,
    lock_sha256: str,
    search_inputs: Mapping[str, Any],
) -> SearchFingerprint:
    """Build the fingerprint of a model search.

    Args:
        input_sha256: SHA-256 of the dataset file, from the manifest.
        code_version: Which code is running, for example the git commit.
        lock_sha256: From `lock_digest`.
        search_inputs: Everything else the search result depends on, JSON-safe. Pass
            the plan, the target transform, and the feature columns.

    Returns:
        The fingerprint.

    Raises:
        FingerprintError: If `search_inputs` isn't JSON-safe.
        pydantic.ValidationError: If a digest isn't 64 lowercase hex characters or
            `code_version` is empty.
    """
    plan_sha256 = hashlib.sha256(canonical_json(search_inputs).encode("utf-8")).hexdigest()
    return SearchFingerprint(
        input_sha256=input_sha256,
        code_version=code_version,
        lock_sha256=lock_sha256,
        plan_sha256=plan_sha256,
    )


def changed_parts(saved: SearchFingerprint, current: SearchFingerprint) -> tuple[str, ...]:
    """Return the names of the fingerprint parts that differ, in a fixed order.

    Args:
        saved: The fingerprint the cache was saved under.
        current: The fingerprint of the run being resumed.

    Returns:
        Names from `FINGERPRINT_PARTS`; empty if the fingerprints match.
    """
    return tuple(
        part for part in FINGERPRINT_PARTS if getattr(saved, part) != getattr(current, part)
    )


def lookup(cache: CachedSearch | None, current: SearchFingerprint) -> CacheLookup:
    """Decide whether a saved search can be reused.

    Args:
        cache: What `JsonlRunStore.load_search_cache` returned, possibly None.
        current: The fingerprint of the run being resumed.

    Returns:
        A hit with the saved results if every part matches. Otherwise a miss, with
        the changed parts named (none when there was no cache to compare).
    """
    if cache is None:
        return CacheLookup(results=None, changed=())
    changed = changed_parts(cache.fingerprint, current)
    if changed:
        return CacheLookup(results=None, changed=changed)
    return CacheLookup(results=list(cache.results), changed=())

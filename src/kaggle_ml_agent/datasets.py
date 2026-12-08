"""Turn `--dataset` into a local CSV: a path, a Kaggle ref, or a Kaggle URL.

Owner: Area E (Shawdy).
Requirements: proposal section 4 (`--dataset`), FR-001 (Kaggle input), FR-002 (manifest).

Accepted forms:

    data/cars.csv                                       local file
    owner/dataset                                       Kaggle ref, one CSV inside
    owner/dataset/file.csv                              Kaggle ref, pick one CSV
    https://www.kaggle.com/datasets/owner/dataset       Kaggle URL, same as owner/dataset

Kaggle downloads go to `<cache>/<owner>/<dataset>/` and are reused on the next run, so
a demo doesn't download twice. Archives are bounded before extraction. A `.complete`
marker is written once a download finishes, so an interrupted one is downloaded again
rather than reused. The Kaggle API
finds its credentials itself (`kaggle auth login`, `~/.kaggle/access_token`,
`KAGGLE_API_TOKEN`, `~/.kaggle/kaggle.json`, or `KAGGLE_USERNAME` / `KAGGLE_KEY`). The
token never goes into events, the manifest, or the report.
"""

from __future__ import annotations

import importlib
import re
import shutil
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

# owner/dataset, optionally /path/to/file.csv inside it. Kaggle slugs are letters,
# digits, - _ and . (but never just "." or "..", checked separately).
_REF = re.compile(r"^(?P<owner>[\w.-]+)/(?P<slug>[\w.-]+)(?:/(?P<file>[^\\]+))?$")
# One owner or slug on its own, for refs taken from a URL.
_SLUG = re.compile(r"[\w.-]+")


def _is_slug(part: str) -> bool:
    """A Kaggle owner or dataset slug, never "." or ".." (they'd escape the cache)."""
    return _SLUG.fullmatch(part) is not None and part not in {".", ".."}


# Written after a download finishes. A folder without it is a partial download.
COMPLETE_MARKER = ".complete"
MAX_CSV_BYTES = 50_000_000

_SETUP_HELP = (
    "Kaggle isn't set up. Any of these works: run `kaggle auth login`; put a token in "
    "~/.kaggle/access_token or KAGGLE_API_TOKEN; or put the older kaggle.json in "
    "~/.kaggle/ (kaggle.com, Settings, API). KAGGLE_USERNAME / KAGGLE_KEY in the "
    "environment or a .env file also work."
)

# Downloads the dataset `ref` ("owner/dataset") into a folder, unzipped.
Downloader = Callable[[str, Path], None]


class DatasetError(Exception):
    """`--dataset` can't be turned into a CSV.

    Attributes:
        kind: `input` (the dataset or file is wrong) or `configuration` (no Kaggle
            token), matching the harness's failure classes.
    """

    def __init__(self: DatasetError, kind: str, message: str) -> None:
        """Create the error.

        Args:
            kind: `input` or `configuration`.
            message: What went wrong and what to do about it.
        """
        super().__init__(message)
        self.kind = kind


class ChooseFileError(Exception):
    """The Kaggle dataset has several CSVs and the user has to pick one."""


@dataclass(frozen=True)
class KaggleRef:
    """A parsed Kaggle dataset reference.

    Attributes:
        owner: Dataset owner's username.
        slug: Dataset name.
        file: CSV inside the dataset, if the user named one.
    """

    owner: str
    slug: str
    file: str | None = None

    @property
    def ref(self: KaggleRef) -> str:
        """`owner/dataset`, the form the Kaggle API takes."""
        return f"{self.owner}/{self.slug}"


@dataclass(frozen=True)
class ResolvedDataset:
    """Where the CSV ended up, and where it came from (for the manifest).

    Attributes:
        path: Local CSV.
        source: `local` or `kaggle`.
        kaggle_ref: `owner/dataset` for Kaggle downloads.
        downloaded: False when a cached download was reused.
        files: Every CSV in the Kaggle dataset, so the report can list the others.
    """

    path: Path
    source: str
    kaggle_ref: str | None = None
    downloaded: bool = False
    files: tuple[str, ...] = ()


def parse_kaggle_ref(dataset: str) -> KaggleRef | None:
    """Read a Kaggle ref or dataset URL.

    Args:
        dataset: What the user passed to `--dataset`.

    Returns:
        The parsed ref, or None if `dataset` isn't one.
    """
    text = dataset.strip()
    if text.startswith(("http://", "https://")):
        url = urlparse(text)
        if url.netloc != "kaggle.com" and not url.netloc.endswith(".kaggle.com"):
            return None
        parts = [p for p in url.path.split("/") if p]
        # /datasets/owner/dataset, sometimes followed by /data or /versions/3.
        if len(parts) < 3 or parts[0] != "datasets":
            return None
        if not (_is_slug(parts[1]) and _is_slug(parts[2])):
            return None
        return KaggleRef(owner=parts[1], slug=parts[2])
    match = _REF.match(text)
    if match is None or not (_is_slug(match["owner"]) and _is_slug(match["slug"])):
        return None
    return KaggleRef(owner=match["owner"], slug=match["slug"], file=match["file"])


def kaggle_download(ref: str, folder: Path) -> None:
    """Download and unzip a Kaggle dataset with the official API.

    The API is imported here, not at module level, because importing `kaggle`
    authenticates straight away and fails without a token, even for local CSVs.

    Args:
        ref: `owner/dataset`.
        folder: Where the files go.

    Raises:
        DatasetError: `configuration` if there's no token, `input` if the download
            fails (unknown dataset, no access, network).
    """
    try:
        api_module: Any = importlib.import_module("kaggle.api.kaggle_api_extended")
        api = api_module.KaggleApi()
        api.authenticate()
    except SystemExit as exc:
        # Kaggle 2.x calls exit(1) when there are no credentials, which would end
        # the whole run with no report. Turn it back into a normal failure.
        raise DatasetError("configuration", _SETUP_HELP) from exc
    except (OSError, ValueError) as exc:
        raise DatasetError("configuration", f"{_SETUP_HELP} Details: {exc}") from exc
    try:
        api.dataset_download_files(ref, path=str(folder), unzip=False, quiet=True)
    except Exception as exc:
        # The client raises its own HTTP and API error types; all mean "couldn't get it".
        raise DatasetError(
            "input",
            f"Couldn't download Kaggle dataset {ref!r}: {exc}. Check the name on "
            "kaggle.com and that you can open it while logged in. If you meant a local "
            "file, check the path.",
        ) from exc
    # Downloaded with unzip=False so the archive is checked before anything is written
    # (ADR 0007). The Kaggle client can't cap the transfer itself.
    archives = sorted(folder.glob("*.zip"))
    if not archives:
        raise DatasetError("input", f"Kaggle download for {ref!r} did not contain a zip archive.")
    for archive_path in archives:
        try:
            compressed_bytes = archive_path.stat().st_size
            if compressed_bytes > MAX_CSV_BYTES:
                raise DatasetError(
                    "input",
                    f"Kaggle archive is {compressed_bytes} bytes; the download cache limit "
                    f"is {MAX_CSV_BYTES} bytes. Use a smaller dataset.",
                )
            with zipfile.ZipFile(archive_path) as archive:
                members = [member for member in archive.infolist() if not member.is_dir()]
                # Check the total uncompressed size before extracting anything, so a small archive
                # that expands to gigabytes is refused up front.
                expanded_bytes = sum(member.file_size for member in members)
                if expanded_bytes > MAX_CSV_BYTES:
                    raise DatasetError(
                        "input",
                        f"Kaggle archive expands to {expanded_bytes} bytes; the extraction "
                        f"limit is {MAX_CSV_BYTES} bytes. Use a smaller dataset.",
                    )
                # Refuse any member whose path would land outside the folder, for example
                # '../../.bashrc' (a zip-slip archive).
                root = folder.resolve()
                for member in members:
                    destination = (folder / Path(member.filename)).resolve()
                    if not destination.is_relative_to(root):
                        raise DatasetError("input", "Kaggle archive contains an unsafe file path.")
                archive.extractall(folder)
        except zipfile.BadZipFile as exc:
            raise DatasetError(
                "input", f"Kaggle download for {ref!r} is not a valid zip file."
            ) from exc
        except (OSError, RuntimeError) as exc:
            raise DatasetError(
                "input", f"Couldn't safely extract Kaggle dataset {ref!r}: {exc}"
            ) from exc
        archive_path.unlink(missing_ok=True)


def _csvs(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() == ".csv")


def _pick(ref: KaggleRef, csvs: list[Path], folder: Path) -> Path:
    names = [p.relative_to(folder).as_posix() for p in csvs]
    if not csvs:
        raise DatasetError("input", f"Kaggle dataset {ref.ref!r} has no CSV files.")
    if ref.file is not None:
        matches = [(p, n) for p, n in zip(csvs, names, strict=True) if ref.file in (n, p.name)]
        if not matches:
            raise DatasetError(
                "input", f"{ref.file!r} isn't in Kaggle dataset {ref.ref!r}. CSVs: {names}"
            )
        if len(matches) > 1:
            paths = [n for _, n in matches]
            raise ChooseFileError(
                f"{ref.file!r} is in more than one folder of {ref.ref!r}: {paths}. "
                f"Pick one with --dataset {ref.ref}/<folder/file.csv>."
            )
        return matches[0][0]
    if len(csvs) > 1:
        raise ChooseFileError(
            f"Kaggle dataset {ref.ref!r} has {len(csvs)} CSVs: {names}. "
            f"Pick one with --dataset {ref.ref}/<file.csv>."
        )
    return csvs[0]


def resolve(dataset: str, cache: Path, downloader: Downloader = kaggle_download) -> ResolvedDataset:
    """Turn `--dataset` into a local CSV, downloading from Kaggle if needed.

    A local path wins over a Kaggle ref, so `data/cars.csv` is never sent to Kaggle.

    Args:
        dataset: What the user passed.
        cache: Folder for Kaggle downloads.
        downloader: Injected so tests don't touch the network.

    Returns:
        The CSV and where it came from.

    Raises:
        DatasetError: For a missing file, a non-CSV, or a failed download.
        ChooseFileError: When a Kaggle dataset has several CSVs and none was named.
    """
    path = Path(dataset)
    if path.exists():
        if path.is_dir() or path.suffix.lower() != ".csv":
            raise DatasetError("input", f"Dataset {dataset!r} must be a .csv file.")
        return ResolvedDataset(path=path, source="local")

    ref = parse_kaggle_ref(dataset)
    # "data/cars.csv" also looks like owner/dataset; a .csv name means a missing file.
    if ref is not None and ref.file is None and ref.slug.lower().endswith(".csv"):
        ref = None
    if ref is None:
        raise DatasetError(
            "input",
            f"Dataset {dataset!r} is not a local file or a Kaggle ref (owner/dataset). "
            "If it's a local file, check the path.",
        )
    folder = cache / ref.owner / ref.slug
    # The folder gets deleted below if it's incomplete, so it must be inside the cache.
    if not folder.resolve().is_relative_to(cache.resolve()) or folder.resolve() == cache.resolve():
        raise DatasetError("input", f"Dataset {dataset!r} doesn't name a Kaggle dataset.")
    downloaded = False
    if not (folder / COMPLETE_MARKER).exists():
        # Missing or interrupted: start clean so a partial download is never reused.
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        downloader(ref.ref, folder)
        (folder / COMPLETE_MARKER).write_text("", encoding="utf-8")
        downloaded = True
    csvs = _csvs(folder)
    chosen = _pick(ref, csvs, folder)
    return ResolvedDataset(
        path=chosen,
        source="kaggle",
        kaggle_ref=ref.ref,
        downloaded=downloaded,
        files=tuple(p.relative_to(folder).as_posix() for p in csvs),
    )

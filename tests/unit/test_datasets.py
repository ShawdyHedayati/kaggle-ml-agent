"""Tests for --dataset resolution and Kaggle downloads (Area E). No network: the
downloader is a fake that writes CSVs."""

import types
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from kaggle_ml_agent import datasets
from kaggle_ml_agent.datasets import KaggleRef, parse_kaggle_ref, resolve


def _fake_downloader(files, calls=None):
    """A downloader that writes the given {name: DataFrame} into the folder."""

    def download(ref, folder):
        if calls is not None:
            calls.append(ref)
        for name, df in files.items():
            path = folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(path, index=False)

    return download


CARS = pd.DataFrame({"price": [1, 2, 3], "year": [2001, 2002, 2003]})


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("owner/cars", KaggleRef("owner", "cars")),
        ("owner/cars/train.csv", KaggleRef("owner", "cars", "train.csv")),
        ("https://www.kaggle.com/datasets/owner/cars", KaggleRef("owner", "cars")),
        ("https://www.kaggle.com/datasets/owner/cars/data", KaggleRef("owner", "cars")),
        ("https://example.com/datasets/owner/cars", None),
        ("https://www.kaggle.com/competitions/titanic", None),
        ("just-a-name", None),
        ("C:\\data\\cars.csv", None),
    ],
)
def test_parse_kaggle_ref(text, expected):
    assert parse_kaggle_ref(text) == expected


def test_local_csv_is_used_as_is(cars_csv, tmp_path):
    resolved = resolve(str(cars_csv), tmp_path, _fake_downloader({}))

    assert (resolved.path, resolved.source) == (cars_csv, "local")


def test_missing_local_csv_is_not_sent_to_kaggle(tmp_path):
    calls = []
    with pytest.raises(datasets.DatasetError, match="not a local file") as exc:
        resolve("data/cars.csv", tmp_path, _fake_downloader({}, calls))

    assert exc.value.kind == "input"
    assert calls == []


def test_kaggle_ref_downloads_once_then_reuses_the_cache(tmp_path):
    calls = []
    download = _fake_downloader({"cars.csv": CARS}, calls)

    first = resolve("owner/cars", tmp_path, download)
    second = resolve("owner/cars", tmp_path, download)

    assert calls == ["owner/cars"]
    assert first.path == tmp_path / "owner" / "cars" / "cars.csv"
    assert (first.source, first.kaggle_ref, first.downloaded) == ("kaggle", "owner/cars", True)
    assert not second.downloaded


def test_several_csvs_ask_the_user_to_pick(tmp_path):
    download = _fake_downloader({"train.csv": CARS, "test.csv": CARS})

    with pytest.raises(datasets.ChooseFileError, match=r"owner/cars/<file\.csv>"):
        resolve("owner/cars", tmp_path, download)

    picked = resolve("owner/cars/train.csv", tmp_path, download)
    assert picked.path.name == "train.csv"
    assert picked.files == ("test.csv", "train.csv")


def test_csv_in_a_subfolder_can_be_picked_by_name(tmp_path):
    download = _fake_downloader({"v2/cars.csv": CARS, "readme.csv": CARS})

    assert resolve("owner/cars/cars.csv", tmp_path, download).path.name == "cars.csv"


def test_unknown_file_and_no_csv_are_input_errors(tmp_path):
    with pytest.raises(datasets.DatasetError, match="isn't in Kaggle dataset"):
        resolve("owner/cars/nope.csv", tmp_path, _fake_downloader({"cars.csv": CARS}))

    def no_csv(ref, folder):
        (folder / "notes.txt").write_text("hi", encoding="utf-8")

    with pytest.raises(datasets.DatasetError, match="no CSV files"):
        resolve("owner/empty", tmp_path, no_csv)


def test_download_failures_keep_their_failure_class(tmp_path):
    def no_token(ref, folder):
        raise datasets.DatasetError("configuration", "Kaggle isn't set up.")

    with pytest.raises(datasets.DatasetError) as exc:
        resolve("owner/cars", tmp_path, no_token)

    assert exc.value.kind == "configuration"


def test_kaggle_exiting_without_credentials_is_a_configuration_error(tmp_path, monkeypatch):
    """Kaggle 2.x calls exit(1) with no credentials; that must not end the run (#45 review)."""

    def exits(name):
        raise SystemExit(1)

    monkeypatch.setattr(datasets.importlib, "import_module", exits)

    with pytest.raises(datasets.DatasetError, match="kaggle auth login") as exc:
        datasets.kaggle_download("owner/cars", tmp_path)

    assert exc.value.kind == "configuration"


def test_kaggle_archive_expansion_limit_is_checked_before_extract(tmp_path, monkeypatch):
    monkeypatch.setattr(datasets, "MAX_CSV_BYTES", 1_000)

    class FakeApi:
        def authenticate(self):
            return None

        def dataset_download_files(self, ref, path, unzip, quiet):
            assert (ref, unzip, quiet) == ("owner/cars", False, True)
            with zipfile.ZipFile(
                Path(path) / "cars.zip", "w", compression=zipfile.ZIP_DEFLATED
            ) as archive:
                archive.writestr("cars.csv", "x" * 10_000)

    monkeypatch.setattr(
        datasets.importlib,
        "import_module",
        lambda name: types.SimpleNamespace(KaggleApi=FakeApi),
    )
    with pytest.raises(datasets.DatasetError, match="extraction limit") as exc:
        datasets.kaggle_download("owner/cars", tmp_path)

    assert exc.value.kind == "input"
    assert not (tmp_path / "cars.csv").exists()


def test_interrupted_download_is_downloaded_again(tmp_path):
    partial = tmp_path / "owner" / "cars"
    partial.mkdir(parents=True)
    CARS.to_csv(partial / "half.csv", index=False)  # no .complete marker
    calls = []

    resolved = resolve("owner/cars", tmp_path, _fake_downloader({"cars.csv": CARS}, calls))

    assert calls == ["owner/cars"]
    assert resolved.files == ("cars.csv",)
    assert (partial / datasets.COMPLETE_MARKER).exists()


@pytest.mark.parametrize(
    "text", ["owner/..", "../cars", "./cars", "https://notkaggle.com/datasets/o/c"]
)
def test_dot_paths_and_lookalike_hosts_are_not_kaggle_refs(text):
    assert parse_kaggle_ref(text) is None


def test_csv_can_be_picked_by_its_path_inside_the_dataset(tmp_path):
    download = _fake_downloader({"v1/cars.csv": CARS, "v2/cars.csv": CARS})

    with pytest.raises(datasets.ChooseFileError, match="more than one folder"):
        resolve("owner/cars/cars.csv", tmp_path, download)

    assert resolve("owner/cars/v2/cars.csv", tmp_path, download).path.parent.name == "v2"


@pytest.mark.parametrize(
    "url",
    [
        "https://www.kaggle.com/datasets/../..",
        "https://www.kaggle.com/datasets/x/..",
        "https://www.kaggle.com/datasets/./x",
    ],
)
def test_dot_segments_in_a_url_are_not_a_ref(url):
    assert parse_kaggle_ref(url) is None


def test_resolve_never_deletes_outside_the_cache(tmp_path):
    cache = tmp_path / "cache"
    keep = tmp_path / "keep.txt"
    keep.write_text("x")

    def never_called(ref, folder):
        raise AssertionError("downloader should not run")

    with pytest.raises(datasets.DatasetError):
        resolve("https://www.kaggle.com/datasets/../..", cache, downloader=never_called)

    assert keep.exists()

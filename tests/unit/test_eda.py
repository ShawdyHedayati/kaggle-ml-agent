import pandas as pd
import pytest

from kaggle_ml_agent.ml_tools import registry
from kaggle_ml_agent.ml_tools.eda import coerce_numeric_columns, load_csv, profile_dataset


def test_tools_are_registered():
    assert {"load_csv", "coerce_numeric_columns", "profile_dataset"} <= set(registry.list_tools())


def test_load_csv_strips_bom_and_leading_spaces(tmp_path):
    path = tmp_path / "bom.csv"
    path.write_bytes("﻿Make,Model,Avg_Cost\nMercedes, Gt 63 S,$161000\n".encode())

    df = load_csv(path)

    assert list(df.columns) == ["Make", "Model", "Avg_Cost"]
    assert df.loc[0, "Model"] == "Gt 63 S"


def test_load_csv_rejects_duplicate_header(tmp_path):
    path = tmp_path / "dup.csv"
    path.write_text("a,b,a\n1,2,3\n")

    with pytest.raises(ValueError, match=r"Duplicate column names.*\['a'\]"):
        load_csv(path)


def test_coerce_numeric_columns_parses_currency_and_counts_failures():
    df = pd.DataFrame({"cost": ["$1,000", "$2500", "call us", None]})

    out, [report] = coerce_numeric_columns(df, ["cost"])

    assert out["cost"].tolist()[:2] == [1000.0, 2500.0]
    assert out["cost"].isna().sum() == 2
    assert (report.n_converted, report.n_failed, report.failed_examples) == (2, 1, ["call us"])
    assert df["cost"].tolist()[0] == "$1,000"  # input left alone


def test_coerce_numeric_columns_unknown_column():
    with pytest.raises(ValueError, match="unknown columns"):
        coerce_numeric_columns(pd.DataFrame({"a": [1]}), ["b"])


def test_profile_fixture_columns_and_roles(cars_csv):
    profile = profile_dataset(load_csv(cars_csv), target="price")

    assert (profile.n_rows, profile.n_columns) == (60, 6)
    assert profile.numeric_columns == ["year", "mileage", "engine_size"]
    assert profile.categorical_columns == ["make", "fuel"]
    assert profile.has_missing_values  # mileage has gaps
    assert profile.target is not None and profile.target.kind == "numeric"


def test_profile_flags_identifier_constant_and_numeric_text():
    n = 30
    df = pd.DataFrame(
        {
            "row_id": range(1, n + 1),
            "name": [f"car {i}" for i in range(n)],
            "same": ["x"] * n,
            "price": [f"${1000 + i * 10}" for i in range(n)],
            "hp": [100 + (i % 7) for i in range(n)],
        }
    )

    profile = profile_dataset(df, target="price")

    assert profile.identifier_columns == ["row_id", "name"]
    assert profile.constant_columns == ["same"]
    assert profile.numeric_like_text_columns == ["price"]
    assert set(profile.excluded_columns) == {"row_id", "name", "same"}
    assert profile.numeric_columns == ["hp"]
    assert profile.target is not None and profile.target.is_numeric_like_text
    assert any("coerce_numeric_columns" in r for r in profile.recommendations)


def test_profile_reports_duplicates_and_missing():
    df = pd.DataFrame({"a": [1, 1, None], "b": ["x", "x", "y"]})
    df = pd.concat([df, df.rename(columns={"b": "a"})["a"]], axis=1)  # second column named "a"

    profile = profile_dataset(df)

    assert profile.duplicate_column_names == ["a"]
    assert profile.n_duplicate_rows == 1
    assert profile.excluded_columns["a"] == "duplicate column name"
    assert any("missing 1 values" in o for o in profile.observations)


def test_profile_class_balance_and_stratify_recommendation():
    df = pd.DataFrame({"x": range(20), "y": ["yes"] * 3 + ["no"] * 17})

    profile = profile_dataset(df, target="y")

    assert profile.target is not None
    assert profile.target.class_fractions == {"no": 0.85, "yes": 0.15}
    assert profile.minority_class_fraction == 0.15
    assert profile.n_classes == 2
    assert any("under 20%; stratify" in r for r in profile.recommendations)


def test_profile_imbalance_line_scales_with_classes():
    # Four classes: the line is 20% * 2 / 4 = 10%, so a 15% minority is not imbalanced.
    df = pd.DataFrame({"x": range(20), "y": ["a"] * 3 + ["b"] * 5 + ["c"] * 6 + ["d"] * 6})

    profile = profile_dataset(df, target="y")

    assert profile.n_classes == 4
    assert profile.minority_class_fraction == 0.15
    assert not any("stratify" in r for r in profile.recommendations)


def test_profile_skewed_target_recommends_log():
    df = pd.DataFrame({"x": range(50), "y": [10] * 45 + [1000, 2000, 5000, 10_000, 90_000]})

    profile = profile_dataset(df, target="y")

    assert any("log1p" in r for r in profile.recommendations)
    assert profile.observations == profile_dataset(df, target="y").observations  # deterministic


@pytest.mark.parametrize(
    ("df", "target", "message"),
    [
        (pd.DataFrame(), None, "no columns"),
        (pd.DataFrame({"a": [1]}), "price", "not found"),
    ],
)
def test_profile_invalid_input(df, target, message):
    with pytest.raises(ValueError, match=message):
        profile_dataset(df, target=target)


def test_coerce_reads_units_and_ranges():
    df = pd.DataFrame(
        {
            "hp": ["963 hp", "70-85 hp", "630 HP"],
            "price": ["$20,000 - $25,000", "$161,000", "$1,100,000"],
            "speed": ["340 km/h", "250 km/h", "165 km/h"],
        }
    )

    out, reports = coerce_numeric_columns(df, ["hp", "price", "speed"])

    assert out["hp"].tolist() == [963.0, 77.5, 630.0]
    assert out["price"].tolist() == [22500.0, 161000.0, 1100000.0]
    by_column = {r.column: r for r in reports}
    assert (by_column["hp"].unit, by_column["hp"].n_ranges) == ("hp", 1)
    assert by_column["speed"].unit == "km/h"
    assert by_column["price"].unit is None


def test_coerce_keeps_one_unit_per_column():
    # An EV's battery in kWh is not a 100 cc engine.
    df = pd.DataFrame({"engine": ["3990 cc", "1,200 cc", "100 kWh"]})

    out, [report] = coerce_numeric_columns(df, ["engine"])

    assert out["engine"].tolist()[:2] == [3990.0, 1200.0]
    assert out["engine"].isna().sum() == 1
    assert (report.unit, report.n_failed, report.failed_examples) == ("cc", 1, ["100 kWh"])


def test_coerce_applies_development_fitted_unit_to_held_out_rows():
    df = pd.DataFrame({"power": ["100 hp", "200 hp", "300 km/h"]})

    out, [report] = coerce_numeric_columns(df, ["power"], units={"power": "hp"})

    assert out["power"].iloc[:2].tolist() == [100.0, 200.0]
    assert pd.isna(out["power"].iloc[2])
    assert report.n_failed == 1


def test_profile_flags_numbers_with_units_but_not_codes():
    n = 30
    df = pd.DataFrame(
        {
            "hp": [f"{100 + 7 * (i % 11)} hp" for i in range(n)],
            "engine": ["V8", "V6", "I4"] * 10,
            "code": [f"{i}{'abcdefghij'[i % 10]}" for i in range(n)],
        }
    )

    profile = profile_dataset(df)

    assert profile.numeric_like_text_columns == ["hp"]


def test_dates_and_codes_with_dashes_stay_text():
    """#45 review: 2020-01 is a month, not a range."""
    n = 30
    df = pd.DataFrame(
        {
            "month": [f"20{20 + i % 5}-0{1 + i % 9}" for i in range(n)],
            "part": [f"{100 + i}-{400 + i}" for i in range(n)],
        }
    )

    profile = profile_dataset(df)

    assert profile.numeric_like_text_columns == []


def test_coerce_reads_money_suffixes_and_negatives():
    df = pd.DataFrame({"price": ["$900k", "$1.2M", "$850k", "-$500", "$1,000"]})

    out, [report] = coerce_numeric_columns(df, ["price"])

    assert out["price"].tolist() == [900_000.0, 1_200_000.0, 850_000.0, -500.0, 1000.0]
    assert report.n_failed == 0


def test_numbers_separated_by_a_space_do_not_parse():
    out, [report] = coerce_numeric_columns(pd.DataFrame({"x": ["12 34", "56"]}), ["x"])

    assert out["x"].isna().tolist() == [True, False]
    assert report.failed_examples == ["12 34"]

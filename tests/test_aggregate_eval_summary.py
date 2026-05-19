import numpy as np
import pandas as pd
import pytest

from aggregate_eval_summary import (
    attach_language,
    build_ascii_table,
    build_two_level_table,
    extract_language_maps,
    format_float,
    mean_by_group,
    mean_overall,
    merge_metric_maps,
    normalize_language,
    ordered_names,
    resolve_metric_csv,
    to_metric_map,
)


class TestFormatFloat:
    def test_normal(self):
        assert format_float(1.5) == "1.500000"

    def test_int(self):
        assert format_float(2) == "2.000000"

    def test_none_returns_nan_string(self):
        assert format_float(None) == "nan"

    def test_nan_returns_nan_string(self):
        assert format_float(float("nan")) == "nan"

    def test_pandas_na_returns_nan_string(self):
        assert format_float(pd.NA) == "nan"

    def test_negative(self):
        assert format_float(-0.5) == "-0.500000"


class TestBuildAsciiTable:
    def test_basic_shape(self):
        lines = build_ascii_table(["a", "b"], [["1", "2"], ["3", "4"]])
        # separator, header, separator, row, row, separator
        assert len(lines) == 6
        assert lines[0] == lines[2] == lines[-1]

    def test_widths_grow_for_longer_cells(self):
        lines = build_ascii_table(["a"], [["hello"]])
        assert "hello" in lines[3]
        assert all(len(line) == len(lines[0]) for line in lines)

    def test_empty_rows(self):
        # No data rows still emits separator/header/separator/closing-separator
        lines = build_ascii_table(["a", "b"], [])
        assert lines[0] == lines[2] == lines[-1]
        assert "a" in lines[1] and "b" in lines[1]


class TestNormalizeLanguage:
    @pytest.mark.parametrize(
        "raw, expected",
        [
            ("zh", "chs"),
            ("ZH", "chs"),
            ("zho", "chs"),
            ("chs", "chs"),
            ("cn", "chs"),
            ("Chinese", "chs"),
            ("mandarin", "chs"),
            ("en", "en"),
            ("EN", "en"),
            ("eng", "en"),
            ("English", "en"),
        ],
    )
    def test_known_languages(self, raw, expected):
        assert normalize_language(raw) == expected

    def test_unknown_passthrough_lowercased(self):
        assert normalize_language("FR") == "fr"

    def test_none_empty(self):
        assert normalize_language(None) == ""
        assert normalize_language("") == ""

    def test_nan(self):
        assert normalize_language(float("nan")) == ""
        assert normalize_language(pd.NA) == ""

    def test_strip_whitespace(self):
        assert normalize_language("  en  ") == "en"


class TestOrderedNames:
    def test_preferred_order_respected(self):
        result = ordered_names(["B", "A", "C"], preferred=["A", "B", "C"])
        assert result == ["A", "B", "C"]

    def test_extras_sorted_at_end(self):
        result = ordered_names(["X", "A", "Z"], preferred=["A"])
        assert result == ["A", "X", "Z"]

    def test_empty_strings_filtered(self):
        result = ordered_names(["", "A", "B"], preferred=["A"])
        assert result == ["A", "B"]

    def test_preferred_missing_from_clean_skipped(self):
        result = ordered_names(["A"], preferred=["A", "B"])
        assert result == ["A"]

    def test_no_duplicates(self):
        result = ordered_names(["A", "A", "B"], preferred=["A"])
        assert result == ["A", "B"]


class TestMeanByGroup:
    def test_basic(self):
        df = pd.DataFrame(
            [
                {"group": "x", "m": 1.0},
                {"group": "x", "m": 3.0},
                {"group": "y", "m": 5.0},
            ]
        )
        out = mean_by_group(df, "group", ["m"])
        out = out.set_index("group")
        assert out.loc["x", "m"] == 2.0
        assert out.loc["y", "m"] == 5.0

    def test_empty_returns_empty_with_columns(self):
        out = mean_by_group(pd.DataFrame(), "group", ["m"])
        assert list(out.columns) == ["group", "m"]
        assert out.empty

    def test_multiple_metrics(self):
        df = pd.DataFrame(
            [
                {"group": "x", "a": 1.0, "b": 10.0},
                {"group": "x", "a": 3.0, "b": 20.0},
            ]
        )
        out = mean_by_group(df, "group", ["a", "b"]).set_index("group")
        assert out.loc["x", "a"] == 2.0
        assert out.loc["x", "b"] == 15.0


class TestMeanOverall:
    def test_basic(self):
        df = pd.DataFrame([{"m": 1.0}, {"m": 3.0}])
        out = mean_overall(df, ["m"])
        assert out.iloc[0]["m"] == 2.0
        assert out.iloc[0]["group"] == "overall"

    def test_empty(self):
        out = mean_overall(pd.DataFrame(), ["m"])
        assert out.empty
        assert list(out.columns) == ["group", "m"]

    def test_custom_row_name_and_key_col(self):
        df = pd.DataFrame([{"m": 4.0}])
        out = mean_overall(df, ["m"], row_name="ALL", key_col="scope")
        assert out.iloc[0]["scope"] == "ALL"


class TestToMetricMap:
    def test_renames_and_indexes(self):
        df = pd.DataFrame([{"dataset": "A", "raw": 1.5}, {"dataset": "B", "raw": 2.5}])
        m = to_metric_map(df, "dataset", {"raw": "renamed"})
        assert m == {"A": {"renamed": 1.5}, "B": {"renamed": 2.5}}

    def test_empty(self):
        assert to_metric_map(pd.DataFrame(), "dataset", {"raw": "renamed"}) == {}

    def test_missing_source_column_yields_none(self):
        df = pd.DataFrame([{"dataset": "A", "raw": 1.0}])
        m = to_metric_map(df, "dataset", {"missing": "out"})
        assert m == {"A": {"out": None}}


class TestMergeMetricMaps:
    def test_merges_disjoint(self):
        a = {"x": {"m1": 1.0}}
        b = {"x": {"m2": 2.0}}
        assert merge_metric_maps(a, b) == {"x": {"m1": 1.0, "m2": 2.0}}

    def test_later_overrides_earlier(self):
        a = {"x": {"m": 1.0}}
        b = {"x": {"m": 9.0}}
        assert merge_metric_maps(a, b) == {"x": {"m": 9.0}}

    def test_separate_keys(self):
        a = {"x": {"m": 1.0}}
        b = {"y": {"m": 2.0}}
        assert merge_metric_maps(a, b) == {"x": {"m": 1.0}, "y": {"m": 2.0}}

    def test_empty(self):
        assert merge_metric_maps() == {}


class TestResolveMetricCsv:
    def test_finds_in_subdir(self, tmp_path):
        subdir = tmp_path / "eval_metrics"
        subdir.mkdir()
        target = subdir / "foo.csv"
        target.write_text("a,b\n1,2\n")
        result = resolve_metric_csv(tmp_path, "eval_metrics", "foo.csv")
        assert result == target

    def test_fallback_to_flat(self, tmp_path):
        target = tmp_path / "foo.csv"
        target.write_text("a,b\n1,2\n")
        result = resolve_metric_csv(tmp_path, "eval_metrics", "foo.csv")
        assert result == target

    def test_subdir_preferred_over_flat(self, tmp_path):
        flat = tmp_path / "foo.csv"
        flat.write_text("flat\n")
        subdir = tmp_path / "eval_metrics"
        subdir.mkdir()
        nested = subdir / "foo.csv"
        nested.write_text("nested\n")
        assert resolve_metric_csv(tmp_path, "eval_metrics", "foo.csv") == nested

    def test_missing_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="Required CSV not found"):
            resolve_metric_csv(tmp_path, "eval_metrics", "foo.csv")

    def test_dot_subdir_skips_subdir_candidate(self, tmp_path):
        target = tmp_path / "foo.csv"
        target.write_text("a\n1\n")
        assert resolve_metric_csv(tmp_path, ".", "foo.csv") == target


class TestExtractLanguageMaps:
    def test_from_timing_only(self):
        timing = pd.DataFrame(
            [
                {"utterance": "u1", "dataset": "AMI", "language": "en"},
                {"utterance": "u2", "dataset": "AISHELL-4", "language": "zh"},
            ]
        )
        utt_map, ds_map = extract_language_maps(timing, pd.DataFrame())
        assert utt_map == {"u1": "en", "u2": "chs"}
        assert ds_map == {"AMI": "en", "AISHELL-4": "chs"}

    def test_timing_takes_precedence_over_ter(self):
        timing = pd.DataFrame([{"utterance": "u1", "dataset": "X", "language": "en"}])
        ter = pd.DataFrame(
            [{"mixture_utterance": "u1", "source": "X", "language": "zh"}]
        )
        utt_map, ds_map = extract_language_maps(timing, ter)
        # setdefault → timing wins
        assert utt_map["u1"] == "en"
        assert ds_map["X"] == "en"

    def test_falls_back_to_ter_for_new_utterances(self):
        timing = pd.DataFrame([{"utterance": "u1", "dataset": "X", "language": "en"}])
        ter = pd.DataFrame(
            [{"mixture_utterance": "u2", "source": "Y", "language": "zh"}]
        )
        utt_map, ds_map = extract_language_maps(timing, ter)
        assert utt_map == {"u1": "en", "u2": "chs"}
        assert ds_map == {"X": "en", "Y": "chs"}

    def test_drops_rows_with_missing_utterance(self):
        timing = pd.DataFrame(
            [{"utterance": None, "dataset": "X", "language": "en"}]
        )
        utt_map, ds_map = extract_language_maps(timing, pd.DataFrame())
        assert utt_map == {}

    def test_handles_empty_inputs(self):
        utt_map, ds_map = extract_language_maps(pd.DataFrame(), pd.DataFrame())
        assert utt_map == {}
        assert ds_map == {}


class TestAttachLanguage:
    def test_fills_from_utterance_map(self):
        df = pd.DataFrame([{"utterance": "u1", "dataset": "X"}])
        out = attach_language(
            df,
            utterance_col="utterance",
            dataset_col="dataset",
            utterance_to_lang={"u1": "en"},
            dataset_to_lang={},
        )
        assert out.iloc[0]["language"] == "en"

    def test_falls_back_to_dataset_map(self):
        df = pd.DataFrame([{"utterance": "u_unknown", "dataset": "AMI"}])
        out = attach_language(
            df,
            utterance_col="utterance",
            dataset_col="dataset",
            utterance_to_lang={},
            dataset_to_lang={"AMI": "en"},
        )
        assert out.iloc[0]["language"] == "en"

    def test_no_mutation_of_input(self):
        df = pd.DataFrame([{"utterance": "u1", "dataset": "X"}])
        attach_language(df, "utterance", "dataset", {"u1": "en"}, {})
        assert "language" not in df.columns

    def test_normalizes_language_values(self):
        df = pd.DataFrame([{"utterance": "u1", "dataset": "X"}])
        out = attach_language(
            df,
            utterance_col="utterance",
            dataset_col="dataset",
            utterance_to_lang={"u1": "Mandarin"},
            dataset_to_lang={},
        )
        assert out.iloc[0]["language"] == "chs"

    def test_unknown_yields_empty_string(self):
        df = pd.DataFrame([{"utterance": "u_unknown", "dataset": "X_unknown"}])
        out = attach_language(df, "utterance", "dataset", {}, {})
        assert out.iloc[0]["language"] == ""


class TestBuildTwoLevelTable:
    def test_renders_metrics_and_samples(self):
        values = {"AMI": {"ter": 0.25, "f1": 0.9}}
        lines = build_two_level_table(
            index_name="dataset",
            row_names=["AMI"],
            grouped_columns=[("TER", "v", "ter"), ("RATIO", "f1", "f1")],
            values=values,
            samples={"AMI": 42},
        )
        joined = "\n".join(lines)
        assert "AMI" in joined
        assert "42" in joined
        assert "0.250000" in joined
        assert "0.900000" in joined

    def test_missing_value_shows_nan(self):
        lines = build_two_level_table(
            index_name="dataset",
            row_names=["NotThere"],
            grouped_columns=[("G", "s", "metric")],
            values={},
            samples=None,
        )
        joined = "\n".join(lines)
        assert "NotThere" in joined
        assert "nan" in joined

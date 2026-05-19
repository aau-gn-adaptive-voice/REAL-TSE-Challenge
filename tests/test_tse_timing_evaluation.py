import json
import math

import numpy as np
import pytest

from tse_timing_evaluation import (
    EPS,
    apply_collar_to_segments,
    build_meta_mapping,
    clip_intervals,
    compute_frame_metrics,
    find_overlap_record,
    load_label_segments,
    load_vad_predictions,
    merge_intervals,
    parse_mixture_utterance,
    parse_segments,
    safe_divide,
    safe_float,
    segments_to_mask,
    summarize_micro,
)
import pandas as pd


class TestParseMixtureUtterance:
    def test_integer_times(self):
        session, start, end = parse_mixture_utterance("S001_mixture_10_20")
        assert session == "S001"
        assert start == 10.0
        assert end == 20.0

    def test_float_times(self):
        session, start, end = parse_mixture_utterance("S001_mixture_12.5_34.75")
        assert session == "S001"
        assert start == 12.5
        assert end == 34.75

    def test_session_id_with_underscores(self):
        session, start, end = parse_mixture_utterance("foo_bar_baz_mixture_1.0_2.0")
        assert session == "foo_bar_baz"
        assert start == 1.0
        assert end == 2.0

    def test_session_id_with_mixture_in_name(self):
        # The greedy ".+" should consume everything up to the LAST "_mixture_"
        session, start, end = parse_mixture_utterance(
            "session_mixture_part_mixture_5.0_10.0"
        )
        assert session == "session_mixture_part"
        assert start == 5.0
        assert end == 10.0

    @pytest.mark.parametrize(
        "bad_input",
        [
            "",
            "no_mixture_here",
            "session_mixture_abc_def",
            "session_mixture_1.0",
            "session_mixture__1.0_2.0",
            "session_mixture_1.0_2.0_extra",
            "session_mixture_-1.0_2.0",  # negative not allowed by regex
        ],
    )
    def test_invalid_raises(self, bad_input):
        with pytest.raises(ValueError, match="Invalid mixture_utterance format"):
            parse_mixture_utterance(bad_input)


class TestSafeFloat:
    @pytest.mark.parametrize(
        "value, expected",
        [
            (1, 1.0),
            (1.5, 1.5),
            ("2.5", 2.5),
            ("0", 0.0),
            (True, 1.0),
        ],
    )
    def test_valid(self, value, expected):
        assert safe_float(value) == expected

    @pytest.mark.parametrize("value", [None, "abc", "", [1, 2], {"a": 1}])
    def test_invalid_returns_nan(self, value):
        assert math.isnan(safe_float(value))


class TestMergeIntervals:
    def test_empty(self):
        assert merge_intervals([]) == []

    def test_single(self):
        assert merge_intervals([(0.0, 1.0)]) == [(0.0, 1.0)]

    def test_non_overlapping(self):
        assert merge_intervals([(0.0, 1.0), (2.0, 3.0)]) == [(0.0, 1.0), (2.0, 3.0)]

    def test_touching_merges(self):
        # cur_start <= prev_end means equal endpoints merge
        assert merge_intervals([(0.0, 1.0), (1.0, 2.0)]) == [(0.0, 2.0)]

    def test_overlapping(self):
        assert merge_intervals([(0.0, 2.0), (1.0, 3.0)]) == [(0.0, 3.0)]

    def test_fully_contained(self):
        assert merge_intervals([(0.0, 5.0), (1.0, 2.0)]) == [(0.0, 5.0)]

    def test_unsorted_input(self):
        assert merge_intervals([(3.0, 4.0), (0.0, 1.0), (2.0, 5.0)]) == [
            (0.0, 1.0),
            (2.0, 5.0),
        ]


class TestClipIntervals:
    def test_within_bounds(self):
        assert clip_intervals([(1.0, 2.0)], 0.0, 5.0) == [(1.0, 2.0)]

    def test_clipped_left(self):
        assert clip_intervals([(-1.0, 2.0)], 0.0, 5.0) == [(0.0, 2.0)]

    def test_clipped_right(self):
        assert clip_intervals([(3.0, 10.0)], 0.0, 5.0) == [(3.0, 5.0)]

    def test_entirely_outside_left(self):
        assert clip_intervals([(-5.0, -1.0)], 0.0, 5.0) == []

    def test_entirely_outside_right(self):
        assert clip_intervals([(6.0, 10.0)], 0.0, 5.0) == []

    def test_zero_width_after_clip_dropped(self):
        # Segment ends exactly at clip start → zero width → dropped
        assert clip_intervals([(-1.0, 0.0)], 0.0, 5.0) == []


class TestApplyCollar:
    def test_expansion(self):
        result = apply_collar_to_segments([(2.0, 4.0)], collar=0.5, duration=10.0)
        assert result == [(1.5, 4.5)]

    def test_clamped_at_zero(self):
        result = apply_collar_to_segments([(0.1, 1.0)], collar=0.5, duration=10.0)
        assert result == [(0.0, 1.5)]

    def test_clamped_at_duration(self):
        result = apply_collar_to_segments([(8.0, 9.8)], collar=0.5, duration=10.0)
        assert result == [(7.5, 10.0)]

    def test_collar_zero_is_noop(self):
        assert apply_collar_to_segments([(2.0, 4.0)], collar=0.0, duration=10.0) == [
            (2.0, 4.0)
        ]

    def test_expansion_merges_overlapping(self):
        result = apply_collar_to_segments(
            [(0.0, 1.0), (1.5, 2.0)], collar=0.5, duration=10.0
        )
        assert result == [(0.0, 2.5)]


class TestSegmentsToMask:
    def test_zero_duration(self):
        mask = segments_to_mask([(0.0, 1.0)], duration=0.0, frame_shift=0.01)
        assert mask.shape == (0,)

    def test_empty_intervals(self):
        mask = segments_to_mask([], duration=1.0, frame_shift=0.1)
        assert mask.shape == (10,)
        assert not mask.any()

    def test_full_coverage(self):
        mask = segments_to_mask([(0.0, 1.0)], duration=1.0, frame_shift=0.1)
        assert mask.shape == (10,)
        assert mask.all()

    def test_partial_coverage(self):
        mask = segments_to_mask([(0.0, 0.5)], duration=1.0, frame_shift=0.1)
        assert mask[:5].all()
        assert not mask[5:].any()

    def test_segment_beyond_duration_clamped(self):
        mask = segments_to_mask([(0.5, 10.0)], duration=1.0, frame_shift=0.1)
        assert not mask[:5].any()
        assert mask[5:].all()

    def test_negative_start_clamped(self):
        mask = segments_to_mask([(-1.0, 0.5)], duration=1.0, frame_shift=0.1)
        assert mask[:5].all()
        assert not mask[5:].any()

    def test_zero_width_segment_skipped(self):
        mask = segments_to_mask([(0.5, 0.5)], duration=1.0, frame_shift=0.1)
        assert not mask.any()


class TestSafeDivide:
    def test_normal(self):
        assert safe_divide(4.0, 2.0) == 2.0

    def test_zero_denominator(self):
        assert safe_divide(1.0, 0.0) == 0.0

    def test_below_eps(self):
        assert safe_divide(1.0, EPS / 10) == 0.0

    def test_zero_numerator(self):
        assert safe_divide(0.0, 5.0) == 0.0


class TestComputeFrameMetrics:
    def test_perfect_match(self):
        m = compute_frame_metrics(
            pred_segments=[(0.0, 1.0)],
            gt_segments=[(0.0, 1.0)],
            duration=1.0,
            frame_shift=0.1,
        )
        assert m["precision"] == pytest.approx(1.0)
        assert m["recall"] == pytest.approx(1.0)
        assert m["f1"] == pytest.approx(1.0)
        assert m["fp_dur"] == pytest.approx(0.0)
        assert m["fn_dur"] == pytest.approx(0.0)

    def test_no_overlap(self):
        m = compute_frame_metrics(
            pred_segments=[(0.0, 0.5)],
            gt_segments=[(0.5, 1.0)],
            duration=1.0,
            frame_shift=0.1,
        )
        assert m["tp_dur"] == pytest.approx(0.0)
        assert m["precision"] == 0.0
        assert m["recall"] == 0.0
        assert m["f1"] == 0.0

    def test_subset_prediction_high_precision_low_recall(self):
        # GT covers full second; pred covers first half only
        m = compute_frame_metrics(
            pred_segments=[(0.0, 0.5)],
            gt_segments=[(0.0, 1.0)],
            duration=1.0,
            frame_shift=0.1,
        )
        assert m["precision"] == pytest.approx(1.0)
        assert m["recall"] == pytest.approx(0.5)
        assert m["f1"] == pytest.approx(2 * 1.0 * 0.5 / (1.0 + 0.5))

    def test_superset_prediction_low_precision_high_recall(self):
        # Pred covers full second; GT covers first half only
        m = compute_frame_metrics(
            pred_segments=[(0.0, 1.0)],
            gt_segments=[(0.0, 0.5)],
            duration=1.0,
            frame_shift=0.1,
        )
        assert m["precision"] == pytest.approx(0.5)
        assert m["recall"] == pytest.approx(1.0)

    def test_empty_predictions(self):
        m = compute_frame_metrics(
            pred_segments=[],
            gt_segments=[(0.0, 1.0)],
            duration=1.0,
            frame_shift=0.1,
        )
        assert m["precision"] == 0.0
        assert m["recall"] == 0.0
        assert m["fn_dur"] == pytest.approx(1.0)

    def test_empty_ground_truth(self):
        m = compute_frame_metrics(
            pred_segments=[(0.0, 1.0)],
            gt_segments=[],
            duration=1.0,
            frame_shift=0.1,
        )
        assert m["precision"] == 0.0
        assert m["recall"] == 0.0
        assert m["fp_dur"] == pytest.approx(1.0)

    def test_duration_keys_match_mask_sums(self):
        m = compute_frame_metrics(
            pred_segments=[(0.0, 0.3)],
            gt_segments=[(0.2, 0.5)],
            duration=1.0,
            frame_shift=0.1,
        )
        # gt_speech_dur should be 0.3s; pred_speech_dur 0.3s
        assert m["gt_speech_dur"] == pytest.approx(0.3)
        assert m["pred_speech_dur"] == pytest.approx(0.3)
        # tp = overlap [0.2, 0.3) = 0.1s
        assert m["tp_dur"] == pytest.approx(0.1)


class TestParseSegments:
    def test_valid_pairs(self):
        assert parse_segments([[0.0, 1.0], [2.0, 3.5]]) == [(0.0, 1.0), (2.0, 3.5)]

    def test_wrong_length_skipped(self):
        assert parse_segments([[0.0], [1.0, 2.0, 3.0]]) == []

    def test_zero_width_skipped(self):
        assert parse_segments([[1.0, 1.0]]) == []

    def test_reversed_skipped(self):
        assert parse_segments([[2.0, 1.0]]) == []

    def test_nan_skipped(self):
        assert parse_segments([[float("nan"), 1.0], [0.0, float("nan")]]) == []

    def test_strings_coerced(self):
        assert parse_segments([["1.0", "2.0"]]) == [(1.0, 2.0)]

    def test_garbage_skipped_via_safe_float(self):
        assert parse_segments([["abc", "def"]]) == []


class TestFindOverlapRecord:
    def _record(self, start, end):
        return {"overlap_info": {"overlap_start_time": start, "overlap_end_time": end}}

    def test_exact_match(self):
        records = [self._record(1.0, 2.0)]
        assert find_overlap_record(records, 1.0, 2.0, tol=0.0) is records[0]

    def test_within_tolerance(self):
        records = [self._record(1.0, 2.0)]
        assert find_overlap_record(records, 1.05, 1.95, tol=0.1) is records[0]

    def test_outside_tolerance(self):
        records = [self._record(1.0, 2.0)]
        assert find_overlap_record(records, 1.5, 2.5, tol=0.1) is None

    def test_picks_first_match(self):
        records = [self._record(1.0, 2.0), self._record(1.0, 2.0)]
        assert find_overlap_record(records, 1.0, 2.0, tol=0.0) is records[0]

    def test_missing_overlap_info_skipped(self):
        records = [{"other": 1}, self._record(1.0, 2.0)]
        assert find_overlap_record(records, 1.0, 2.0, tol=0.0) is records[1]


class TestBuildMetaMapping:
    def test_basic(self):
        df = pd.DataFrame(
            [
                {"mixture_utterance": "u1", "enrolment_speakers_utterance": "e1", "v": 1},
                {"mixture_utterance": "u2", "enrolment_speakers_utterance": "e2", "v": 2},
            ]
        )
        mapping = build_meta_mapping(df)
        assert mapping["u1-e1"]["v"] == 1
        assert mapping["u2-e2"]["v"] == 2

    def test_first_wins_on_duplicate(self):
        df = pd.DataFrame(
            [
                {"mixture_utterance": "u1", "enrolment_speakers_utterance": "e1", "v": 1},
                {"mixture_utterance": "u1", "enrolment_speakers_utterance": "e1", "v": 99},
            ]
        )
        mapping = build_meta_mapping(df)
        assert mapping["u1-e1"]["v"] == 1


class TestLoadJsonl:
    def test_load_vad_predictions(self, tmp_path):
        path = tmp_path / "vad.jsonl"
        path.write_text(
            '{"utterance": "u1", "segments": [[0.0, 1.0]]}\n'
            "\n"
            '{"utterance": "u2", "segments": [[2.0, 3.0]]}\n',
            encoding="utf-8",
        )
        result = load_vad_predictions(path)
        assert set(result.keys()) == {"u1", "u2"}
        assert result["u1"]["segments"] == [[0.0, 1.0]]

    def test_load_label_segments_by_speaker(self, tmp_path):
        path = tmp_path / "labels.jsonl"
        path.write_text(
            json.dumps(
                {
                    "utterance": "u1",
                    "mix_duration": 5.5,
                    "target_speaker": "spkA",
                    "segments_by_speaker": {
                        "spkA": [[0.0, 1.0], [2.0, 3.0]],
                        "spkB": [[1.0, 2.0]],
                    },
                }
            )
            + "\n",
            encoding="utf-8",
        )
        result = load_label_segments(path)
        assert result["u1"]["mix_duration"] == 5.5
        assert result["u1"]["label_segments"] == [(0.0, 1.0), (2.0, 3.0)]

    def test_load_label_segments_legacy(self, tmp_path):
        path = tmp_path / "labels.jsonl"
        path.write_text(
            json.dumps(
                {
                    "utterance": "u1",
                    "mix_duration": 5.5,
                    "label_segments": [[0.5, 1.5]],
                }
            )
            + "\n",
            encoding="utf-8",
        )
        result = load_label_segments(path)
        assert result["u1"]["label_segments"] == [(0.5, 1.5)]

    def test_load_label_segments_missing_target_speaker(self, tmp_path):
        path = tmp_path / "labels.jsonl"
        path.write_text(
            json.dumps(
                {
                    "utterance": "u1",
                    "mix_duration": 5.0,
                    "target_speaker": "spkMissing",
                    "segments_by_speaker": {"spkA": [[0.0, 1.0]]},
                }
            )
            + "\n",
            encoding="utf-8",
        )
        result = load_label_segments(path)
        assert result["u1"]["label_segments"] == []


class TestSummarizeMicro:
    def _df(self):
        return pd.DataFrame(
            [
                {
                    "dataset": "A",
                    "tp_dur": 1.0,
                    "fp_dur": 0.0,
                    "fn_dur": 0.0,
                    "gt_speech_dur": 1.0,
                    "pred_speech_dur": 1.0,
                },
                {
                    "dataset": "A",
                    "tp_dur": 1.0,
                    "fp_dur": 1.0,
                    "fn_dur": 0.0,
                    "gt_speech_dur": 1.0,
                    "pred_speech_dur": 2.0,
                },
                {
                    "dataset": "B",
                    "tp_dur": 0.0,
                    "fp_dur": 0.0,
                    "fn_dur": 2.0,
                    "gt_speech_dur": 2.0,
                    "pred_speech_dur": 0.0,
                },
            ]
        )

    def test_includes_total_row(self):
        out = summarize_micro(self._df())
        assert "__ALL__" in set(out["dataset"])

    def test_can_exclude_total(self):
        out = summarize_micro(self._df(), include_total=False)
        assert "__ALL__" not in set(out["dataset"])

    def test_micro_precision_recall_f1(self):
        out = summarize_micro(self._df())
        row_a = out[out["dataset"] == "A"].iloc[0]
        # tp=2, fp=1, fn=0 → p=2/3, r=1.0, f1=4/(4+1)=0.8
        assert row_a["precision"] == pytest.approx(2 / 3)
        assert row_a["recall"] == pytest.approx(1.0)
        assert row_a["f1"] == pytest.approx(4 / 5)

    def test_micro_recall_zero_for_all_misses(self):
        out = summarize_micro(self._df())
        row_b = out[out["dataset"] == "B"].iloc[0]
        assert row_b["recall"] == 0.0
        assert row_b["f1"] == 0.0

    def test_overall_aggregates_all_rows(self):
        out = summarize_micro(self._df())
        overall = out[out["dataset"] == "__ALL__"].iloc[0]
        # tp=2, fp=1, fn=2
        assert overall["precision"] == pytest.approx(2 / 3)
        assert overall["recall"] == pytest.approx(2 / 4)

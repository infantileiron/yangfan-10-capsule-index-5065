"""Behaviour for trial sheets with missing readings (for example an offline meter)."""

import copy

import pytest

from src.business.algorithm import analyze
from src.business.demo import demo_rows
from src.business.profile import PROFILE
from src.business.signals import SIGNALS
from src.utils.csv_data import digest, parse_csv, render_csv

KEYS = [column["key"] for column in PROFILE["columns"]]
HEADER = ",".join(KEYS)


def demo():
    return parse_csv(render_csv(demo_rows(), KEYS), PROFILE["columns"])


def row(rows, sample_id):
    return next(item for item in rows if item["sample_id"] == sample_id)


def result(result, sample_id):
    return next(item for item in result["rows"] if item["sample_id"] == sample_id)


def test_blank_is_not_a_measured_zero():
    csv = HEADER + "\nZM-A,ZM-01,48,待检,1.5,0.3,,0,0\n"
    parsed = parse_csv(csv, PROFILE["columns"])[0]
    assert parsed["current"] is None
    # 0 是实测值，空栏是缺项，两者不能混为一谈。
    assert parsed["vibration"] == 0.0
    assert parsed["retries"] == 0.0
    zeroed = {**parsed, "current": 0.0}
    assert digest([parsed]) != digest([zeroed])


def test_blank_survives_render_roundtrip():
    csv = HEADER + "\nZM-A,ZM-01,48,待检,1.5,0.3,,0,0\n"
    rows = parse_csv(csv, PROFILE["columns"])
    rendered = render_csv(rows, KEYS)
    assert ",,0.0,0.0" in rendered.splitlines()[1]
    again = parse_csv(rendered, PROFILE["columns"])[0]
    assert again["current"] is None
    assert again["vibration"] == 0.0


def test_missing_out_of_range_still_rejected():
    csv = HEADER + "\nZM-A,ZM-01,48,待检,1.5,0.3,0.0,0.5,0\n"
    with pytest.raises(ValueError, match="转盘电流"):
        parse_csv(csv, PROFILE["columns"])


def test_reference_readings_must_be_complete():
    rows = demo()
    row(rows, "ZM-REF48-01")["vibration"] = None
    with pytest.raises(ValueError, match="参照记录需读数完整"):
        analyze(rows, 0.93)


def test_incomplete_holdout_is_kept_but_skipped_for_training():
    rows = demo()
    holdout = [item for item in rows if item["cohort"] == "留出" and item["capsule_mm"] == "48"]
    for item in holdout[:3]:
        item["vibration"] = None
    outcome = analyze(rows, 0.93)
    note = next(text for text in outcome["notes"] if text.startswith("48 mm"))
    assert "21 条留出" in note
    assert "3 条留出缺读数" in note


def test_incomplete_rows_are_never_dropped():
    rows = demo()
    for item in rows:
        if item["sample_id"] == "ZM-TR48-06":
            item["vibration"] = None
    outcome = analyze(rows, 0.93)
    assert len(outcome["rows"]) == 12
    assert result(outcome, "ZM-TR48-06")["missing"] == "壳体振动 RMS"


def test_complete_rows_keep_the_original_rule():
    rows = demo()
    outcome = analyze(rows, 0.93)
    for item in outcome["rows"]:
        if not item["missing"]:
            assert item["decision"].startswith("优先复检") == (item["margin"] > 0)
            assert item["decision"] in ("例行抽检",) or item["decision"].startswith("优先复检")


def test_full_blank_record_is_kept_for_retest():
    rows = demo()
    rows.append(
        {
            "sample_id": "ZM-TR65-07",
            "cabinet": "ZM-B20",
            "capsule_mm": "65",
            "cohort": "待检",
            **{signal.key: None for signal in SIGNALS},
        }
    )
    outcome = analyze(rows, 0.93)
    item = result(outcome, "ZM-TR65-07")
    assert item["decision"].startswith("待补测")
    assert "全项缺读数" in item["decision"]


def test_straddling_interval_goes_to_retest():
    rows = demo()
    # 振动缺项，其余读数接近参照中位数，留出回放会跨在 65 mm 复检线两侧。
    row(rows, "ZM-TR65-06").update(
        cycle_p90=2.393, index_error=0.470, current=0.657, retries=1.0, vibration=None
    )
    outcome = analyze(rows, 0.93)
    item = result(outcome, "ZM-TR65-06")
    assert item["decision"].startswith("待补测")
    assert "可能跨越复检线" in item["decision"]


def test_interval_below_line_follows_original_rule():
    rows = demo()
    row(rows, "ZM-TR48-06").update(
        cycle_p90=1.581, index_error=0.310, current=0.436, retries=0.0, vibration=None
    )
    outcome = analyze(rows, 0.93)
    assert result(outcome, "ZM-TR48-06")["decision"] == "例行抽检"


def test_interval_above_line_is_urgent():
    rows = demo()
    item = row(rows, "ZM-TR65-06")
    item.update(cycle_p90=2.629, index_error=0.612, current=0.780, retries=2.0, vibration=None)
    outcome = analyze(rows, 0.93)
    decision = result(outcome, "ZM-TR65-06")["decision"]
    assert decision.startswith("优先复检")
    assert "缺壳体振动 RMS" in decision


def test_insufficient_calibration_sends_to_retest():
    rows = demo()
    holdout = [item for item in rows if item["cohort"] == "留出" and item["capsule_mm"] == "48"]
    for item in holdout[8:]:
        item["vibration"] = None
    outcome = analyze(rows, 0.93)
    assert result(outcome, "ZM-TR48-06")["decision"].startswith("待补测")
    assert "校准样本不足" in result(outcome, "ZM-TR48-06")["decision"]


def test_pending_rows_sort_first_and_summary_counts():
    rows = demo()
    outcome = analyze(rows, 0.93)
    pending = [item for item in outcome["rows"] if item["decision"].startswith("待补测")]
    assert outcome["rows"][: len(pending)] == pending
    metrics = {item["label"]: item["value"] for item in outcome["metrics"]}
    assert metrics["待检记录"] == 12
    assert metrics["待补测"] == len(pending)
    assert metrics["优先复检"] + metrics["例行抽检"] + metrics["待补测"] == 12


def test_evidence_uses_only_measured_readings():
    rows = demo()
    item = row(rows, "ZM-TR65-06")
    item["vibration"] = None
    outcome = analyze(rows, 0.93)
    evidence = result(outcome, "ZM-TR65-06")["evidence"]
    assert "壳体振动" not in evidence
    assert "nan" not in evidence.lower()


def test_missing_is_reported_to_handoff():
    rows = demo()
    outcome = analyze(rows, 0.93)
    missing = result(outcome, "ZM-TR65-06")
    assert missing["missing"] == "壳体振动 RMS"
    assert result(outcome, "ZM-TR65-04")["missing"] == ""


def test_analysis_is_deterministic_with_missing_rows():
    rows = demo()
    assert analyze(rows, 0.93) == analyze(copy.deepcopy(rows), 0.93)

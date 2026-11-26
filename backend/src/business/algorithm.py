"""Validate and order the bench's candidate cabinets for manual reinspection."""

from math import isfinite

from .detector import PENDING, Detector
from .signals import COHORTS, FORMATS, SIGNALS


def _partition(rows: list[dict]) -> dict:
    groups = {diameter: {key: [] for key in COHORTS} for diameter in FORMATS}
    seen = set()
    for row in rows:
        key = row["sample_id"]
        if key in seen:
            raise ValueError(f"试转编号 {key} 重复。")
        seen.add(key)
        size = row["capsule_mm"]
        cohort = row["cohort"]
        if size not in FORMATS or cohort not in COHORTS:
            raise ValueError(f"{key} 的胶囊口径或数据用途无法识别。")
        for signal in SIGNALS:
            value = row.get(signal.key)
            if value is None:
                # The bench keeps the record when a meter was offline; the blank is
                # handled as a missing item, never as a measured zero.
                continue
            if not isfinite(value) or not signal.low <= value <= signal.high:
                raise ValueError(f"{key} 的{signal.label}超出量测范围。")
        retries = row.get("retries")
        if retries is not None and retries != int(retries):
            raise ValueError(f"{key} 的重复推送次数需要填写整数。")
        groups[size][cohort].append(row)
    return groups


def analyze(rows: list[dict], parameter: float) -> dict:
    if not isfinite(parameter) or not 0.8 <= parameter <= 0.99:
        raise ValueError("复检线分位需填写 0.80 到 0.99 之间的数值。")
    groups = _partition(rows)
    results = []
    notes = []
    for diameter, group in groups.items():
        if not group["待检"]:
            continue
        detector = Detector.train(group["参照"], group["留出"], diameter, parameter)
        results.extend(detector.rank(group["待检"]))
        incomplete = sum(
            any(row.get(signal.key) is None for signal in SIGNALS) for row in group["待检"]
        )
        used = len(group["留出"]) - detector.ignored_holdout
        note = (
            f"{diameter} mm 使用 {len(group['参照'])} 条参照和 {used} 条留出，"
            f"留出第 {parameter:.0%} 分位复检线为 {detector.threshold:.2f}。"
        )
        if detector.ignored_holdout:
            note += f"另有 {detector.ignored_holdout} 条留出缺读数，保留在数据版本但不参与建模。"
        if incomplete:
            note += f"待检中 {incomplete} 条缺项，按同口径留出读数模拟相同缺项校准。"
        notes.append(note)
    if not results:
        raise ValueError("请添加至少一台有量测结果的待检机台。")
    results.sort(
        key=lambda row: (
            0 if row["decision"].startswith(PENDING) else 1,
            -row["margin"],
            -row["score"],
            row["sample_id"],
        )
    )
    urgent = sum(row["decision"].startswith("优先复检") for row in results)
    pending = sum(row["decision"].startswith(PENDING) for row in results)
    routine = len(results) - urgent - pending
    return {
        "summary": (
            f"已筛查 {len(results)} 条试转，其中 {urgent} 条进入优先复检队列，"
            f"{pending} 条缺项待补测。"
        ),
        "metrics": [
            {"label": "待检记录", "value": len(results)},
            {"label": "优先复检", "value": urgent},
            {"label": "例行抽检", "value": routine},
            {"label": "待补测", "value": pending},
            {"label": "比较口径", "value": len(notes)},
        ],
        "rows": results,
        "notes": notes
        + [
            "缺项机台按同口径留出读数模拟相同缺项校准；校准样本不足或模拟异常度可能跨越复检线的，先补测再排复检。",
            "待补测机台先补测，其后按超线分差从大到小安排；交班时注明缺项，待补测机台不得签成例行抽检。",
            "实测偏移与缺项校准只用于选择人工复检工序，复检依据只用实测读数，仍需现场确认原因。",
        ],
    }


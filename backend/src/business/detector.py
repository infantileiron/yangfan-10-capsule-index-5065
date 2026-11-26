"""Hold out recent unlabeled reading sets and compare them with isolated samples.

Trial sheets occasionally reach the bench with a reading missing, for example when the
vibration meter is offline.  Those records are kept, never dropped, and the blank is
treated differently from a measured zero.  An incomplete 待检 machine is calibrated by
replaying the same missing items over the same-caliber holdout readings: the missing
value is replaced by each holdout value while the measured readings stay fixed, which
yields an anomaly-score interval instead of a fabricated point score.

When the same-caliber calibration sample is too thin, or when that interval could sit
on either side of the review line, the missing measurement decides the outcome and the
cabinet is marked 待补测: measure first, schedule reinspection afterwards.  Only actual
readings are used as reinspection evidence; simulated values never appear as measured.
"""

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import IsolationForest

from .signals import SIGNALS

CALIBRATION_MIN = 12
PENDING = "待补测"


def _matrix(rows: list[dict]) -> np.ndarray:
    return np.asarray([[row[signal.key] for signal in SIGNALS] for row in rows], dtype=float)


def _measured(row: dict) -> list[bool]:
    return [row.get(signal.key) is not None for signal in SIGNALS]


def _reading(row: dict) -> np.ndarray:
    return np.asarray(
        [np.nan if row.get(signal.key) is None else row[signal.key] for signal in SIGNALS],
        dtype=float,
    )


def _missing_labels(measured: list[bool]) -> str:
    return "、".join(signal.label for signal, present in zip(SIGNALS, measured) if not present)


@dataclass(frozen=True)
class InterquartileReference:
    median: np.ndarray
    scale: np.ndarray

    @classmethod
    def from_measurements(cls, readings: np.ndarray) -> "InterquartileReference":
        lower, median, upper = np.quantile(readings, [0.25, 0.5, 0.75], axis=0)
        resolution = np.asarray([signal.resolution for signal in SIGNALS])
        return cls(median, np.maximum(upper - lower, resolution))

    def describe(self, reading: np.ndarray, measured: list[bool] | None = None) -> tuple[str, str]:
        """Compare only readings that were actually measured."""
        if measured is None:
            measured = [True] * len(SIGNALS)
        present = [index for index, keep in enumerate(measured) if keep]
        if not present:
            return "无实测读数", "补测缺项读数"
        displacement = (reading - self.median) / self.scale
        order = sorted(present, key=lambda index: (-abs(displacement[index]), index))
        compare = []
        for index in order[:2]:
            signal = SIGNALS[index]
            actual = reading[index]
            typical = self.median[index]
            signed_offset = actual - typical
            compare.append(
                f"{signal.label} {actual:g} / {typical:g} {signal.unit}（{signed_offset:+.3g}）"
            )
        return "；".join(compare), SIGNALS[order[0]].review


@dataclass(frozen=True)
class Detector:
    estimator: IsolationForest
    reference: InterquartileReference
    threshold: float
    holdout: np.ndarray
    calibration_ready: bool
    ignored_holdout: int = 0

    @classmethod
    def train(cls, train: list[dict], holdout: list[dict], diameter: str, quantile: float) -> "Detector":
        if len(train) < 30 or len(holdout) < 12:
            raise ValueError(f"{diameter} mm 口径至少需要 30 条参照与 12 条留出记录。")
        if any(row.get(signal.key) is None for row in train for signal in SIGNALS):
            raise ValueError(f"{diameter} mm 口径的参照记录需读数完整，缺项机台请列入待检。")
        # 留出段用于估复检线与模拟缺项。读数不完整的留出仍保留在数据版本里，
        # 只是不参与建模；完整留出不足时，缺项机台一律先补测再排复检。
        held_rows = [row for row in holdout if all(_measured(row))]
        if not held_rows:
            raise ValueError(f"{diameter} mm 口径没有完整的留出记录，无法估算复检线。")
        matrix = _matrix(train)
        if not np.any(np.ptp(matrix, axis=0)):
            raise ValueError(f"{diameter} mm 口径的参照读数全无变化，请检查采样。")
        estimator = IsolationForest(
            n_estimators=144, max_samples=min(128, len(train)), random_state=112510, n_jobs=1
        ).fit(matrix)
        held = _matrix(held_rows)
        holdout_scores = -100 * estimator.score_samples(held)
        threshold = float(np.quantile(holdout_scores, quantile))
        return cls(
            estimator,
            InterquartileReference.from_measurements(matrix),
            threshold,
            held,
            len(held_rows) >= CALIBRATION_MIN,
            len(holdout) - len(held_rows),
        )

    def rank(self, candidates: list[dict]) -> list[dict]:
        results = []
        complete = [row for row in candidates if all(_measured(row))]
        if complete:
            matrix = _matrix(complete)
            scores = -100 * self.estimator.score_samples(matrix)
            for row, measurement, score in zip(complete, matrix, scores):
                evidence, review = self.reference.describe(measurement)
                margin = float(score) - self.threshold
                results.append(
                    {
                        "sample_id": row["sample_id"],
                        "cabinet": row["cabinet"],
                        "capsule_mm": f"{row['capsule_mm']} mm",
                        "score": round(float(score), 6),
                        "margin": round(margin, 6),
                        "evidence": evidence,
                        "missing": "",
                        "decision": f"优先复检 · {review}" if margin > 0 else "例行抽检",
                    }
                )
        for row in candidates:
            measured = _measured(row)
            if not all(measured):
                results.append(self._rank_incomplete(row, measured))
        return results

    def _rank_incomplete(self, row: dict, measured: list[bool]) -> dict:
        reading = _reading(row)
        evidence, review = self.reference.describe(reading, measured)
        missing = _missing_labels(measured)
        present = [index for index, keep in enumerate(measured) if keep]
        absent = [index for index, keep in enumerate(measured) if not keep]

        if not present:
            # 全项空白：保留记录，但没有任何实测可作为复检依据。
            return {
                "sample_id": row["sample_id"],
                "cabinet": row["cabinet"],
                "capsule_mm": f"{row['capsule_mm']} mm",
                "score": round(self.threshold, 6),
                "margin": 0.0,
                "evidence": evidence,
                "missing": missing,
                "decision": f"{PENDING} · 全项缺读数，须补测后方可排复检",
            }

        # 用同口径留出读数逐个替换缺项、保持实测项不变，得到异常度区间。
        replay = np.array(self.holdout, dtype=float, copy=True)
        for index in present:
            replay[:, index] = reading[index]
        scores = -100 * self.estimator.score_samples(replay)
        estimate = float(np.median(scores))
        low = float(np.min(scores))
        high = float(np.max(scores))

        # 校准要能代表缺项本身的变动：完整留出需够数，且缺项列在留出中确有变化。
        varying = all(np.ptp(self.holdout[:, index]) > 0 for index in absent)
        enough = self.calibration_ready and varying and float(np.ptp(scores)) > 0

        # 回放同一缺项得到的区间用于判断结论是否会被缺失值改变：
        # - 区间整段高于复检线：按优先复检排版，缺项随交班注明；
        # - 区间整段低于复检线：按原规则排例行抽检；
        # - 区间可能落在复检线两侧，或校准样本不足：先补测再排复检（待补测）。
        # 复检依据只用实测读数，模拟值只用于这次校准，不写进证据列。
        if not enough:
            decision = f"{PENDING} · 缺{missing}，同口径校准样本不足或缺乏变化"
        elif low > self.threshold:
            decision = f"优先复检 · {review}（缺{missing}，按同口径留出模拟校准）"
        elif high < self.threshold:
            decision = "例行抽检"
        else:
            decision = (
                f"{PENDING} · 缺{missing}，模拟异常度 {low:.2f}–{high:.2f} "
                f"可能跨越复检线 {self.threshold:.2f}"
            )
        return {
            "sample_id": row["sample_id"],
            "cabinet": row["cabinet"],
            "capsule_mm": f"{row['capsule_mm']} mm",
            "score": round(estimate, 6),
            "margin": round(estimate - self.threshold, 6),
            "evidence": evidence,
            "missing": missing,
            "decision": decision,
        }

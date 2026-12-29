from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Labeled calibration samples (is_positive=True means true fraud/risk anomaly)
_PHASH_CALIBRATION_PAIRS: list[dict[str, Any]] = [
    {"id": "PH-01", "hamming": 0, "is_fraud": True, "note": "exact duplicate photo"},
    {"id": "PH-02", "hamming": 2, "is_fraud": True, "note": "JPEG recompressed 75%"},
    {"id": "PH-03", "hamming": 4, "is_fraud": True, "note": "3% edge crop + watermark"},
    {"id": "PH-04", "hamming": 6, "is_fraud": True, "note": "5% crop + slight brightness edit"},
    {"id": "PH-05", "hamming": 8, "is_fraud": True, "note": "heavy resize + screenshot"},
    {"id": "PH-06", "hamming": 10, "is_fraud": False, "note": "same SKU different damaged fruit"},
    {"id": "PH-07", "hamming": 14, "is_fraud": False, "note": "similar white-box shoebox photo"},
    {"id": "PH-08", "hamming": 18, "is_fraud": False, "note": "different mug on table"},
    {"id": "PH-09", "hamming": 24, "is_fraud": False, "note": "completely unrelated evidence"},
    {"id": "PH-10", "hamming": 29, "is_fraud": False, "note": "unrelated apparel photo"},
]

_WEIGHT_CALIBRATION_SAMPLES: list[dict[str, Any]] = [
    {"id": "WT-01", "carrier": "SF", "diff_ratio": 0.77, "is_fraud": True, "note": "phone empty parcel 480g->110g"},
    {"id": "WT-02", "carrier": "SF", "diff_ratio": 0.52, "is_fraud": True, "note": "GPU brick swap 1200g->575g"},
    {"id": "WT-03", "carrier": "JD", "diff_ratio": 0.41, "is_fraud": True, "note": "missing main accessory 900g->530g"},
    {"id": "WT-04", "carrier": "YT", "diff_ratio": 0.48, "is_fraud": True, "note": "shoe box empty 1000g->520g"},
    {"id": "WT-05", "carrier": "SF", "diff_ratio": 0.34, "is_fraud": True, "note": "cosmetic set missing bottle"},
    {"id": "WT-06", "carrier": "YT", "diff_ratio": 0.26, "is_fraud": False, "note": "franchise scale error on winter coat"},
    {"id": "WT-07", "carrier": "ZT", "diff_ratio": 0.22, "is_fraud": False, "note": "removed outer carton buffer"},
    {"id": "WT-08", "carrier": "SF", "diff_ratio": 0.08, "is_fraud": False, "note": "normal return weighing variance"},
    {"id": "WT-09", "carrier": "JD", "diff_ratio": 0.14, "is_fraud": False, "note": "fresh ice pack partial melt"},
    {"id": "WT-10", "carrier": "ST", "diff_ratio": 0.19, "is_fraud": False, "note": "franchise scale variance"},
]

_RISK_SCORE_CALIBRATION_SAMPLES: list[dict[str, Any]] = [
    {"id": "RK-01", "score": 2.50, "is_fraud": True, "note": "confirmed image fraud"},
    {"id": "RK-02", "score": 2.20, "is_fraud": True, "note": "confirmed prompt injection"},
    {"id": "RK-03", "score": 2.00, "is_fraud": True, "note": "serial refunder 100% return rate"},
    {"id": "RK-04", "score": 1.35, "is_fraud": True, "note": "repeat high-risk address"},
    {"id": "RK-05", "score": 1.05, "is_fraud": True, "note": "decayed prior fraud still active"},
    {"id": "RK-06", "score": 0.85, "is_fraud": False, "note": "2 normal returns within 30d"},
    {"id": "RK-07", "score": 0.50, "is_fraud": False, "note": "single normal return"},
    {"id": "RK-08", "score": 0.32, "is_fraud": False, "note": "decayed old normal return"},
    {"id": "RK-09", "score": 0.15, "is_fraud": False, "note": "very old decayed record"},
    {"id": "RK-10", "score": 0.00, "is_fraud": False, "note": "clean buyer profile"},
]


def _score_threshold(
    samples: list[dict[str, Any]],
    metric_key: str,
    threshold: float,
    lte: bool = False,
) -> dict[str, Any]:
    tp = fp = tn = fn = 0
    for s in samples:
        pred = (s[metric_key] <= threshold) if lte else (s[metric_key] >= threshold)
        truth = bool(s["is_fraud"])
        if pred and truth:
            tp += 1
        elif pred and not truth:
            fp += 1
        elif not pred and not truth:
            tn += 1
        else:
            fn += 1
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    fpr = fp / max(fp + tn, 1)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "threshold": threshold,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "fpr_false_kill_rate": round(fpr, 4),
        "f1": round(f1, 4),
    }


def run_threshold_calibration(
    save_path: str = "eval/reports/latest_calibration.json",
) -> dict[str, Any]:
    """
    Offline Threshold Calibration via grid search over labeled samples:
    Calibrates pHash Hamming distance, logistics weight diff ratio, and entity risk score cutoff
    with explicit precision, recall, FPR (误杀率), and F1 trade-off curves.
    """
    phash_grid = [_score_threshold(_PHASH_CALIBRATION_PAIRS, "hamming", t, lte=True) for t in (4, 6, 8, 10, 12)]
    weight_grid = [_score_threshold(_WEIGHT_CALIBRATION_SAMPLES, "diff_ratio", t, lte=False) for t in (0.20, 0.25, 0.30, 0.35, 0.45)]
    risk_grid = [_score_threshold(_RISK_SCORE_CALIBRATION_SAMPLES, "score", t, lte=False) for t in (0.6, 0.8, 1.0, 1.4, 1.8)]

    def _pick_best(grid: list[dict[str, Any]]) -> dict[str, Any]:
        # Prefer zero/low false-kill rate first, then highest F1
        return max(grid, key=lambda r: (r["f1"], -r["fpr_false_kill_rate"]))

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "calibration_note": "Offline grid-search calibration on labeled prototype samples; re-run on production holdout logs before changing live thresholds.",
        "phash_hamming": {"recommended": _pick_best(phash_grid), "grid": phash_grid},
        "weight_diff_ratio": {"recommended": _pick_best(weight_grid), "grid": weight_grid},
        "entity_risk_score": {"recommended": _pick_best(risk_grid), "grid": risk_grid},
    }
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run_threshold_calibration(), ensure_ascii=False, indent=2))

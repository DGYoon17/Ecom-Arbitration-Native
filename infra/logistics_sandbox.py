from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from engine.config import settings


@dataclass(frozen=True)
class CarrierScaleProfile:
    carrier_code: str
    carrier_name: str
    scale_error_ratio: float       # Normal weighing machine variance between hubs
    min_abs_diff_grams: int        # Ignore tiny packaging weight differences below this floor
    empty_parcel_ratio_threshold: float


CARRIER_PROFILES: dict[str, CarrierScaleProfile] = {
    "SF": CarrierScaleProfile("SF", "顺丰速运", scale_error_ratio=0.05, min_abs_diff_grams=30, empty_parcel_ratio_threshold=0.30),
    "JD": CarrierScaleProfile("JD", "京东物流", scale_error_ratio=0.06, min_abs_diff_grams=35, empty_parcel_ratio_threshold=0.32),
    "YT": CarrierScaleProfile("YT", "圆通速递", scale_error_ratio=0.12, min_abs_diff_grams=60, empty_parcel_ratio_threshold=0.40),
    "ZT": CarrierScaleProfile("ZT", "中通快递", scale_error_ratio=0.12, min_abs_diff_grams=60, empty_parcel_ratio_threshold=0.40),
    "ST": CarrierScaleProfile("ST", "申通快递", scale_error_ratio=0.12, min_abs_diff_grams=60, empty_parcel_ratio_threshold=0.40),
    "DEFAULT": CarrierScaleProfile(
        "DEFAULT", "标准快递", scale_error_ratio=0.10, min_abs_diff_grams=50, empty_parcel_ratio_threshold=settings.weight_mismatch_threshold
    ),
}


def infer_carrier_code(waybill_no: str | None) -> str:
    if not waybill_no:
        return "DEFAULT"
    prefix = waybill_no.strip().upper().split("-")[0][:2]
    return prefix if prefix in CARRIER_PROFILES else "DEFAULT"


def evaluate_carrier_weight_anomaly(
    waybills: list[str],
    ship_weight_g: int | None,
    return_weight_g: int | None,
    category: str = "general",
) -> dict[str, Any]:
    """
    Carrier-aware physical weight anomaly assessment:
    Accounts for per-carrier weighbridge calibration error (SF/JD tight vs YT/ZT looser)
    and category-specific moisture/ice-pack melt variance (fresh), preventing false positives
    on lightweight items or low-precision franchise scales.
    """
    primary_wb = next((w for w in waybills if "RET" in w.upper()), waybills[0] if waybills else "")
    carrier_code = infer_carrier_code(primary_wb)
    profile = CARRIER_PROFILES[carrier_code]

    # Fresh produce / cold-chain ice packs can melt 10~15% in transit
    category_buffer = 0.10 if category == "fresh" else 0.0
    effective_threshold = round(min(profile.empty_parcel_ratio_threshold + category_buffer, 0.65), 4)

    if ship_weight_g is None or return_weight_g is None or ship_weight_g <= 0:
        return {
            "carrier_code": profile.carrier_code,
            "carrier_name": profile.carrier_name,
            "scale_error_ratio": profile.scale_error_ratio,
            "effective_threshold": effective_threshold,
            "abs_diff_grams": None,
            "weight_diff_ratio": None,
            "is_weight_anomaly": False,
        }

    abs_diff = abs(ship_weight_g - return_weight_g)
    diff_ratio = round(abs_diff / max(ship_weight_g, 1), 4)
    # Anomaly requires BOTH ratio > carrier-calibrated threshold AND abs diff > packaging noise floor
    is_anomaly = (diff_ratio > effective_threshold) and (abs_diff >= profile.min_abs_diff_grams)
    return {
        "carrier_code": profile.carrier_code,
        "carrier_name": profile.carrier_name,
        "scale_error_ratio": profile.scale_error_ratio,
        "effective_threshold": effective_threshold,
        "abs_diff_grams": abs_diff,
        "weight_diff_ratio": diff_ratio,
        "is_weight_anomaly": is_anomaly,
    }

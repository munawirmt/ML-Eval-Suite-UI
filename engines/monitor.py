from typing import Any
import pandas as pd
from scipy.stats import ks_2samp

DRIFT_P_VALUE_THRESHOLD = 0.05
MEAN_SHIFT_RATIO_THRESHOLD = 1.5


def monitor_batch(
    reference_records: list[dict[str, Any]],
    batch_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Check an incoming data batch against a reference dataset for:
    1. Data quality issues (missing/null values).
    2. Statistical drift (KS-test p-value and relative mean shift).
    """
    if not reference_records or not batch_records:
        return {
            "status": "INVALID",
            "drifted_features": [],
            "quality_issues": ["Reference or batch records cannot be empty."],
            "metrics": {},
        }

    ref_df = pd.DataFrame(reference_records)
    batch_df = pd.DataFrame(batch_records)

    # 1. Data Quality Check: Null / missing values in batch
    quality_issues: list[str] = []
    null_counts = {col: int(count) for col, count in batch_df.isna().sum().items()}
    for col, count in null_counts.items():
        if count > 0:
            quality_issues.append(f"Column '{col}' has {count} missing value(s)")

    if quality_issues:
        return {
            "status": "QUALITY_ALERT",
            "drifted_features": [],
            "quality_issues": quality_issues,
            "metrics": {"null_counts": null_counts},
        }

    # 2. Statistical Drift Check across numeric features
    drifted_features: list[str] = []
    metrics: dict[str, Any] = {}
    numeric_cols = [
        col for col in ref_df.columns
        if col in batch_df.columns and pd.api.types.is_numeric_dtype(ref_df[col])
    ]

    for col in numeric_cols:
        ref_series = ref_df[col].astype(float)
        batch_series = batch_df[col].astype(float)

        ks_stat, p_value = ks_2samp(ref_series, batch_series)
        ref_mean = float(ref_series.mean())
        batch_mean = float(batch_series.mean())
        mean_ratio = batch_mean / ref_mean if ref_mean != 0 else 0.0

        is_drifted = bool(
            (float(p_value) < DRIFT_P_VALUE_THRESHOLD)
            or (abs(mean_ratio - 1.0) >= MEAN_SHIFT_RATIO_THRESHOLD)
        )
        if is_drifted:
            drifted_features.append(col)

        metrics[col] = {
            "ref_mean": round(ref_mean, 2),
            "batch_mean": round(batch_mean, 2),
            "ks_stat": round(float(ks_stat), 3),
            "p_value": round(float(p_value), 4),
            "drifted": is_drifted,
        }

    status = "DRIFT_ALERT" if drifted_features else "HEALTHY"
    return {
        "status": status,
        "drifted_features": drifted_features,
        "quality_issues": [],
        "metrics": metrics,
    }
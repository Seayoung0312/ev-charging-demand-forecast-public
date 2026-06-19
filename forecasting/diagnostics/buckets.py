from __future__ import annotations

from typing import Any

import pandas as pd


BUCKET_ORDER = [
    "q000_q500",
    "q500_q750",
    "q750_q900",
    "q900_q950",
    "q950_q990",
    "q990_q1000",
]

BUCKET_LABELS = {
    "q000_q500": "0-50%",
    "q500_q750": "50-75%",
    "q750_q900": "75-90%",
    "q900_q950": "90-95%",
    "q950_q990": "95-99%",
    "q990_q1000": "99-100%",
}


def bucket_order_map() -> dict[str, int]:
    return {bucket: idx for idx, bucket in enumerate(BUCKET_ORDER)}


def normalize_bucket_metrics(data: pd.DataFrame) -> pd.DataFrame:
    """Keep supported target-volume buckets and attach stable labels/order."""
    out = data[data["bucket"].isin(BUCKET_ORDER)].copy()
    out["bucket_label"] = out["bucket"].map(BUCKET_LABELS)
    out["bucket_label"] = pd.Categorical(
        out["bucket_label"],
        [BUCKET_LABELS[bucket] for bucket in BUCKET_ORDER],
        ordered=True,
    )
    out["bucket_order"] = out["bucket"].map(bucket_order_map())
    sort_cols = [col for col in ["horizon", "bucket_order"] if col in out.columns]
    return out.sort_values(sort_cols).reset_index(drop=True) if sort_cols else out.reset_index(drop=True)


def add_error_contribution(data: pd.DataFrame) -> pd.DataFrame:
    """Add absolute/squared error contribution shares by horizon."""
    out = normalize_bucket_metrics(data)
    out["absolute_error_sum"] = out["mae"] * out["n"]
    out["squared_error_sum"] = out["mse"] * out["n"]
    totals = (
        out.groupby("horizon", as_index=False)
        .agg(
            total_n=("n", "sum"),
            total_absolute_error=("absolute_error_sum", "sum"),
            total_squared_error=("squared_error_sum", "sum"),
        )
    )
    out = out.merge(totals, on="horizon", how="left")
    out["sample_share"] = out["n"] / out["total_n"]
    out["absolute_error_share"] = out["absolute_error_sum"] / out["total_absolute_error"]
    out["squared_error_share"] = out["squared_error_sum"] / out["total_squared_error"]
    return out


def average_bucket_summary(contribution: pd.DataFrame) -> pd.DataFrame:
    cols = ["sample_share", "absolute_error_share", "squared_error_share", "mae", "rmse", "bias"]
    avg = contribution.groupby(["bucket", "bucket_label"], observed=True)[cols].mean().reset_index()
    avg["bucket_order"] = avg["bucket"].map(bucket_order_map())
    return avg.sort_values("bucket_order").reset_index(drop=True)


def upper_tail_summary(contribution: pd.DataFrame) -> pd.DataFrame:
    segments = {
        "top_10": ["q900_q950", "q950_q990", "q990_q1000"],
        "top_5": ["q950_q990", "q990_q1000"],
        "top_1": ["q990_q1000"],
    }
    rows: list[dict[str, Any]] = []
    for horizon, group in contribution.groupby("horizon"):
        for segment, buckets in segments.items():
            segment_data = group[group["bucket"].isin(buckets)]
            rows.append(
                {
                    "horizon": int(horizon),
                    "segment": segment,
                    "sample_share": float(segment_data["sample_share"].sum()),
                    "absolute_error_share": float(segment_data["absolute_error_share"].sum()),
                    "squared_error_share": float(segment_data["squared_error_share"].sum()),
                }
            )
    out = pd.DataFrame(rows)
    avg = (
        out.groupby("segment", as_index=False)[
            ["sample_share", "absolute_error_share", "squared_error_share"]
        ]
        .mean()
    )
    avg.insert(0, "horizon", "avg")
    return pd.concat([out, avg], ignore_index=True)


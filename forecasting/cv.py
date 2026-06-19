from __future__ import annotations

import pandas as pd


def make_month_folds(
    df: pd.DataFrame,
    *,
    time_col: str,
    min_train_months: int,
    n_folds: int,
) -> list[tuple[list[pd.Period], pd.Period]]:
    """Generate month-based expanding-window folds."""
    months = sorted(df[time_col].dt.to_period("M").unique())
    folds = []
    for i in range(n_folds):
        train_end_idx = min_train_months + i
        valid_idx = train_end_idx
        if valid_idx >= len(months):
            break
        folds.append((months[:train_end_idx], months[valid_idx]))
    return folds


def filter_fold_rows(
    df: pd.DataFrame,
    *,
    time_col: str,
    y_time_col: str,
    train_months: list[pd.Period],
    valid_month: pd.Period,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Filter one fold's train and valid rows with aligned x/y month constraints."""
    x_month = df[time_col].dt.to_period("M")
    y_month = df[y_time_col].dt.to_period("M")
    train_mask = x_month.isin(train_months) & y_month.isin(train_months)
    valid_mask = (x_month == valid_month) & (y_month == valid_month)
    return df.loc[train_mask].copy(), df.loc[valid_mask].copy()

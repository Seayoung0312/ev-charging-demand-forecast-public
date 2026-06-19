from __future__ import annotations

from typing import Any

import pandas as pd


def format_markdown_value(value: Any) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def dataframe_to_markdown(df: pd.DataFrame, columns: list[str] | None = None) -> str:
    display = df.copy() if columns is None else df.loc[:, [col for col in columns if col in df.columns]].copy()
    if display.empty:
        return "_No rows._"
    header = "| " + " | ".join(display.columns) + " |"
    separator = "| " + " | ".join(["---"] * len(display.columns)) + " |"
    lines = [header, separator]
    for _, row in display.iterrows():
        lines.append("| " + " | ".join(format_markdown_value(row[col]) for col in display.columns) + " |")
    return "\n".join(lines)

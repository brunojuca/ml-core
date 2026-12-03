"""Notebook-friendly MLflow query helpers (replaces raw folder crawling)."""

from __future__ import annotations

import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow
import pandas as pd

from ml_core.paths import resolve_tracking_uri


def load_runs_df(
    experiments: list[str] | str | None = None,
    *,
    tracking_uri: str | None = None,
    top_level_only: bool = True,
    filter_string: str = "",
) -> pd.DataFrame:
    """Query the MLflow Hub and return a tidy DataFrame of runs.

    Args:
        experiments: Experiment name(s) to query. ``None`` queries all active experiments.
        tracking_uri: Override ``MLFLOW_TRACKING_URI`` / default local Hub URI.
        top_level_only: If ``True`` (default), returns single-split runs and K-fold parent runs.
        filter_string: Optional MLflow filter expression.
    """
    uri = resolve_tracking_uri(tracking_uri)
    client = mlflow.tracking.MlflowClient(tracking_uri=uri)

    if experiments is None:
        exp_names = [e.name for e in client.search_experiments()]
    elif isinstance(experiments, str):
        exp_names = [experiments]
    else:
        exp_names = list(experiments)

    if not exp_names:
        return pd.DataFrame()

    parts = []
    if top_level_only:
        parts.append("tags.`ml_core.top_level` = 'true'")
    if filter_string:
        parts.append(f"({filter_string})")
    combined_filter = " and ".join(parts)

    mlflow.set_tracking_uri(uri)
    df = mlflow.search_runs(
        experiment_names=exp_names,
        filter_string=combined_filter,
        output_format="pandas",
    )
    return df if isinstance(df, pd.DataFrame) else pd.DataFrame()

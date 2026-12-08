"""Hermetic unit and synthetic clustering tests (no operator data required)."""
from __future__ import annotations

import numpy as np
import yaml

from scripts.generate_synthetic_bts import make_synthetic_bts
from src.clustering.kmeans import KMeansClusterer
from src.dask_parallel.kmeans_dask import (
    BatchedParameterEvaluator,
    _evaluate_kmeans_batch,
)


def test_synthetic_bts_matches_config_schema():
    with open("config/config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    df = make_synthetic_bts(n_sites=80, seed=7)
    assert len(df) == 80
    expected_raw_cols = set(cfg["column_name_mapping"].keys())
    assert expected_raw_cols <= set(df.columns)


def test_kmeans_clusterer_runs_on_synthetic_kpis():
    df = make_synthetic_bts(n_sites=120, seed=42)
    features = [
        "LATITUDE",
        "LONGITUDE",
        "DL Cell Throughput(Mbps)",
        "DL Data volume (GB)",
        "RRC Failure rate",
    ]
    clusterer = KMeansClusterer()
    params = clusterer.determine_parameters(df, features=features, max_k=6, random_state=42)
    assert params["recommended_k"] >= 2
    assert len(params["silhouette"]) == len(params["k"])
    assert all(np.isfinite(params["inertia"]))

    clustered, metrics = clusterer.run_clustering(df, features=features, n_clusters=4, random_state=42)
    cluster_col = next(c for c in clustered.columns if "cluster" in c.lower())
    assert clustered[cluster_col].nunique() == 4
    assert isinstance(metrics, dict) and metrics


def test_dask_batched_parameter_evaluator_and_batch_worker():
    evaluator = BatchedParameterEvaluator(min_task_duration_ms=100, max_batch_size=4)
    duration = evaluator.estimate_task_duration(n_samples=2000)
    batch_size = evaluator.calculate_optimal_batch_size(n_samples=2000)
    assert duration > 0
    assert 1 <= batch_size <= 4

    df = make_synthetic_bts(n_sites=120, seed=42)
    X = df[["LATITUDE", "LONGITUDE", "DL Cell Throughput(Mbps)", "DL Data volume (GB)"]].to_numpy(dtype=float)
    delayed_batch = _evaluate_kmeans_batch(X, [2, 3, 4], random_state=42)
    batch_out = delayed_batch.compute() if hasattr(delayed_batch, "compute") else delayed_batch
    assert len(batch_out) == 3
    assert all("k" in r and "inertia" in r for r in batch_out)

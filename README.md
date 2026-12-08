# BTS Spatial Clustering & Parallel HPC Pipeline

[![CI](https://github.com/AimenSayoud/BTS_Clustering/actions/workflows/ci.yml/badge.svg)](https://github.com/AimenSayoud/BTS_Clustering/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Interactive Showcase](https://img.shields.io/badge/Live-Interactive%20Showcase-0e7490.svg)](https://aimensayoud.github.io/BTS_Clustering/)

> **Interactive HPC Showcase:** [aimensayoud.github.io/BTS_Clustering](https://aimensayoud.github.io/BTS_Clustering/) — run an interactive spatial K-sweep simulator and inspect the Dask parallel architecture in your browser.

![Synthetic BTS Clustering Benchmark](docs/assets/bts-synthetic-benchmark.svg)

Parallel spatial and performance clustering pipeline for mobile base-transceiver station (BTS) planning, developed for an M.Sc. thesis in High Performance Computing (USTHB, 2025).

Real telecom operator logs and raw site coordinates are intentionally excluded for confidentiality. A deterministic synthetic dataset generator (`scripts/generate_synthetic_bts.py`) and hermetic `pytest` suite are included so every algorithm and benchmark can be executed locally without proprietary inputs.

## Architecture

| Path | Role |
|---|---|
| `src/clustering/` | K-Means and Hierarchical clustering implementations with Silhouette, Davies-Bouldin, and Calinski-Harabasz evaluation |
| `src/dask_parallel/` | Dask distributed cluster manager, batched parameter search, parallel K-Means, geospatial partitioning, and monitoring |
| `src/data/` | Schema-mapped loading, outlier clipping, missing-value imputation, and incremental batching |
| `src/features/` | Radio reliability composites, geospatial density features, and throughput/traffic metrics |
| `config/` | YAML configuration for clustering, Dask workers, feature weights, and KPI mappings |
| `pipeline/` | CLI orchestration entrypoint (`run_clustering_analysis.py`) |
| `scripts/generate_synthetic_bts.py` | Reproducible synthetic BTS network dataset generator |
| `tests/` | Hermetic unit and synthetic clustering tests |

## Quick start

```bash
git clone https://github.com/AimenSayoud/BTS_Clustering.git
cd BTS_Clustering
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Generate synthetic BTS coordinates & KPIs
python scripts/generate_synthetic_bts.py --out data/synthetic_bts.csv --sites 250

# Run the hermetic test suite
PYTHONPATH=. pytest -q
```

## License

MIT — see [LICENSE](LICENSE).

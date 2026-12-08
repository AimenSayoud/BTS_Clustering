"""Generate a deterministic synthetic BTS network dataset matching config/config.yaml.

Real operator datasets are intentionally excluded from this repository. This script
creates realistic synthetic base-station coordinates and radio KPIs so the clustering
and Dask benchmarks can be reproduced locally and in CI.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def make_synthetic_bts(n_sites: int = 180, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    centers = [
        (36.75, 3.05),   # dense urban core
        (36.72, 3.16),   # suburban east
        (36.78, 2.94),   # coastal west
        (36.64, 3.08),   # peripheral south
    ]
    rows = []
    for i in range(n_sites):
        c_idx = i % len(centers)
        lat_c, lon_c = centers[c_idx]
        lat = lat_c + rng.normal(0.0, 0.018)
        lon = lon_c + rng.normal(0.0, 0.022)
        load_factor = [1.3, 1.0, 0.85, 0.6][c_idx]

        rows.append({
            "Site": f"SITE_{i + 1:04d}",
            "Cell Name": f"CELL_{i + 1:04d}_A",
            "eNodeB Function Name": f"ENODEB_{c_idx + 1}_{i + 1:03d}",
            "LONGITUDE": round(float(lon), 6),
            "LATITUDE": round(float(lat), 6),
            "Cell Availability_Sys": round(float(np.clip(rng.normal(99.2 - 0.4 * load_factor, 0.6), 92.0, 100.0)), 3),
            "RRC Failure rate": round(float(np.clip(rng.normal(0.6 * load_factor, 0.25), 0.01, 8.0)), 3),
            "E-RAB Setup Failure rate": round(float(np.clip(rng.normal(0.5 * load_factor, 0.2), 0.01, 6.0)), 3),
            "Call Drop Rate (All)(%)": round(float(np.clip(rng.normal(0.45 * load_factor, 0.18), 0.01, 5.0)), 3),
            "Intra-RAT HO Succcess Rate(%)": round(float(np.clip(rng.normal(98.5 - 0.5 * load_factor, 0.7), 90.0, 100.0)), 3),
            "PS IRAT HO Success Rate": round(float(np.clip(rng.normal(97.8, 0.9), 88.0, 100.0)), 3),
            "LTE_CSFB_Execution_Success_Rate(%)": round(float(np.clip(rng.normal(99.0, 0.5), 93.0, 100.0)), 3),
            "DL Cell Throughput(Mbps)": round(float(np.clip(rng.normal(42.0 / load_factor, 6.5), 5.0, 95.0)), 2),
            "UL Cell Throughput(Mbps)": round(float(np.clip(rng.normal(14.0 / load_factor, 2.5), 2.0, 35.0)), 2),
            "DL PDCP User Throughput_TTI (Mbps)": round(float(np.clip(rng.normal(24.0 / load_factor, 4.0), 3.0, 60.0)), 2),
            "UL PDCP User Throughput (Mbps)": round(float(np.clip(rng.normal(8.0 / load_factor, 1.5), 1.0, 22.0)), 2),
            "DL Data volume (GB)": round(float(np.clip(rng.normal(120.0 * load_factor, 25.0), 10.0, 350.0)), 2),
            "UL Data Volume (GB)": round(float(np.clip(rng.normal(22.0 * load_factor, 5.0), 2.0, 80.0)), 2),
            "RACH_Success_Rate(%)": round(float(np.clip(rng.normal(98.8 - 0.3 * load_factor, 0.5), 91.0, 100.0)), 3),
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic BTS KPI CSV data.")
    parser.add_argument("--out", default="data/synthetic_bts.csv", help="Output CSV path")
    parser.add_argument("--sites", type=int, default=180, help="Number of synthetic BTS rows")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = make_synthetic_bts(n_sites=args.sites, seed=args.seed)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} synthetic BTS rows to {out}")


if __name__ == "__main__":
    main()

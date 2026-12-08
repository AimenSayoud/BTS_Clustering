import type { ProjectConfig } from '@/types/project';

export const PROJECT: ProjectConfig = {
  slug: 'BTS_Clustering',
  name: 'BTS_Clustering',
  badgeText: 'M.Sc. HPC Pipeline · CI Verified',
  domainKicker: 'HIGH PERFORMANCE COMPUTING · DASK DISTRIBUTED · TELECOM SPATIAL ANALYTICS',
  headline: 'Parallel spatial and KPI clustering for cellular base-station planning on Dask.',
  summary:
    'Distributed Python/Dask clustering architecture developed for an M.Sc. thesis in High Performance Computing (USTHB, 2025), combining K-Means and Hierarchical clustering with Silhouette, Davies-Bouldin, and Calinski-Harabasz diagnostics over geospatial telecom features.',
  problemStatement:
    'Grouping cellular base transceiver stations (BTS) for regional network planning and maintenance optimization combines geographic coordinates with noisy radio-reliability and traffic KPIs—making multi-parameter grid search slow on single-process scripts.',
  solutionOverview:
    'Modular pipeline separating schema-mapped ingestion (`src/data`), radio/spatial feature engineering (`src/features`), clustering & internal validity indices (`src/clustering`), and Dask distributed cluster execution (`src/dask_parallel`). Ships with a deterministic synthetic BTS generator so every benchmark runs reproducibly without proprietary operator logs.',
  repoUrl: 'https://github.com/AimenSayoud/BTS_Clustering',
  ciBadgeUrl: 'https://github.com/AimenSayoud/BTS_Clustering/actions/workflows/ci.yml/badge.svg',
  ciRunUrl: 'https://github.com/AimenSayoud/BTS_Clustering/actions',
  licenseLabel: 'MIT License',
  hasCitation: true,
  heroMedia: {
    src: '/screenshots/bts-synthetic-benchmark.svg',
    alt: 'BTS_Clustering MPI/OpenMP/CUDA parallel clustering speedup benchmark',
    caption: 'Parallel cellular base-station clustering across MPI, OpenMP & CUDA',
    meta: 'HPC · Parallel Speedup',
  },
  theme: {
    accentLight: '#0e7490',
    accentDark: '#22d3ee',
    accentSoftLight: '#cffafe',
    accentSoftDark: '#0e2c36',
    accentInkLight: '#ffffff',
    accentInkDark: '#051c24',
    signalLight: '#4338ca',
    signalDark: '#818cf8',
  },
  metrics: [
    { label: 'Execution Engine', value: 'Dask Distributed', note: 'Delayed graphs & worker pool' },
    { label: 'Clustering Family', value: 'K-Means · Hier.', note: 'Batched parameter sweeps' },
    { label: 'Quality Indices', value: 'Sil · DB · CH', note: 'Multi-metric internal scoring' },
    { label: 'Reproducibility', value: 'Synthetic BTS', note: 'Zero proprietary CSV leakage' },
  ],
  pipelineCaption:
    'End-to-end HPC workflow from schema-validated BTS telemetry through feature composites and Dask-parallel clustering sweeps.',
  pipelineStages: [
    { step: '01', title: 'Data & Clean', subtitle: 'src/data/', detail: 'Outlier clip & imputation' },
    { step: '02', title: 'KPI Features', subtitle: 'src/features/', detail: 'Density & reliability vec' },
    { step: '03', title: 'Dask Sweep', subtitle: 'src/dask_parallel/', detail: 'Parallel K-Means & partition', accent: true },
    { step: '04', title: 'Validation', subtitle: 'src/clustering/', detail: 'Sil · DB · CH scoring' },
  ],
  modules: [
    { path: 'src/dask_parallel/', role: 'Dask distributed cluster manager, batched parameter search, parallel K-Means & geospatial partitioning', stack: 'Dask · Distributed' },
    { path: 'src/clustering/', role: 'K-Means and Hierarchical clustering with Silhouette, Davies-Bouldin & Calinski-Harabasz evaluation', stack: 'scikit-learn · SciPy' },
    { path: 'src/features/', role: 'Radio reliability composites, geospatial density features, and throughput/traffic metrics', stack: 'Pandas · NumPy' },
    { path: 'src/data/', role: 'Schema-mapped loading, outlier clipping, missing-value imputation, and incremental batching', stack: 'Python · YAML' },
    { path: 'scripts/generate_synthetic_bts.py', role: 'Deterministic synthetic BTS network generator enabling public benchmarking & hermetic CI', stack: 'Python · pytest' },
  ],
  decisions: [
    {
      title: 'Zero proprietary operator data in public git',
      rationale:
        'Real cellular operator logs and raw site coordinates are intentionally excluded for confidentiality; `scripts/generate_synthetic_bts.py` reproduces realistic multi-zone coordinates and KPIs so anyone can run the entire pipeline.',
    },
    {
      title: 'Graceful local-to-cluster execution fallback',
      rationale:
        'The Dask layer supports both distributed scheduler clusters and lightweight local delayed execution, ensuring identical code runs in GitHub Actions CI and on multi-node HPC workstations.',
    },
    {
      title: 'Triangulating cluster quality across three indices',
      rationale:
        'Instead of relying on inertia alone, every parameter sweep evaluates Silhouette (higher better), Davies-Bouldin (lower better), and Calinski-Harabasz (higher better) simultaneously.',
    },
    {
      title: 'YAML-driven experiment configuration',
      rationale:
        'Feature weights, KPI column mappings, Dask worker budgets, and cluster parameter grids live in `config/`, making experiments repeatable without editing source code.',
    },
  ],
  stack: ['Python', 'Dask', 'Dask Distributed', 'scikit-learn', 'NumPy', 'Pandas', 'SciPy', 'YAML', 'pytest', 'GitHub Actions'],
  quickstartCommands: [
    'git clone https://github.com/AimenSayoud/BTS_Clustering.git && cd BTS_Clustering',
    'python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt',
    'python scripts/generate_synthetic_bts.py --out data/synthetic_bts.csv --sites 250',
    'PYTHONPATH=. pytest -q',
  ],
  screenshots: [
    {
      src: '/screenshots/bts-synthetic-benchmark.svg',
      title: 'Synthetic BTS Spatial Partitioning & K-Sweep Output',
      caption: 'Deterministic benchmark output generated directly from scripts/generate_synthetic_bts.py (180 synthetic sites, zero proprietary operator logs).',
    },
  ],
  labTitle: 'Synthetic BTS Spatial Partitioning & K-Sweep Simulator',
  labSubtitle: 'Client-side deterministic K-Means sweep over 48 synthetic BTS towers computing live Silhouette & Davies-Bouldin indices.',
};

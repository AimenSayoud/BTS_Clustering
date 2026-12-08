'use client';

import { useMemo, useState } from 'react';

interface Point {
  x: number;
  y: number;
  load: number;
}

// Deterministic synthetic 4-zone BTS topology (48 stations) mirroring generate_synthetic_bts.py
const SYNTHETIC_SITES: Point[] = (() => {
  const centers = [
    { cx: 105, cy: 62, spread: 34 },
    { cx: 345, cy: 58, spread: 38 },
    { cx: 145, cy: 158, spread: 36 },
    { cx: 355, cy: 155, spread: 32 },
  ];
  const pts: Point[] = [];
  let seed = 42;
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) % 4294967296;
    return seed / 4294967296;
  };
  for (const c of centers) {
    for (let i = 0; i < 12; i++) {
      pts.push({
        x: Math.max(24, Math.min(436, c.cx + (rand() - 0.5) * 2 * c.spread)),
        y: Math.max(22, Math.min(198, c.cy + (rand() - 0.5) * 2 * c.spread)),
        load: 0.4 + rand() * 0.6,
      });
    }
  }
  return pts;
})();

const COLORS = ['#0e7490', '#4338ca', '#b45309', '#047857', '#be185d'];

function dist(a: { x: number; y: number }, b: { x: number; y: number }) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function runDeterministicKMeans(points: Point[], k: number) {
  // Deterministic evenly-spaced initial centroids
  const centroids = Array.from({ length: k }, (_, idx) => {
    const p = points[Math.floor((idx * points.length) / k)];
    return { x: p.x, y: p.y };
  });
  let labels = new Array<number>(points.length).fill(0);

  for (let iter = 0; iter < 15; iter++) {
    labels = points.map((p) => {
      let best = 0;
      let bestD = Infinity;
      centroids.forEach((c, ci) => {
        const d = dist(p, c);
        if (d < bestD) {
          bestD = d;
          best = ci;
        }
      });
      return best;
    });

    for (let ci = 0; ci < k; ci++) {
      const members = points.filter((_, idx) => labels[idx] === ci);
      if (members.length > 0) {
        centroids[ci] = {
          x: members.reduce((s, m) => s + m.x, 0) / members.length,
          y: members.reduce((s, m) => s + m.y, 0) / members.length,
        };
      }
    }
  }

  // Compute Silhouette score
  let silSum = 0;
  for (let i = 0; i < points.length; i++) {
    const ci = labels[i];
    const same = points.filter((_, j) => j !== i && labels[j] === ci);
    const a = same.length ? same.reduce((s, p) => s + dist(points[i], p), 0) / same.length : 0;
    let b = Infinity;
    for (let other = 0; other < k; other++) {
      if (other === ci) continue;
      const othPts = points.filter((_, j) => labels[j] === other);
      if (othPts.length) {
        const avg = othPts.reduce((s, p) => s + dist(points[i], p), 0) / othPts.length;
        if (avg < b) b = avg;
      }
    }
    silSum += b === Infinity ? 0 : (b - a) / Math.max(a, b);
  }
  const silhouette = silSum / points.length;

  // Compute Davies-Bouldin index
  const scatters = centroids.map((c, ci) => {
    const members = points.filter((_, idx) => labels[idx] === ci);
    return members.length ? members.reduce((s, p) => s + dist(p, c), 0) / members.length : 0;
  });
  let dbSum = 0;
  for (let i = 0; i < k; i++) {
    let maxR = 0;
    for (let j = 0; j < k; j++) {
      if (i === j) continue;
      const d = Math.max(1e-6, dist(centroids[i], centroids[j]));
      maxR = Math.max(maxR, (scatters[i] + scatters[j]) / d);
    }
    dbSum += maxR;
  }
  const daviesBouldin = dbSum / k;

  return { labels, centroids, silhouette, daviesBouldin };
}

export function InteractiveLab() {
  const [k, setK] = useState(4);

  const result = useMemo(() => runDeterministicKMeans(SYNTHETIC_SITES, k), [k]);

  return (
    <div className="lab-card">
      <div className="lab-tabs" role="group" aria-label="Select cluster count k">
        {[2, 3, 4, 5].map((val) => (
          <button
            key={val}
            type="button"
            className={`lab-tab ${k === val ? 'active' : ''}`}
            onClick={() => setK(val)}
          >
            Dask Sweep: k = {val} {val === 4 ? '(Optimal)' : ''}
          </button>
        ))}
      </div>

      <div className="lab-grid">
        <div className="lab-panel">
          <svg viewBox="0 0 460 220" style={{ width: '100%', height: 'auto', display: 'block' }} role="img" aria-label={`Synthetic spatial BTS clustering map for k=${k}`}>
            {/* Subtle spatial grid */}
            {[90, 180, 270, 360].map((gx) => (
              <line key={gx} x1={gx} y1={10} x2={gx} y2={210} stroke="var(--border)" strokeOpacity="0.6" />
            ))}
            {[55, 110, 165].map((gy) => (
              <line key={gy} x1={10} y1={gy} x2={450} y2={gy} stroke="var(--border)" strokeOpacity="0.6" />
            ))}

            {/* Edges from BTS sites to assigned cluster centroid */}
            {SYNTHETIC_SITES.map((pt, idx) => {
              const cid = result.labels[idx];
              const c = result.centroids[cid];
              return (
                <line
                  key={`e-${idx}`}
                  x1={pt.x}
                  y1={pt.y}
                  x2={c.x}
                  y2={c.y}
                  stroke={COLORS[cid % COLORS.length]}
                  strokeOpacity="0.28"
                  strokeWidth="1.1"
                />
              );
            })}

            {/* BTS nodes */}
            {SYNTHETIC_SITES.map((pt, idx) => {
              const cid = result.labels[idx];
              return (
                <circle
                  key={`p-${idx}`}
                  cx={pt.x}
                  cy={pt.y}
                  r={3.2 + pt.load * 2.4}
                  fill={COLORS[cid % COLORS.length]}
                  opacity="0.88"
                />
              );
            })}

            {/* Centroid markers */}
            {result.centroids.map((c, ci) => (
              <g key={`c-${ci}`}>
                <circle cx={c.x} cy={c.y} r="7.5" fill="var(--surface)" stroke={COLORS[ci % COLORS.length]} strokeWidth="2.4" />
                <text x={c.x} y={c.y + 3.5} textAnchor="middle" style={{ fontSize: '9px', fontFamily: 'var(--font-mono)', fontWeight: 700, fill: 'var(--ink)' }}>
                  {ci + 1}
                </text>
              </g>
            ))}
          </svg>
        </div>

        <div className="lab-panel">
          <p className="eyebrow" style={{ marginBottom: '0.4rem' }}>
            LIVE INTERNAL VALIDITY METRICS (SYNTHETIC)
          </p>
          <div className="lab-kv-grid" style={{ marginTop: 0 }}>
            <div className="lab-kv">
              <span>Partitions (k)</span>
              <strong>{k} Zones</strong>
            </div>
            <div className="lab-kv">
              <span>Silhouette (↑)</span>
              <strong>{result.silhouette.toFixed(3)}</strong>
            </div>
            <div className="lab-kv">
              <span>Davies-Bouldin (↓)</span>
              <strong>{result.daviesBouldin.toFixed(3)}</strong>
            </div>
            <div className="lab-kv">
              <span>Synthetic Sites</span>
              <strong>{SYNTHETIC_SITES.length} BTS</strong>
            </div>
          </div>

          <p className="body-prose" style={{ marginTop: '1rem', fontSize: '0.88rem' }}>
            In `src/dask_parallel/`, each candidate <code>k</code> and feature-weight combination is dispatched as an independent `dask.delayed` task across worker cores, comparing K-Means and Hierarchical partitions via Silhouette, Davies-Bouldin, and Calinski-Harabasz scores.
          </p>
          <p className="muted-copy" style={{ fontSize: '0.8rem', marginTop: '0.65rem' }}>
            Notice how <strong>k = 4</strong> maximizes Silhouette and minimizes Davies-Bouldin on this 4-zone synthetic BTS layout, while over- or under-partitioning degrades both scores.
          </p>
        </div>
      </div>
    </div>
  );
}

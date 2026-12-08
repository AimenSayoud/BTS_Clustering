'use client';

import type { PipelineStage } from '@/types/project';

interface ArchitectureFlowProps {
  stages: PipelineStage[];
  caption: string;
}

export function ArchitectureFlow({ stages, caption }: ArchitectureFlowProps) {
  const count = stages.length;
  const boxW = 166;
  const gap = 26;
  const padX = 16;
  const width = padX * 2 + count * boxW + Math.max(0, count - 1) * gap;
  const height = 164;

  return (
    <figure className="arch-figure">
      <div className="arch-scroll">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="arch-svg"
          role="img"
          aria-label={caption}
        >
          <defs>
            <marker
              id="stage-arrow"
              viewBox="0 0 10 10"
              refX="8"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              orient="auto-start-reverse"
            >
              <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--accent)" />
            </marker>
          </defs>

          {stages.map((s, idx) => {
            const x = padX + idx * (boxW + gap);
            const y = 20;
            const h = 122;
            const cx = x + boxW / 2;

            return (
              <g key={s.step}>
                <rect
                  x={x}
                  y={y}
                  width={boxW}
                  height={h}
                  rx="8"
                  className={s.accent ? 'svg-box-accent' : 'svg-box'}
                />
                <text
                  x={cx}
                  y={y + 24}
                  textAnchor="middle"
                  className={s.accent ? 'svg-kicker-accent' : 'svg-kicker'}
                >
                  STAGE {s.step}
                </text>
                <text x={cx} y={y + 52} textAnchor="middle" className="svg-title">
                  {s.title}
                </text>
                <text x={cx} y={y + 76} textAnchor="middle" className="svg-sub-strong">
                  {s.subtitle}
                </text>
                <text x={cx} y={y + 100} textAnchor="middle" className="svg-sub">
                  {s.detail}
                </text>

                {idx < count - 1 && (
                  <path
                    d={`M ${x + boxW + 2} ${y + h / 2} L ${x + boxW + gap - 4} ${y + h / 2}`}
                    className="svg-edge"
                    markerEnd="url(#stage-arrow)"
                  />
                )}
              </g>
            );
          })}
        </svg>
      </div>
      <figcaption className="arch-caption">{caption}</figcaption>
    </figure>
  );
}

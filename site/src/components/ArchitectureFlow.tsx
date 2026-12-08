'use client';

import type { PipelineStage } from '@/types/project';

interface ArchitectureFlowProps {
  stages: PipelineStage[];
  caption: string;
}

export function ArchitectureFlow({ stages, caption }: ArchitectureFlowProps) {
  return (
    <figure className="arch-figure">
      <ol className="arch-grid" aria-label="System pipeline stages">
        {stages.map((s) => (
          <li key={s.step} className={`arch-node ${s.accent ? 'accent' : ''}`}>
            <span className="arch-step">Stage {s.step}</span>
            <h3 className="arch-title">{s.title}</h3>
            <p className="arch-sub">{s.subtitle}</p>
            <p className="arch-detail">{s.detail}</p>
          </li>
        ))}
      </ol>
      {caption && <figcaption className="arch-caption">{caption}</figcaption>}
    </figure>
  );
}

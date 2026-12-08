'use client';

import type { ReactNode } from 'react';
import { useEffect, useState } from 'react';
import {
  ArrowUpRight,
  Check,
  Copy,
  Database,
  FileText,
  GitBranch,
  Layers,
  Moon,
  Sun,
  Terminal,
} from 'lucide-react';
import type { ProjectConfig } from '@/types/project';
import { ArchitectureFlow } from './ArchitectureFlow';
import { InteractiveLab } from './InteractiveLab';
import { ScreenshotGallery } from './ScreenshotGallery';

type ThemePref = 'system' | 'light' | 'dark';

export interface CustomShowcaseSection {
  id: string;
  navLabel: string;
  title: string;
  subtitle?: string;
  content: ReactNode;
}

interface ShowcasePageProps {
  project: ProjectConfig;
  /** Optional bespoke visual in the right column of the hero (map, live preview, chart). */
  heroVisual?: ReactNode;
  /** Optional full-width bespoke workbench replacing the default <InteractiveLab />. */
  workbench?: ReactNode;
  /** Optional custom data/results explorer rendered in the Data & Figures band. */
  dataSlot?: ReactNode;
  /** Optional additional project-specific sections inserted cleanly into the page & nav. */
  extraSections?: CustomShowcaseSection[];
}

export function ShowcasePage({
  project,
  heroVisual,
  workbench,
  dataSlot,
  extraSections = [],
}: ShowcasePageProps) {
  const [theme, setTheme] = useState<ThemePref>('system');
  const [copiedCmd, setCopiedCmd] = useState(false);

  const basePath = process.env.NEXT_PUBLIC_BASE_PATH ?? '';

  useEffect(() => {
    const saved = window.localStorage.getItem(`theme-${project.slug}`);
    if (saved === 'light' || saved === 'dark') {
      setTheme(saved);
    }
  }, [project.slug]);

  useEffect(() => {
    const root = document.documentElement;
    if (theme === 'system') {
      root.removeAttribute('data-theme');
      window.localStorage.removeItem(`theme-${project.slug}`);
    } else {
      root.setAttribute('data-theme', theme);
      window.localStorage.setItem(`theme-${project.slug}`, theme);
    }
  }, [theme, project.slug]);

  const cycleTheme = () => {
    setTheme((prev) => (prev === 'system' ? 'dark' : prev === 'dark' ? 'light' : 'system'));
  };

  const copyCommands = async () => {
    try {
      await navigator.clipboard.writeText(project.quickstartCommands.join('\n'));
      setCopiedCmd(true);
      window.setTimeout(() => setCopiedCmd(false), 1800);
    } catch {
      // Clipboard unavailable; ignore
    }
  };

  const resolvedHeroVisual =
    heroVisual ??
    (project.heroMedia ? (
      <figure className="hero-media-frame">
        <div className="hero-media-viewport">
          <img
            src={`${basePath}${project.heroMedia.src}`}
            alt={project.heroMedia.alt}
            className="hero-media-img"
          />
        </div>
        <figcaption className="hero-media-caption">
          <span>{project.heroMedia.caption}</span>
          {project.heroMedia.meta && <span className="hero-media-meta">{project.heroMedia.meta}</span>}
        </figcaption>
      </figure>
    ) : null);

  return (
    <div className="site-shell">
      <a href="#main-content" className="skip-link">
        Skip to content
      </a>

      {/* Minimal Sticky Header */}
      <header className="site-header">
        <div className="header-inner">
          <div className="brand-group">
            <span className="brand-mark" aria-hidden="true" />
            <span className="brand-name">{project.name}</span>
            <span className="badge-pill">{project.badgeText}</span>
          </div>

          <nav className="header-nav" aria-label="Section navigation">
            <a href="#workbench" className="nav-link">
              Workbench
            </a>
            {(project.datasets?.length || project.screenshots.length > 0 || dataSlot) && (
              <a href="#results" className="nav-link">
                Data &amp; Figures
              </a>
            )}
            {extraSections.map((sec) => (
              <a key={sec.id} href={`#${sec.id}`} className="nav-link">
                {sec.navLabel}
              </a>
            ))}
            <a href="#architecture" className="nav-link">
              Architecture
            </a>
            <a href="#quickstart" className="nav-link">
              Reproduce
            </a>
            <a
              href={project.repoUrl}
              target="_blank"
              rel="noreferrer"
              className="btn-header-repo"
            >
              <GitBranch size={14} aria-hidden="true" />
              GitHub
              <ArrowUpRight size={13} aria-hidden="true" />
            </a>
            <button
              type="button"
              className="theme-btn"
              onClick={cycleTheme}
              aria-label={`Color theme: ${theme}. Click to cycle theme.`}
              title={`Theme: ${theme}`}
            >
              {theme === 'dark' ? (
                <Moon size={14} aria-hidden="true" />
              ) : (
                <Sun size={14} aria-hidden="true" />
              )}
              <span className="theme-label">{theme}</span>
            </button>
          </nav>
        </div>
      </header>

      <main id="main-content" className="page-container">
        {/* Hero: Asymmetric split when a hero visual is present */}
        <section className={`hero-section ${resolvedHeroVisual ? 'hero-split' : 'hero-single'}`}>
          <div className="hero-copy">
            <div className="hero-status-row">
              <span className="domain-tag">{project.domainKicker}</span>
              {project.ciBadgeUrl && project.ciRunUrl && (
                <a
                  href={project.ciRunUrl}
                  target="_blank"
                  rel="noreferrer"
                  className="ci-badge-link"
                  aria-label={`GitHub Actions CI status for ${project.name}`}
                >
                  <img src={project.ciBadgeUrl} alt={`${project.name} CI`} height={20} />
                </a>
              )}
              {project.hasCitation && (
                <a
                  href={`${project.repoUrl}/blob/main/CITATION.cff`}
                  target="_blank"
                  rel="noreferrer"
                  className="citation-pill"
                >
                  <FileText size={12} aria-hidden="true" />
                  CITATION.cff
                </a>
              )}
            </div>

            <h1 className="hero-title">{project.headline}</h1>
            <p className="hero-lead">{project.summary}</p>

            <div className="hero-actions">
              <a
                href={project.repoUrl}
                target="_blank"
                rel="noreferrer"
                className="btn-primary"
              >
                <GitBranch size={15} aria-hidden="true" />
                Inspect Repository
                <ArrowUpRight size={15} aria-hidden="true" />
              </a>
              <a href="#workbench" className="btn-secondary">
                <Layers size={15} aria-hidden="true" />
                Open Interactive Workbench
              </a>
              {project.externalCta && (
                <a
                  href={project.externalCta.url}
                  target="_blank"
                  rel="noreferrer"
                  className="btn-ghost"
                >
                  {project.externalCta.label}
                  <ArrowUpRight size={14} aria-hidden="true" />
                </a>
              )}
            </div>
          </div>

          {resolvedHeroVisual && <div className="hero-visual-slot">{resolvedHeroVisual}</div>}
        </section>

        {/* Open Hairline Metrics Strip */}
        <section className="metrics-strip" aria-label="Verified project indicators">
          {project.metrics.map((m) => (
            <div key={m.label} className="metric-cell">
              <span className="metric-label">{m.label}</span>
              <span className="metric-value">{m.value}</span>
              {m.note && <span className="metric-note">{m.note}</span>}
            </div>
          ))}
        </section>

        {/* Personalized Full-Width Project Workbench Slot */}
        <section id="workbench" className="content-section workbench-band" aria-labelledby="lab-heading">
          <div className="section-head">
            <h2 id="lab-heading" className="section-title">
              {project.labTitle}
            </h2>
            <p className="section-subtitle">{project.labSubtitle}</p>
          </div>
          <div className="workbench-canvas">{workbench ?? <InteractiveLab />}</div>
        </section>

        {/* Editorial Problem & Engineering Approach (open columns, no card soup) */}
        <section className="content-section editorial-spread" aria-label="Problem and technical approach">
          <div className="editorial-col">
            <h2 className="editorial-heading">Why this system exists</h2>
            <p className="body-prose">{project.problemStatement}</p>
          </div>
          <div className="editorial-col">
            <h2 className="editorial-heading">How it is engineered</h2>
            <p className="body-prose">{project.solutionOverview}</p>
          </div>
        </section>

        {/* Real Datasets, Results & Visual Figures */}
        {(project.datasets?.length || project.screenshots.length > 0 || dataSlot) && (
          <section id="results" className="content-section" aria-labelledby="results-heading">
            <div className="section-head">
              <h2 id="results-heading" className="section-title">
                Datasets, Results &amp; Figures
              </h2>
              <p className="section-subtitle">
                Verifiable outputs, raw data exports, and publication-grade figures generated directly from the repository.
              </p>
            </div>

            {project.datasets && project.datasets.length > 0 && (
              <div className="dataset-strip-wrap">
                <div className="dataset-strip" role="list" aria-label="Repository datasets">
                  {project.datasets.map((ds) => (
                    <a
                      key={ds.repoPath}
                      href={`${project.repoUrl}/blob/main/${ds.repoPath}`}
                      target="_blank"
                      rel="noreferrer"
                      className="dataset-row"
                      role="listitem"
                    >
                      <div className="dataset-row-main">
                        <Database size={15} className="dataset-icon" aria-hidden="true" />
                        <span className="dataset-name">{ds.name}</span>
                        <span className="dataset-format">{ds.format}</span>
                      </div>
                      <span className="dataset-summary">{ds.summary}</span>
                      <span className="dataset-link-cue">
                        <code>{ds.repoPath}</code>
                        <ArrowUpRight size={13} aria-hidden="true" />
                      </span>
                    </a>
                  ))}
                </div>
              </div>
            )}

            {dataSlot && <div className="custom-data-slot">{dataSlot}</div>}

            {project.screenshots.length > 0 && (
              <div className="gallery-wrap">
                <ScreenshotGallery items={project.screenshots} repoSlug={project.slug} />
              </div>
            )}
          </section>
        )}

        {/* Per-Project Bespoke Sections */}
        {extraSections.map((sec) => (
          <section
            key={sec.id}
            id={sec.id}
            className="content-section"
            aria-labelledby={`${sec.id}-heading`}
          >
            <div className="section-head">
              <h2 id={`${sec.id}-heading`} className="section-title">
                {sec.title}
              </h2>
              {sec.subtitle && <p className="section-subtitle">{sec.subtitle}</p>}
            </div>
            {sec.content}
          </section>
        ))}

        {/* System Architecture & Module Map */}
        <section id="architecture" className="content-section" aria-labelledby="arch-heading">
          <div className="section-head">
            <h2 id="arch-heading" className="section-title">
              Architecture &amp; Codebase Map
            </h2>
            <p className="section-subtitle">{project.pipelineCaption}</p>
          </div>

          <ArchitectureFlow stages={project.pipelineStages} caption="" />

          <div
            className="module-table-wrap"
            tabIndex={0}
            role="region"
            aria-label="Repository module map"
          >
            <table className="module-table">
              <thead>
                <tr>
                  <th scope="col">Module / Path</th>
                  <th scope="col">Responsibility</th>
                  <th scope="col">Stack</th>
                </tr>
              </thead>
              <tbody>
                {project.modules.map((mod) => (
                  <tr key={mod.path}>
                    <td data-label="Module">
                      <code>{mod.path}</code>
                    </td>
                    <td data-label="Responsibility">{mod.role}</td>
                    <td data-label="Stack" className="mono-cell">{mod.stack}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        {/* Engineering Trade-offs (Editorial Index) */}
        <section id="decisions" className="content-section" aria-labelledby="decisions-heading">
          <div className="section-head">
            <h2 id="decisions-heading" className="section-title">
              Engineering Decisions &amp; Trade-offs
            </h2>
          </div>

          <div className="decisions-list">
            {project.decisions.map((d) => (
              <article key={d.title} className="decision-item">
                <h3>{d.title}</h3>
                <p className="body-prose">{d.rationale}</p>
              </article>
            ))}
          </div>
        </section>

        {/* Reproducibility & Stack */}
        <section id="quickstart" className="content-section" aria-labelledby="quickstart-heading">
          <div className="section-head">
            <h2 id="quickstart-heading" className="section-title">
              Reproduce Locally
            </h2>
          </div>

          <div className="reproduce-grid">
            <div className="terminal-card">
              <div className="terminal-bar">
                <span className="terminal-title">
                  <Terminal size={14} aria-hidden="true" /> Shell commands
                </span>
                <button type="button" className="copy-btn" onClick={copyCommands}>
                  {copiedCmd ? (
                    <>
                      <Check size={13} aria-hidden="true" /> Copied
                    </>
                  ) : (
                    <>
                      <Copy size={13} aria-hidden="true" /> Copy
                    </>
                  )}
                </button>
              </div>
              <pre className="terminal-pre">
                <code>{project.quickstartCommands.join('\n')}</code>
              </pre>
            </div>

            <div className="stack-panel">
              <h3 className="stack-heading">Verified Technologies</h3>
              <div className="stack-row">
                {project.stack.map((tech) => (
                  <span key={tech} className="tech-pill">
                    {tech}
                  </span>
                ))}
              </div>
              <p className="license-note">
                Released under <strong>{project.licenseLabel}</strong>. All source code, datasets,
                and automated CI checks live in the public GitHub repository.
              </p>
            </div>
          </div>
        </section>
      </main>

      <footer className="site-footer">
        <div className="footer-inner">
          <span className="footer-brand">
            <strong>{project.name}</strong> — Technical Project Showcase
          </span>
          <div className="footer-links">
            <a href={project.repoUrl} target="_blank" rel="noreferrer">
              Repository
            </a>
            {project.ciRunUrl && (
              <a href={project.ciRunUrl} target="_blank" rel="noreferrer">
                GitHub Actions CI
              </a>
            )}
            <a href="https://github.com/AimenSayoud" target="_blank" rel="noreferrer">
              @AimenSayoud
            </a>
          </div>
        </div>
      </footer>
    </div>
  );
}

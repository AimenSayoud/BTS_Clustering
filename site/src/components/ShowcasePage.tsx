'use client';

import { useEffect, useState } from 'react';
import {
  ArrowUpRight,
  Check,
  CheckCircle2,
  Copy,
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

interface ShowcasePageProps {
  project: ProjectConfig;
}

export function ShowcasePage({ project }: ShowcasePageProps) {
  const [theme, setTheme] = useState<ThemePref>('system');
  const [copiedCmd, setCopiedCmd] = useState(false);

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

  return (
    <div className="site-shell">
      <a href="#main-content" className="skip-link">
        Skip to content
      </a>

      {/* Sticky Project Header */}
      <header className="site-header">
        <div className="header-inner">
          <div className="brand-group">
            <span className="brand-mark" aria-hidden="true" />
            <span className="brand-name">{project.name}</span>
            <span className="badge-pill">{project.badgeText}</span>
          </div>

          <nav className="header-nav" aria-label="Section navigation">
            <a href="#lab" className="nav-link">
              Interactive Lab
            </a>
            <a href="#architecture" className="nav-link">
              Architecture
            </a>
            <a href="#decisions" className="nav-link">
              Trade-offs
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
        {/* Hero */}
        <section className="hero-section">
          <div className="hero-meta-row">
            <p className="eyebrow">{project.domainKicker}</p>
            <div className="hero-badges">
              {project.ciBadgeUrl && project.ciRunUrl && (
                <a
                  href={project.ciRunUrl}
                  target="_blank"
                  rel="noreferrer"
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
              Inspect Source Repository
              <ArrowUpRight size={15} aria-hidden="true" />
            </a>
            <a href="#lab" className="btn-secondary">
              <Layers size={15} aria-hidden="true" />
              Try Interactive Lab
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

          {/* Verified Metrics Ribbon */}
          <div className="metrics-ribbon" aria-label="Verified project indicators">
            {project.metrics.map((m) => (
              <div key={m.label} className="metric-card">
                <span className="metric-label">{m.label}</span>
                <span className="metric-value">{m.value}</span>
                {m.note && <span className="metric-note">{m.note}</span>}
              </div>
            ))}
          </div>
        </section>

        {/* Problem & Approach */}
        <section className="content-section two-col-grid" aria-label="Problem and approach">
          <article className="panel-card">
            <p className="eyebrow">01 // PROBLEM STATEMENT</p>
            <h2 className="panel-heading">Why this system exists</h2>
            <p className="body-prose">{project.problemStatement}</p>
          </article>

          <article className="panel-card">
            <p className="eyebrow">02 // TECHNICAL APPROACH</p>
            <h2 className="panel-heading">How it is engineered</h2>
            <p className="body-prose">{project.solutionOverview}</p>
          </article>
        </section>

        {/* Interactive Browser Lab */}
        <section id="lab" className="content-section" aria-labelledby="lab-heading">
          <div className="section-header">
            <div>
              <p className="eyebrow">03 // INTERACTIVE EXPLORER</p>
              <h2 id="lab-heading" className="section-title">
                {project.labTitle}
              </h2>
            </div>
            <p className="section-note">{project.labSubtitle}</p>
          </div>
          <InteractiveLab />
        </section>

        {/* System Architecture & Module Map */}
        <section id="architecture" className="content-section" aria-labelledby="arch-heading">
          <div className="section-header">
            <div>
              <p className="eyebrow">04 // ARCHITECTURE &amp; MODULES</p>
              <h2 id="arch-heading" className="section-title">
                Pipeline Topology &amp; Codebase Map
              </h2>
            </div>
          </div>

          <ArchitectureFlow stages={project.pipelineStages} caption={project.pipelineCaption} />

          <div className="module-table-wrap">
            <table className="module-table">
              <thead>
                <tr>
                  <th scope="col">Module / Path</th>
                  <th scope="col">Responsibility</th>
                  <th scope="col">Key Stack</th>
                </tr>
              </thead>
              <tbody>
                {project.modules.map((mod) => (
                  <tr key={mod.path}>
                    <td>
                      <code>{mod.path}</code>
                    </td>
                    <td>{mod.role}</td>
                    <td className="mono-cell">{mod.stack}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        {/* Visual Showcase / Screenshots */}
        <section id="gallery" className="content-section" aria-labelledby="gallery-heading">
          <div className="section-header">
            <div>
              <p className="eyebrow">05 // VISUAL ARTIFACTS</p>
              <h2 id="gallery-heading" className="section-title">
                Figures &amp; Interface Captures
              </h2>
            </div>
          </div>
          <ScreenshotGallery items={project.screenshots} repoSlug={project.slug} />
        </section>

        {/* Key Decisions & Trade-offs */}
        <section id="decisions" className="content-section" aria-labelledby="decisions-heading">
          <div className="section-header">
            <div>
              <p className="eyebrow">06 // ENGINEERING RIGOR</p>
              <h2 id="decisions-heading" className="section-title">
                Design Decisions, Trade-offs &amp; Governance
              </h2>
            </div>
          </div>

          <div className="decisions-grid">
            {project.decisions.map((d) => (
              <article key={d.title} className="decision-card">
                <div className="decision-head">
                  <CheckCircle2 size={16} className="accent-icon" aria-hidden="true" />
                  <h3>{d.title}</h3>
                </div>
                <p className="body-prose">{d.rationale}</p>
              </article>
            ))}
          </div>
        </section>

        {/* Reproducibility & Stack */}
        <section id="quickstart" className="content-section" aria-labelledby="quickstart-heading">
          <div className="section-header">
            <div>
              <p className="eyebrow">07 // REPRODUCIBILITY</p>
              <h2 id="quickstart-heading" className="section-title">
                Quickstart &amp; Verified Tech Stack
              </h2>
            </div>
          </div>

          <div className="two-col-grid">
            <div className="terminal-card">
              <div className="terminal-bar">
                <span className="terminal-title">
                  <Terminal size={14} aria-hidden="true" /> Run locally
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

            <div className="panel-card">
              <h3 className="panel-heading">Verified Technologies</h3>
              <div className="stack-row">
                {project.stack.map((tech) => (
                  <span key={tech} className="tech-pill">
                    {tech}
                  </span>
                ))}
              </div>
              <p className="license-note">
                Released under <strong>{project.licenseLabel}</strong>. All figures, schemas, and
                automated verification checks live directly in the GitHub repository.
              </p>
            </div>
          </div>
        </section>
      </main>

      <footer className="site-footer">
        <div className="footer-inner">
          <span className="footer-brand">
            <strong>{project.name}</strong> · Standalone Technical Showcase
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

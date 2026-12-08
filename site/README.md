# Reusable Next.js Project Showcase Template

Static-export (`output: 'export'`) Next.js 15 + React 19 + TypeScript showcase template designed for standalone project websites hosted on GitHub Pages (`https://aimensayoud.github.io/<repo-name>/`).

## Why Standalone Project Sites?

Each CV targets a specific engineering or research track (Earth Observation, Applied ML/CV, HPC/Data, Mobile/Systems). Linking a tailored CV directly to standalone project websites lets reviewers inspect deep architecture, interactive browser labs, verified metrics, and screenshots without cross-field dilution.

## Replicating for a New Project

1. Copy this directory into `<your-repo>/site/`.
2. Edit `src/config/project.ts` with the project's theme palette, verified metrics, pipeline stages, engineering decisions, quickstart commands, and screenshot entries.
3. Optional: customize `src/components/InteractiveLab.tsx` to expose a real browser-runnable interactive demo for the project.
4. Drop screenshots into `site/public/screenshots/` and add `.github/workflows/pages.yml` setting `NEXT_PUBLIC_BASE_PATH: /<repo-name>`.

## Local Development

```bash
npm install
npm run dev
npm run build   # writes static bundle to out/
```

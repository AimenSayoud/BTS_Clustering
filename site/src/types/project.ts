export interface ProjectTheme {
  accentLight: string;
  accentDark: string;
  accentSoftLight: string;
  accentSoftDark: string;
  accentInkLight: string;
  accentInkDark: string;
  signalLight: string;
  signalDark: string;
}

export interface MetricItem {
  label: string;
  value: string;
  note?: string;
}

export interface PipelineStage {
  step: string;
  title: string;
  subtitle: string;
  detail: string;
  accent?: boolean;
}

export interface ModuleItem {
  path: string;
  role: string;
  stack: string;
}

export interface DecisionItem {
  title: string;
  rationale: string;
}

export interface ScreenshotItem {
  src: string;
  title: string;
  caption: string;
}

export interface DatasetArtifact {
  name: string;
  format: string;
  summary: string;
  repoPath: string;
}

export interface HeroMedia {
  src: string;
  alt: string;
  caption: string;
  meta?: string;
}

export interface ProjectConfig {
  slug: string;
  name: string;
  badgeText: string;
  domainKicker: string;
  headline: string;
  summary: string;
  problemStatement: string;
  solutionOverview: string;
  repoUrl: string;
  ciBadgeUrl?: string;
  ciRunUrl?: string;
  licenseLabel: string;
  hasCitation?: boolean;
  externalCta?: {
    label: string;
    url: string;
  };
  heroMedia?: HeroMedia;
  datasets?: DatasetArtifact[];
  theme: ProjectTheme;
  metrics: MetricItem[];
  pipelineCaption: string;
  pipelineStages: PipelineStage[];
  modules: ModuleItem[];
  decisions: DecisionItem[];
  stack: string[];
  quickstartCommands: string[];
  screenshots: ScreenshotItem[];
  labTitle: string;
  labSubtitle: string;
}

import type { Metadata, Viewport } from 'next';
import { PROJECT } from '@/config/project';
import './globals.css';

export const metadata: Metadata = {
  title: `${PROJECT.name} — Technical Showcase`,
  description: PROJECT.summary,
};

export const viewport: Viewport = {
  width: 'device-width',
  initialScale: 1,
  colorScheme: 'light dark',
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  const themeVars = {
    '--accent-light': PROJECT.theme.accentLight,
    '--accent-dark': PROJECT.theme.accentDark,
    '--accent-soft-light': PROJECT.theme.accentSoftLight,
    '--accent-soft-dark': PROJECT.theme.accentSoftDark,
    '--accent-ink-light': PROJECT.theme.accentInkLight,
    '--accent-ink-dark': PROJECT.theme.accentInkDark,
    '--signal-light': PROJECT.theme.signalLight,
    '--signal-dark': PROJECT.theme.signalDark,
  } as React.CSSProperties;

  return (
    <html lang="en" style={themeVars}>
      <head>
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link rel="preconnect" href="https://fonts.gstatic.com" crossOrigin="anonymous" />
        <link
          href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap"
          rel="stylesheet"
        />
      </head>
      <body>{children}</body>
    </html>
  );
}

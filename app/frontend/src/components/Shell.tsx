import { useEffect, useRef, useState, type ReactNode } from 'react';
import { BACKEND, fetchModel, type ModelInfo } from '../api/client';
import type { BandKey } from '../lib/band';
import { useLang, useT, type Lang } from '../i18n';
import { ToggleGroup, ToggleGroupItem } from './ui/toggle-group';
import { Toaster } from './ui/sonner';
import { IconInfo, IconLock } from './icons';

/** ID | EN switch (shadcn ToggleGroup on Radix). */
export function LanguageToggle() {
  const { lang, setLang } = useLang();
  const t = useT();
  return (
    <ToggleGroup
      type="single"
      value={lang}
      onValueChange={(v) => v && setLang(v as Lang)}
      aria-label={t('langToggleLabel')}
    >
      {(['id', 'en'] as const).map((l) => (
        <ToggleGroupItem key={l} value={l} lang={l}>
          {l.toUpperCase()}
        </ToggleGroupItem>
      ))}
    </ToggleGroup>
  );
}

/** Visible on every screen, at the very bottom. */
export function PrivacyLine() {
  const t = useT();
  return (
    <p className="privacy">
      <IconLock />
      <span>{t('privacy')}</span>
    </p>
  );
}

/** Which trained model the server loaded (GET /health); hidden in mock mode and on placeholder scores. */
export function ModelLine() {
  const t = useT();
  const [model, setModel] = useState<ModelInfo | null>(null);
  useEffect(() => {
    const ac = new AbortController();
    fetchModel(ac.signal).then(setModel);
    return () => ac.abort();
  }, []);
  if (!model) return null;
  const name = model.kind === 'lite' ? t('modelLite') : model.experiment;
  return (
    <p className="model-line">
      {t('modelLine')} <span>{name}</span>
    </p>
  );
}

export function MockBanner() {
  const t = useT();
  if (BACKEND !== 'mock') return null;
  return (
    <p className="banner banner--mock" role="note">
      <IconInfo />
      <span>{t('mockBanner')}</span>
    </p>
  );
}

/** The backend marks every response "dummy_scorer" until the trained model is plugged in. */
export function DummyBanner({ show }: { show: boolean }) {
  const t = useT();
  if (!show) return null;
  return (
    <p className="banner" role="note">
      <IconInfo />
      <span>{t('dummyBanner')}</span>
    </p>
  );
}

function Logo() {
  return (
    <svg width="28" height="28" viewBox="0 0 30 30" aria-hidden="true" focusable="false">
      <rect x="1.2" y="1.2" width="27.6" height="27.6" rx="9" fill="var(--rose)" stroke="var(--ink)" strokeWidth="2.4" />
      <g fill="var(--ink)">
        <rect x="7" y="12" width="3" height="6" rx="1.5" />
        <rect x="11.5" y="8" width="3" height="14" rx="1.5" />
        <rect x="16" y="10.5" width="3" height="9" rx="1.5" />
        <rect x="20.5" y="13" width="3" height="4" rx="1.5" />
      </g>
    </svg>
  );
}

/** Marks the page with the current band (kept for styling hooks; the old background glows are gone). */
export function useGlowBand(band: BandKey | null) {
  useEffect(() => {
    document.body.dataset.band = band ?? '';
    return () => {
      document.body.dataset.band = '';
    };
  }, [band]);
}

export function AppShell({ children, onHome }: { children: ReactNode; onHome: () => void }) {
  const t = useT();
  return (
    <div className="app">
      <header className="nav">
        <button type="button" className="brand" onClick={onHome} aria-label={t('backHome')}>
          <Logo />
          <span>{t('appName')}</span>
        </button>
        <LanguageToggle />
      </header>
      <main className="main">
        <MockBanner />
        {children}
      </main>
      <footer className="foot">
        <ModelLine />
        <PrivacyLine />
      </footer>
      <Toaster />
    </div>
  );
}

/** Action bar that sticks to the bottom of the screen while the content scrolls. */
export function BottomBar({ children }: { children: ReactNode }) {
  return (
    <div className="bottom">
      <div className="bottom__in">{children}</div>
    </div>
  );
}

/** One screen: moves keyboard and screen-reader focus to its heading when it appears. */
export function Screen({
  title,
  children,
  className = '',
  hideTitle = false,
}: {
  title: string;
  children: ReactNode;
  className?: string;
  hideTitle?: boolean;
}) {
  const ref = useRef<HTMLHeadingElement>(null);
  useEffect(() => {
    window.scrollTo(0, 0);
    ref.current?.focus({ preventScroll: true });
  }, []);
  return (
    <section className={`screen ${className}`.trim()}>
      <h1 ref={ref} tabIndex={-1} className={hideTitle ? 'visually-hidden' : 'title'}>
        {title}
      </h1>
      {children}
    </section>
  );
}

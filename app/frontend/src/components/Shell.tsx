import { useEffect, useRef, type ReactNode } from 'react';
import { BACKEND } from '../api/client';
import { useLang, useT } from '../i18n';
import { IconInfo, IconLock } from './icons';

export function LanguageToggle() {
  const { lang, setLang } = useLang();
  const t = useT();
  return (
    <div className="lang" role="group" aria-label={t('langToggleLabel')}>
      {(['id', 'en'] as const).map((l) => (
        <button
          key={l}
          type="button"
          className="lang__btn"
          aria-pressed={lang === l}
          lang={l}
          onClick={() => setLang(l)}
        >
          {l.toUpperCase()}
        </button>
      ))}
    </div>
  );
}

/** Visible on every screen. */
export function PrivacyLine() {
  const t = useT();
  return (
    <p className="privacy">
      <IconLock />
      <span>{t('privacy')}</span>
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
    <p className="banner banner--dummy" role="note">
      <IconInfo />
      <span>{t('dummyBanner')}</span>
    </p>
  );
}

export function AppShell({ children }: { children: ReactNode }) {
  const t = useT();
  return (
    <div className="app">
      <header className="header">
        <p className="brand">{t('appName')}</p>
        <LanguageToggle />
      </header>
      <PrivacyLine />
      <MockBanner />
      <main className="main">{children}</main>
    </div>
  );
}

/** One screen: moves keyboard and screen-reader focus to its heading when it appears. */
export function Screen({
  title,
  children,
  className = '',
}: {
  title: string;
  children: ReactNode;
  className?: string;
}) {
  const ref = useRef<HTMLHeadingElement>(null);
  useEffect(() => {
    window.scrollTo(0, 0);
    ref.current?.focus({ preventScroll: true });
  }, []);
  return (
    <section className={`screen ${className}`.trim()}>
      <h1 ref={ref} tabIndex={-1} className="screen__title">
        {title}
      </h1>
      {children}
    </section>
  );
}

import { useEffect, useRef, useState, type ReactNode } from 'react';
import { BACKEND, fetchModel, type ModelInfo } from '../api/client';
import { useLang, useT } from '../i18n';
import { IconInfo, IconLock, IconMoon, IconSun } from './icons';

const THEME_KEY = 'ceksuara.theme'; // same key as the inline script in index.html
type Theme = 'light' | 'dark';

function savedTheme(): Theme | null {
  try {
    const v = localStorage.getItem(THEME_KEY);
    return v === 'light' || v === 'dark' ? v : null;
  } catch {
    return null;
  }
}

/** Light/dark switch. Follows the system setting until the user picks one. */
export function ThemeToggle() {
  const t = useT();
  const [theme, setTheme] = useState<Theme>(() =>
    document.documentElement.dataset.theme === 'dark' ? 'dark' : 'light',
  );

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);

  useEffect(() => {
    const mq = matchMedia('(prefers-color-scheme: dark)');
    const onChange = (e: MediaQueryListEvent) => {
      if (!savedTheme()) setTheme(e.matches ? 'dark' : 'light');
    };
    mq.addEventListener('change', onChange);
    return () => mq.removeEventListener('change', onChange);
  }, []);

  const next: Theme = theme === 'dark' ? 'light' : 'dark';
  const label = t(next === 'dark' ? 'themeToDark' : 'themeToLight');
  return (
    <button
      type="button"
      className="iconbtn"
      aria-label={label}
      title={label}
      onClick={() => {
        try {
          localStorage.setItem(THEME_KEY, next);
        } catch {
          /* storage blocked: the pick lasts for this visit only */
        }
        setTheme(next);
      }}
    >
      {theme === 'dark' ? <IconSun /> : <IconMoon />}
    </button>
  );
}

/** iOS-style segmented control: ID | EN. */
export function LanguageToggle() {
  const { lang, setLang } = useLang();
  const t = useT();
  return (
    <div className="seg" role="group" aria-label={t('langToggleLabel')}>
      {(['id', 'en'] as const).map((l) => (
        <button
          key={l}
          type="button"
          className="seg__btn"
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
    <p className="banner banner--dummy" role="note">
      <IconInfo />
      <span>{t('dummyBanner')}</span>
    </p>
  );
}

function Logo() {
  return (
    <svg width="30" height="30" viewBox="0 0 30 30" aria-hidden="true" focusable="false">
      <defs>
        <linearGradient id="logo-g" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="#0b5a4a" />
          <stop offset="1" stopColor="#c8372d" />
        </linearGradient>
      </defs>
      <rect width="30" height="30" rx="8" fill="url(#logo-g)" />
      <g fill="#fff">
        <rect x="7" y="12" width="2.6" height="6" rx="1.3" />
        <rect x="11.5" y="8" width="2.6" height="14" rx="1.3" />
        <rect x="16" y="10.5" width="2.6" height="9" rx="1.3" />
        <rect x="20.5" y="13" width="2.6" height="4" rx="1.3" />
      </g>
    </svg>
  );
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
        <div className="nav__end">
          <ThemeToggle />
          <LanguageToggle />
        </div>
      </header>
      <main className="main">
        <PrivacyLine />
        <ModelLine />
        <MockBanner />
        {children}
      </main>
    </div>
  );
}

/** Frosted action bar fixed to the bottom of the screen. */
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

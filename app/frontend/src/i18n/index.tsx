import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from 'react';
import { en, id, type Key } from './strings';

export type Lang = 'id' | 'en';
export type TFn = (key: Key, vars?: Record<string, string | number>) => string;

interface Ctx {
  lang: Lang;
  setLang: (l: Lang) => void;
  t: TFn;
}

const LangContext = createContext<Ctx | null>(null);
const STORAGE_KEY = 'ceksuara.lang';

function initialLang(): Lang {
  try {
    const stored = localStorage.getItem(STORAGE_KEY);
    if (stored === 'id' || stored === 'en') return stored;
  } catch {
    /* storage blocked: fall back to the default */
  }
  return 'id'; // Bahasa Indonesia is the default
}

export function LangProvider({ children }: { children: ReactNode }) {
  const [lang, setLangState] = useState<Lang>(initialLang);

  const setLang = useCallback((l: Lang) => {
    setLangState(l);
    try {
      localStorage.setItem(STORAGE_KEY, l);
    } catch {
      /* ignore */
    }
  }, []);

  useEffect(() => {
    document.documentElement.lang = lang;
    document.title = id.appName;
  }, [lang]);

  const t = useCallback<TFn>(
    (key, vars) => {
      let s: string = (lang === 'id' ? id : en)[key];
      if (vars) for (const [k, v] of Object.entries(vars)) s = s.replaceAll(`{${k}}`, String(v));
      return s;
    },
    [lang],
  );

  const value = useMemo(() => ({ lang, setLang, t }), [lang, setLang, t]);
  return <LangContext.Provider value={value}>{children}</LangContext.Provider>;
}

function useCtx(): Ctx {
  const c = useContext(LangContext);
  if (!c) throw new Error('LangProvider is missing');
  return c;
}

export function useT(): TFn {
  return useCtx().t;
}

export function useLang(): { lang: Lang; setLang: (l: Lang) => void } {
  const { lang, setLang } = useCtx();
  return { lang, setLang };
}

/** Display name of a Whisper language code in the current interface language. */
export function useLangName(): (code: string) => string {
  const { lang } = useCtx();
  return (code) => {
    if (code === 'id') return lang === 'id' ? 'Indonesia' : 'Indonesian';
    if (code === 'en') return lang === 'id' ? 'Inggris' : 'English';
    return code.toUpperCase();
  };
}

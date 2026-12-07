import { useEffect, useRef, useState } from 'react';
import { BACKEND, MAX_UPLOAD_MB } from '../api/client';
import type { SampleMeta } from '../api/types';
import { useLang, useLangName, useT } from '../i18n';
import { loadSamples, MOCK_SAMPLES } from '../lib/samples';
import { IconMic, IconUpload } from './icons';
import { Screen } from './Shell';

interface Props {
  onFile: (file: File) => void;
  onRecord: () => void;
  onSample: (sample: SampleMeta) => void;
}

export function Home({ onFile, onRecord, onSample }: Props) {
  const t = useT();
  const { lang } = useLang();
  const langName = useLangName();
  const input = useRef<HTMLInputElement>(null);
  const [samples, setSamples] = useState<SampleMeta[]>([]);

  useEffect(() => {
    let alive = true;
    void loadSamples().then((list) => {
      if (!alive) return;
      // Without local clips, the mock backend still gets three clickable fake samples.
      setSamples(list.length > 0 ? list : BACKEND === 'mock' ? MOCK_SAMPLES : []);
    });
    return () => {
      alive = false;
    };
  }, []);

  return (
    <Screen title={t('homeTitle')} className="home">
      <p className="lead">{t('homeIntro')}</p>

      <div className="actions">
        <button type="button" className="btn btn--primary" onClick={() => input.current?.click()}>
          <IconUpload />
          <span>{t('uploadBtn')}</span>
        </button>
        <input
          ref={input}
          type="file"
          hidden
          accept="audio/*,.m4a,.opus,.ogg,.amr,.3gp,.aac"
          onChange={(e) => {
            const f = e.target.files?.[0];
            e.target.value = '';
            if (f) onFile(f);
          }}
        />
        <p className="hint">{t('uploadHint', { mb: MAX_UPLOAD_MB })}</p>

        <button type="button" className="btn btn--secondary" onClick={onRecord}>
          <IconMic />
          <span>{t('recordBtn')}</span>
        </button>
        <p className="hint">{t('recordHint')}</p>
      </div>

      {samples.length > 0 && (
        <section className="samples" aria-labelledby="samples-h">
          <h2 id="samples-h" className="section-title">
            {t('samplesTitle')}
          </h2>
          <ul className="samples__list">
            {samples.map((s) => (
              <li key={s.id}>
                <button type="button" className="sample" onClick={() => onSample(s)}>
                  <span className="sample__name">{s.title[lang]}</span>
                  <span className="sample__meta">
                    {langName(s.language)}
                    {s.mockOnly ? ` · ${t('sampleMock')}` : ''}
                  </span>
                  <span className="sample__go">{t('sampleTry')}</span>
                </button>
              </li>
            ))}
          </ul>
          <p className="hint">{t('samplesNote')}</p>
        </section>
      )}
    </Screen>
  );
}

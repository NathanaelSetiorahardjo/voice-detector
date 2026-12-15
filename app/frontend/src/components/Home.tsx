import { useEffect, useRef, useState } from 'react';
import { BACKEND, LIVE_MODE, MAX_UPLOAD_MB } from '../api/client';
import type { SampleMeta } from '../api/types';
import { useLang, useLangName, useT } from '../i18n';
import { loadSamples, MOCK_SAMPLES } from '../lib/samples';
import { IconChevron, IconNote, IconUpload } from './icons';
import { Screen } from './Shell';
import type { ScriptKey } from '../lib/wer';

interface Props {
  onFile: (file: File) => void;
  onRecord: () => void;
  onSample: (sample: SampleMeta) => void;
  /** Task 1 transcript test (WER): separate from the deepfake check. */
  onWerTest: (script: ScriptKey) => void;
}

export function Home({ onFile, onRecord, onSample, onWerTest }: Props) {
  const t = useT();
  const { lang } = useLang();
  const langName = useLangName();
  const input = useRef<HTMLInputElement>(null);
  const [samples, setSamples] = useState<SampleMeta[]>([]);
  const [dragging, setDragging] = useState(false);
  const onFileRef = useRef(onFile);
  useEffect(() => {
    onFileRef.current = onFile;
  });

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

  // Drop a file anywhere on the page.
  useEffect(() => {
    let depth = 0;
    const hasFiles = (e: DragEvent) => Array.from(e.dataTransfer?.types ?? []).includes('Files');
    const enter = (e: DragEvent) => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      depth++;
      setDragging(true);
    };
    const leave = () => {
      depth = Math.max(0, depth - 1);
      if (depth === 0) setDragging(false);
    };
    const over = (e: DragEvent) => {
      if (hasFiles(e)) e.preventDefault();
    };
    const drop = (e: DragEvent) => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      depth = 0;
      setDragging(false);
      const f = e.dataTransfer?.files?.[0];
      if (f) onFileRef.current(f);
    };
    window.addEventListener('dragenter', enter);
    window.addEventListener('dragleave', leave);
    window.addEventListener('dragover', over);
    window.addEventListener('drop', drop);
    return () => {
      window.removeEventListener('dragenter', enter);
      window.removeEventListener('dragleave', leave);
      window.removeEventListener('dragover', over);
      window.removeEventListener('drop', drop);
    };
  }, []);

  return (
    <Screen title={t('homeTitle')} className="home">
      <p className="lead">{t(LIVE_MODE === 'upload' ? 'homeIntroClip' : 'homeIntro')}</p>

      <div className="hero">
        <button type="button" className="tile" onClick={() => input.current?.click()}>
          <span className="tico" aria-hidden="true">
            <IconUpload />
          </span>
          <span className="tile__tx">
            <b>{t('uploadShort')}</b>
            <span>{t('uploadHint', { mb: MAX_UPLOAD_MB })}</span>
          </span>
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
        <button type="button" className="tile tile--rec" onClick={onRecord}>
          <span className="tico tico--rec" aria-hidden="true">
            <span className="recdot" />
          </span>
          <span className="tile__tx">
            <b>{t(LIVE_MODE === 'upload' ? 'recordShortClip' : 'recordShort')}</b>
            <span>{t(LIVE_MODE === 'upload' ? 'recordHintClip' : 'recordHint')}</span>
          </span>
        </button>
      </div>

      {samples.length > 0 && (
        <section aria-labelledby="samples-h">
          <h2 id="samples-h" className="hd">
            {t('samplesTitle')}
          </h2>
          <ul className="grp list">
            {samples.map((s) => (
              <li key={s.id}>
                <button type="button" className="row" onClick={() => onSample(s)}>
                  <span className="ic" aria-hidden="true">
                    <IconNote />
                  </span>
                  <span className="row__tx">
                    {s.title[lang]}
                    <small>
                      {langName(s.language)}
                      {s.mockOnly ? ` · ${t('sampleMock')}` : ''}
                    </small>
                  </span>
                  <span className="row__dt">{t('sampleTry')}</span>
                  <span className="chev" aria-hidden="true">
                    <IconChevron />
                  </span>
                </button>
              </li>
            ))}
          </ul>
          <p className="ft">{t('samplesNote')}</p>
        </section>
      )}

      <section className="wertest" aria-labelledby="wertest-h">
        <h2 id="wertest-h" className="wertest__hd">
          <span>{t('werTestTitle')}</span>
          <span className="opt__tag">{t('werTestTag')}</span>
        </h2>
        <p className="wertest__p">{t('werTestBody')}</p>
        <div className="wertest__btns">
          <button type="button" className="wertest__btn" onClick={() => onWerTest('A')}>
            Bahasa Indonesia <span className="opt__tag">{t('scriptA')}</span>
          </button>
          <button type="button" className="wertest__btn" onClick={() => onWerTest('B')}>
            English <span className="opt__tag">{t('scriptB')}</span>
          </button>
        </div>
      </section>

      {dragging && (
        <div className="drop" aria-hidden="true">
          {t('dropHere')}
        </div>
      )}
    </Screen>
  );
}

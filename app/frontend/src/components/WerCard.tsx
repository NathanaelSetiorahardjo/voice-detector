import { useMemo, useState } from 'react';
import { useLang, useT } from '../i18n';
import { SCRIPTS, errorSpans, wordErrorRate, type ScriptKey } from '../lib/wer';

/** WER of the final transcript against the test script that was read (task 1). */
export function WerCard({ script, transcript }: { script: ScriptKey; transcript: string }) {
  const t = useT();
  const { lang } = useLang();
  const r = useMemo(() => wordErrorRate(SCRIPTS[script].text, transcript), [script, transcript]);
  const spans = useMemo(() => errorSpans(r.ops), [r]);
  const [copied, setCopied] = useState(false);
  const pct = (r.wer * 100).toLocaleString(lang === 'id' ? 'id-ID' : 'en-US', {
    minimumFractionDigits: 1,
    maximumFractionDigits: 1,
  });
  const level = r.wer === 0 ? 'werGood0' : r.wer <= 0.1 ? 'werGood' : r.wer <= 0.3 ? 'werMid' : 'werBad';
  const tone = r.wer <= 0.1 ? 'good' : r.wer <= 0.3 ? 'mid' : 'bad';
  const scriptName = t(script === 'A' ? 'scriptA' : 'scriptB');
  const kindName = { S: t('werS'), D: t('werD'), I: t('werI'), mixed: t('werMixed') };
  const formula = `WER = (S + D + I) / N = (${r.s} + ${r.d} + ${r.i}) / ${r.n} = ${pct}%`;

  const copy = async () => {
    const text = [
      `${t('werTitle')}: ${pct}% (${scriptName})`,
      formula,
      `C=${r.c} S=${r.s} D=${r.d} I=${r.i} N=${r.n}`,
      `${t('werColTrans')}: ${transcript}`,
    ].join('\n');
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      /* clipboard blocked: the screenshot still works */
    }
  };

  return (
    <section className="wer" aria-labelledby="wer-h">
      <h2 id="wer-h" className="hd">
        {t('werTitle')}
      </h2>
      <div className="grp pad">
        <div className="wer__top">
          <div className={`wer__big wer__big--${tone}`}>
            {pct}%<small>WER</small>
          </div>
          <div>
            <p className="wer__t">{t(level)}</p>
            <p className="wer__s">{t('werSub', { e: r.errors, n: r.n, script: scriptName })}</p>
          </div>
        </div>
        <div className="wer__chips">
          {(
            [
              ['C', t('werC'), r.c],
              ['S', t('werS'), r.s],
              ['D', t('werD'), r.d],
              ['I', t('werI'), r.i],
            ] as const
          ).map(([k, label, v]) => (
            <div key={k} className={`wer__chip wer__chip--${k}`}>
              <b>{v}</b>
              <span>
                {label} ({k})
              </span>
            </div>
          ))}
        </div>
        <p className="ft">{formula}</p>
        {!transcript.trim() && <p className="ft">{t('werEmpty')}</p>}
      </div>

      <h3 className="hd wer__h3">{t('werAlignTitle')}</h3>
      <div className="grp pad">
        <p className="wer__al" lang={SCRIPTS[script].lang}>
          {r.ops.map(([op, ref, hyp], i) => (
            <span key={i}>
              {op === 'C' && <span>{ref}</span>}
              {op === 'S' && (
                <span className="w w--S" title={`${t('werS')}: ${ref} → ${hyp}`}>
                  <s>{ref}</s> {hyp}
                </span>
              )}
              {op === 'D' && (
                <span className="w w--D" title={t('werD')}>
                  {ref}
                </span>
              )}
              {op === 'I' && (
                <span className="w w--I" title={t('werI')}>
                  {hyp}
                </span>
              )}{' '}
            </span>
          ))}
        </p>
        <p className="wer__legend">
          <span>
            <i className="w--S" /> {t('werS')} (S)
          </span>
          <span>
            <i className="w--D" /> {t('werD')} (D)
          </span>
          <span>
            <i className="w--I" /> {t('werI')} (I)
          </span>
        </p>
      </div>

      <h3 className="hd wer__h3">{t('werErrTitle')}</h3>
      <div className="grp pad">
        <table className="wer__tbl">
          <thead>
            <tr>
              <th>{t('werColScript')}</th>
              <th>{t('werColTrans')}</th>
              <th>{t('werColType')}</th>
            </tr>
          </thead>
          <tbody>
            {spans.length === 0 ? (
              <tr>
                <td colSpan={3}>{t('werNoErr')}</td>
              </tr>
            ) : (
              spans.map((s, i) => (
                <tr key={i}>
                  <td>{s.ref}</td>
                  <td>{s.hyp}</td>
                  <td>{kindName[s.kind]}</td>
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>
      <p className="note">{t('werNote')}</p>
      <button type="button" className="link" onClick={() => void copy()}>
        {copied ? `${t('werCopied')} ✓` : t('werCopy')}
      </button>
    </section>
  );
}

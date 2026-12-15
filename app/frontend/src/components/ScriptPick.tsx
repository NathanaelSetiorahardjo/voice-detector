import { useEffect, useState } from 'react';
import { useT } from '../i18n';
import { SCRIPTS, type ScriptKey } from '../lib/wer';
import { BottomBar, Screen } from './Shell';
import { Button } from './ui/button';

// Task 1 transcript test (WER), started from its own section on Home, apart from the deepfake check:
// show the script, press Start, a 3-2-1 countdown, then the recording screen with the script on top.

/** The script being read, shown above the recording. */
export function ScriptCard({ script }: { script: ScriptKey }) {
  const t = useT();
  return (
    <>
    <p className="modetag">
      <b>{t('werTestShort')}</b> · {t('werTestNotDetect')}
    </p>
    <div className="scriptcard" lang={SCRIPTS[script].lang}>
      <p className="scriptcard__lbl">
        <b>{t(script === 'A' ? 'scriptA' : 'scriptB')}</b> · {t('scriptRead')}
      </p>
      <p className="scriptcard__tx">{SCRIPTS[script].text}</p>
    </div>
    </>
  );
}

/** Shows the script and waits for Start, then counts 3-2-1 before handing over to the recorder. */
export function ScriptReady({ script, onGo, onCancel }: { script: ScriptKey; onGo: () => void; onCancel: () => void }) {
  const t = useT();
  const [count, setCount] = useState<number | null>(null);

  useEffect(() => {
    if (count === null) return;
    if (count === 0) {
      onGo();
      return;
    }
    const id = setTimeout(() => setCount(count - 1), 1000);
    return () => clearTimeout(id);
  }, [count, onGo]);

  return (
    <Screen title={t('readyTitle')} hideTitle className="ready">
      <ScriptCard script={script} />
      <div className="readycard">
        <p className="readycard__t">{t('readyTitle')}</p>
        <p className="readycard__b">{t('readyBody')}</p>
        <Button onClick={() => setCount(3)} disabled={count !== null}>
          {t('readyStart')}
        </Button>
      </div>
      {count !== null && count > 0 && (
        <div className="countdown" role="status" aria-live="assertive">
          <span key={count} className="countdown__n">
            {count}
          </span>
          <span className="countdown__l">{t('countGetReady')}</span>
        </div>
      )}
      <BottomBar>
        <Button variant="outline" onClick={onCancel}>
          {t('pickBack')}
        </Button>
      </BottomBar>
    </Screen>
  );
}

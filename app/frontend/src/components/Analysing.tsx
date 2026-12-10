import { useEffect, useState } from 'react';
import { useT } from '../i18n';
import { IconCheck } from './icons';
import { Spinner } from './ScoreScale';
import { BottomBar, Screen } from './Shell';

const STEPS = ['anStep1', 'anStep2', 'anStep3', 'anStep4'] as const;

/**
 * The four stages of an analysis. The server answers in one piece, so the active stage only
 * advances on a timer until the answer arrives; it is a guide to the stages, not a live meter.
 */
export function StepList({ active, done }: { active: number; done: boolean }) {
  const t = useT();
  return (
    <ol className="grp list steps">
      {STEPS.map((key, i) => {
        const status = done || i < active ? 'done' : i === active ? 'active' : 'pending';
        const label = status === 'done' ? t('anDone') : status === 'active' ? t('anActive') : t('anPending');
        return (
          <li key={key} className={`row step step--${status}`} aria-current={status === 'active' ? 'step' : undefined}>
            <span className="ic step__ic" aria-hidden="true">
              {status === 'done' ? <IconCheck /> : status === 'active' ? <span className="step__pulse" /> : i + 1}
            </span>
            <span className="row__tx">{t(key)}</span>
            <span className="visually-hidden">: {label}</span>
          </li>
        );
      })}
    </ol>
  );
}

interface Props {
  done: boolean;
  /** First stage to show as active (2 = already scoring windows, used after a live recording). */
  startAt?: number;
  onCancel?: () => void;
}

export function AnalysingScreen({ done, startAt = 0, onCancel }: Props) {
  const t = useT();
  const [active, setActive] = useState(startAt);

  useEffect(() => {
    if (done) return;
    const id = setInterval(() => setActive((a) => Math.min(a + 1, 2)), 900);
    return () => clearInterval(id);
  }, [done]);

  return (
    <Screen title={t('anTitle')} className="analysing">
      <div className="ringbox">
        <Spinner />
        <p className="conf">{t('anWait')}</p>
      </div>
      <div role="status" aria-live="polite">
        <StepList active={active} done={done} />
      </div>
      {onCancel && (
        <BottomBar>
          <button type="button" className="btn" onClick={onCancel}>
            {t('anCancel')}
          </button>
        </BottomBar>
      )}
    </Screen>
  );
}

import type { ReactElement } from 'react';
import { MAX_UPLOAD_MB } from '../api/client';
import { useT } from '../i18n';
import {
  IconAlert,
  IconClock,
  IconFileUp,
  IconMicOff,
  IconMute,
  IconNoise,
  IconNoteOff,
  IconWifiOff,
} from './icons';
import { BottomBar, Screen } from './Shell';
import { Button } from './ui/button';

export type ErrorKind =
  | 'too_short'
  | 'too_noisy'
  | 'no_speech'
  | 'too_large'
  | 'unsupported_audio'
  | 'mic_denied'
  | 'mic_unavailable'
  | 'network'
  | 'generic';

/** Maps an API or frontend error code to a screen. Unknown codes become the generic screen. */
export function errorKindOf(code: string): ErrorKind {
  switch (code) {
    case 'too_short':
    case 'no_speech':
    case 'too_large':
    case 'unsupported_audio':
    case 'mic_denied':
    case 'mic_unavailable':
    case 'network':
      return code;
    case 'no_audio':
      return 'too_short';
    default:
      return 'generic';
  }
}

interface Props {
  kind: ErrorKind;
  /** Server message, shown small as a detail for generic errors. */
  detail?: string;
  /** Only for "too noisy": the result already came back, so this just shows it. */
  onAnalyseAnyway?: () => void;
  onBack: () => void;
}

// A line icon per error on a tilted rose tile. Decorative: the title carries the meaning.
const SYMBOL: Record<ErrorKind, () => ReactElement> = {
  too_short: IconClock,
  too_noisy: IconNoise,
  no_speech: IconMute,
  too_large: IconFileUp,
  unsupported_audio: IconNoteOff,
  mic_denied: IconMicOff,
  mic_unavailable: IconMicOff,
  network: IconWifiOff,
  generic: IconAlert,
};

export function ErrorScreen({ kind, detail, onAnalyseAnyway, onBack }: Props) {
  const t = useT();
  const Sym = SYMBOL[kind];
  const copy = ((): { title: string; body: string } => {
    switch (kind) {
      case 'too_short':
        return { title: t('errTooShortTitle'), body: t('errTooShortBody') };
      case 'too_noisy':
        return { title: t('errTooNoisyTitle'), body: t('errTooNoisyBody') };
      case 'no_speech':
        return { title: t('errNoSpeechTitle'), body: t('errNoSpeechBody') };
      case 'too_large':
        return { title: t('errTooLargeTitle'), body: t('errTooLargeBody', { mb: MAX_UPLOAD_MB }) };
      case 'unsupported_audio':
        return { title: t('errUnsupportedTitle'), body: t('errUnsupportedBody') };
      case 'mic_denied':
        return { title: t('errMicTitle'), body: t('errMicDeniedBody') };
      case 'mic_unavailable':
        return { title: t('errMicTitle'), body: t('errMicUnavailableBody') };
      case 'network':
        return { title: t('errNetworkTitle'), body: t('errNetworkBody') };
      default:
        return { title: t('errGenericTitle'), body: t('errGenericBody') };
    }
  })();

  return (
    <Screen title={copy.title} className="error">
      <span className="err__sym" aria-hidden="true">
        <Sym />
      </span>
      <div className="err" role="alert">
        <p className="lead">{copy.body}</p>
        {kind === 'generic' && detail && <p className="ft ft--c">{t('errDetail', { message: detail })}</p>}
      </div>
      <BottomBar>
        {onAnalyseAnyway && (
          <Button variant="outline" onClick={onBack}>
            {t('back')}
          </Button>
        )}
        <Button onClick={onAnalyseAnyway ?? onBack}>{onAnalyseAnyway ? t('analyseAnyway') : t('tryAgain')}</Button>
      </BottomBar>
    </Screen>
  );
}

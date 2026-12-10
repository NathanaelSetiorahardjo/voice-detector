import { useEffect, useRef } from 'react';

const GAP = 5;

/**
 * Voice Memos style waveform for the live recording: newest peaks run up to a red playhead,
 * older ones fade out to the left. Reads the peaks array on every animation frame; it keeps
 * only coarse levels (one number per 50 ms), never audio.
 */
export function LiveWave({ peaks }: { peaks: number[] }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const probe = useRef<HTMLSpanElement>(null);

  useEffect(() => {
    const cv = canvas.current;
    const ctx = cv?.getContext('2d');
    if (!cv || !ctx) return;
    let raf = 0;
    let max = 0.05;
    const draw = () => {
      const r = cv.getBoundingClientRect();
      const d = window.devicePixelRatio || 1;
      if (cv.width !== Math.round(r.width * d) || cv.height !== Math.round(r.height * d)) {
        cv.width = Math.round(r.width * d);
        cv.height = Math.round(r.height * d);
      }
      ctx.setTransform(d, 0, 0, d, 0, 0);
      ctx.clearRect(0, 0, r.width, r.height);
      const W = r.width;
      const H = r.height;
      const st = probe.current ? getComputedStyle(probe.current) : null;
      const red = st?.color ?? '#ff3b30';
      const grey = st?.borderTopColor ?? '#8e8e93';
      const head = W * 0.72;
      const n = Math.ceil(head / GAP);
      const len = peaks.length;
      for (let k = 0; k < n && k < len; k++) max = Math.max(max, peaks[len - 1 - k] ?? 0);
      for (let k = 0; k < n; k++) {
        const i = len - 1 - k;
        if (i < 0) break;
        const a = Math.min(1, (peaks[i] ?? 0) / max);
        const h = Math.max(3, a * H * 0.78);
        ctx.fillStyle = k < 4 ? red : grey;
        ctx.globalAlpha = k < 4 ? 1 : Math.max(0.2, 1 - k / n);
        const x = head - k * GAP;
        ctx.beginPath();
        if (ctx.roundRect) ctx.roundRect(x - 1.5, H / 2 - h / 2, 3, h, 1.5);
        else ctx.rect(x - 1.5, H / 2 - h / 2, 3, h);
        ctx.fill();
      }
      // Baseline dots to the right of the playhead (still to come).
      ctx.globalAlpha = 0.18;
      ctx.fillStyle = grey;
      for (let x = head + GAP; x < W; x += GAP) ctx.fillRect(x - 1.5, H / 2 - 1.5, 3, 3);
      ctx.globalAlpha = 1;
      ctx.fillStyle = red;
      ctx.fillRect(head + 3, 10, 2, H - 20);
      ctx.beginPath();
      ctx.arc(head + 4, 10, 4, 0, Math.PI * 2);
      ctx.fill();
      raf = requestAnimationFrame(draw);
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [peaks]);

  return (
    <div className="grp livewave" aria-hidden="true">
      <canvas ref={canvas} />
      <span ref={probe} className="livewave__probe" />
    </div>
  );
}

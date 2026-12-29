export type StudioTheme = 'day' | 'night';

export const STUDIO_THEME_KEY = 'signsaath.studio.theme';

/** Parses a persisted theme string into the two supported SignSaath studio modes. */
export function parseStudioTheme(value: string | null): StudioTheme {
  return value === 'night' || value === 'night-ink' ? 'night' : 'day';
}

/** Reads the user's persisted Day/Night preference without throwing when storage is blocked. */
export function readStudioTheme(): StudioTheme {
  try {
    return parseStudioTheme(localStorage.getItem(STUDIO_THEME_KEY));
  } catch {
    return 'day';
  }
}

/** Persists the active Day/Night preference cleanly to localStorage. */
export function persistStudioTheme(theme: StudioTheme): void {
  try {
    localStorage.setItem(STUDIO_THEME_KEY, theme);
  } catch {
    /* session-only preference */
  }
}

/** Paints crisp 1:1 physical-pixel photographic matte grain across a full-bleed canvas and cleans up on unmount. */
export function mountStudioGrainCanvas(canvas: HTMLCanvasElement): () => void {
  const ctx = canvas.getContext('2d');
  if (!ctx) return () => {};

  const tile = document.createElement('canvas');
  const tileSize = 256;
  tile.width = tileSize;
  tile.height = tileSize;
  const tctx = tile.getContext('2d');
  if (!tctx) return () => {};

  const img = tctx.createImageData(tileSize, tileSize);
  const data = img.data;
  let seed = 0x51a97a;
  for (let i = 0; i < data.length; i += 4) {
    // Triangular/Gaussian-like fine grain (sub-threshold micro-variation, zero chunky blocks).
    seed = (seed * 1664525 + 1013904223) >>> 0;
    const a = seed / 4294967296;
    seed = (seed * 1664525 + 1013904223) >>> 0;
    const b = seed / 4294967296;
    seed = (seed * 1664525 + 1013904223) >>> 0;
    const c = seed / 4294967296;
    const delta = ((a + b + c) / 3 - 0.5) * 92;
    const v = Math.max(0, Math.min(255, Math.round(128 + delta)));
    data[i] = v;
    data[i + 1] = v;
    data[i + 2] = Math.min(255, v + 2);
    data[i + 3] = 255;
  }
  tctx.putImageData(img, 0, 0);

  const pattern = ctx.createPattern(tile, 'repeat');
  if (!pattern) return () => {};

  let rafId = 0;
  const paint = () => {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.min(3840, Math.round(window.innerWidth * dpr)));
    const h = Math.max(1, Math.min(2400, Math.round(window.innerHeight * dpr)));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = pattern;
    ctx.fillRect(0, 0, w, h);
  };
  const onResize = () => {
    if (rafId) return;
    rafId = window.requestAnimationFrame(() => {
      rafId = 0;
      paint();
    });
  };
  paint();
  window.addEventListener('resize', onResize, { passive: true });
  return () => {
    if (rafId) window.cancelAnimationFrame(rafId);
    window.removeEventListener('resize', onResize);
  };
}

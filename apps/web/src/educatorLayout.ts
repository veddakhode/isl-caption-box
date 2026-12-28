/** Layout preferences contain geometry only, never media, captions, names, or playback. */
export type EduPreset = 'balanced' | 'equal' | 'signer' | 'video' | 'focus' | 'custom';
export type EduArrangement = 'wide' | 'stacked';
export interface EduLayoutChoice { video: number; preset: EduPreset }
export interface EduLayoutPreferences { wide: EduLayoutChoice; stacked: EduLayoutChoice }
export const EDU_LAYOUT_STORAGE_KEY = 'isl-educator-layout-v1';
export const clampShare = (value: number, min: number, max: number) => Math.min(max, Math.max(min, value));
export function defaultEduLayout(): EduLayoutPreferences {
  return { wide: {video:60,preset:'balanced'}, stacked: {video:40,preset:'balanced'} };
}
const PRESETS = new Set<EduPreset>(['balanced','equal','signer','video','focus','custom']);
export function sanitizeLayout(value: unknown): EduLayoutPreferences {
  const defaults = defaultEduLayout();
  if (!value || typeof value !== 'object') return defaults;
  const input = value as Partial<Record<EduArrangement, unknown>>;
  const read = (arrangement: EduArrangement): EduLayoutChoice => {
    const entry = input[arrangement];
    if (!entry || typeof entry !== 'object') return defaults[arrangement];
    const row = entry as Partial<EduLayoutChoice>;
    return typeof row.video === 'number' && Number.isFinite(row.video) && row.preset && PRESETS.has(row.preset)
      ? {video:clampShare(Math.round(row.video),30,70),preset:row.preset} : defaults[arrangement];
  };
  return {wide:read('wide'),stacked:read('stacked')};
}
export function readEduLayout(): EduLayoutPreferences {
  try { return sanitizeLayout(JSON.parse(window.localStorage.getItem(EDU_LAYOUT_STORAGE_KEY) ?? 'null')); }
  catch { return defaultEduLayout(); }
}
export function persistEduLayout(value: EduLayoutPreferences): void {
  try { window.localStorage.setItem(EDU_LAYOUT_STORAGE_KEY,JSON.stringify(sanitizeLayout(value))); }
  catch { /* private/storage-disabled browser: session controls still work */ }
}
export function presetVideoShare(preset: EduPreset, arrangement: EduArrangement, previous: number): number {
  if (preset === 'balanced') return arrangement === 'stacked' ? 40 : 60;
  if (preset === 'equal') return 50;
  if (preset === 'signer') return 35;
  if (preset === 'video') return 70;
  return previous;
}
export function portraitMediaBounds(width: number, hasVideo: boolean): {total:number;min:number;max:number} {
  const videoMin = hasVideo ? 160 : 206;
  const signerMin = Math.max(250, Math.round(width*.72));
  const total = Math.max(videoMin+signerMin+60,Math.min(780,Math.round(width*1.45)));
  return {total,min:Math.max(30,Math.ceil(videoMin/total*100)),max:Math.min(70,Math.floor((total-signerMin)/total*100))};
}

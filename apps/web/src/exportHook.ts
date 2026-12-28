import { parseCaptionPlan } from './planValidation.ts';
import type { CaptionPlan, ISLExportAPI, ISLExportState } from './types.ts';

export interface ExportHookBindings {
  getDuration: () => number;
  getFps: () => number;
  setTime: (t: number) => void;
  loadPlan: (plan: CaptionPlan) => void;
  getState: () => ISLExportState;
}

/**
 * Registers deterministic frame-exact capture hook on window.__ISL_EXPORT_API__
 * for scripts/export_overlay.mjs (Playwright omitBackground: true + FFmpeg alpha).
 */
export function registerExportHook(bindings: ExportHookBindings): () => void {
  const api: ISLExportAPI = {
    get ready() { return bindings.getState().ready; },
    getDuration: () => bindings.getDuration(),
    getFps: () => bindings.getFps(),
    setTime: (t: number) => {
      const clamped = Number.isFinite(t) ? Math.max(0, Math.min(bindings.getDuration(),t)) : 0;
      bindings.setTime(clamped);
    },
    loadPlan: (plan: CaptionPlan) => {
      const validated = parseCaptionPlan(plan);
      if (!validated) throw new Error('Rejected invalid CaptionPlan; previous plan unchanged.');
      bindings.loadPlan(validated);
    },
    getState: () => bindings.getState(),
  };

  window.__ISL_EXPORT_API__ = api;

  return () => {
    if (window.__ISL_EXPORT_API__ === api) {
      delete window.__ISL_EXPORT_API__;
    }
  };
}

export function isExportModeUrl(): boolean {
  if (typeof window === 'undefined') return false;
  const params = new URLSearchParams(window.location.search);
  return params.get('export') === '1' || params.get('export') === 'true';
}

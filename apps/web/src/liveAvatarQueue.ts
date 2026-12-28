import type { CaptionPlan } from './types.ts';
import type { StreamClause } from './useLiveStream.ts';

export type StreamScope = Readonly<{ streamKey: string; generation: number }>;
export type StreamEmissionEvent =
  | { type: 'emitted'; scope: StreamScope; clauses: readonly StreamClause[] }
  | { type: 'clear'; reason: string }
  | { type: 'unavailable'; reason: string };

export type StreamPlanRequest = Readonly<{
  scope: StreamScope;
  clause: StreamClause;
  fps: number;
}>;

export type StreamPlanResult =
  | { kind: 'captured_preview'; plan: unknown; warnings: string[] }
  | { kind: 'text_only'; warnings: string[] }
  | { kind: 'unavailable'; reason: string; retryable: boolean }
  | { kind: 'cancelled' };

export type QueueItem = Readonly<{
  key: string; scope: StreamScope; clause: StreamClause;
  kind: 'captured_preview' | 'text_only';
  plan: CaptionPlan | null; warnings: readonly string[];
}>;

export interface LiveAvatarQueueSnapshot {
  active: QueueItem | null;
  pendingCount: number;
  pendingSeconds: number;
  preparing: boolean;
  paused: boolean;
  halted: string | null;
}

type Job = Readonly<{ key: string; scope: StreamScope; clause: StreamClause; duration: number }>;
type Validator = (value: unknown) => CaptionPlan | null;
type Fetcher = (request: StreamPlanRequest, signal: AbortSignal) => Promise<StreamPlanResult>;
type QueueOptions = { fetchPlan: Fetcher; validatePlan: Validator; maxCount?: number; maxSeconds?: number; fps?: number };

const isNumber = (x: unknown): x is number => typeof x === 'number' && Number.isFinite(x);
const sameScope = (a: StreamScope | null, b: StreamScope) =>
  a?.streamKey === b.streamKey && a.generation === b.generation;
const near = (a: unknown, b: number) => isNumber(a) && Math.abs(a - b) <= 0.001;
const sameList = (a: readonly string[], b: readonly string[]) =>
  a.length === b.length && a.every((v, i) => v === b[i]);

function matchesExactClip(plan: CaptionPlan, clause: StreamClause, fps: number): boolean {
  // The injected full validator checks schema/pose arrays. Independently verify
  // this clip is exactly the requested authoritative cue, not a different plan.
  if (plan.cues.length !== 1 || !plan.frames.length || plan.fps !== fps ||
      !near(plan.duration_sec, clause.end_sec - clause.start_sec) ||
      plan.source_language !== clause.source_language ||
      plan.source_language_label !== clause.source_language_label ||
      plan.translation_backend !== clause.translation_backend) return false;
  const cue = plan.cues[0];
  return cue.id === clause.cue_id && cue.index === clause.cue_index &&
    cue.source_text === clause.source_text && cue.english_text === clause.english_text &&
    near(cue.start_sec, 0) && near(cue.end_sec, plan.duration_sec) &&
    sameList(cue.nmm_markers, clause.nmm_markers) &&
    cue.gloss_tokens.length === clause.gloss_tokens.length && cue.gloss_tokens.length > 0 &&
    cue.gloss_tokens.every((token, i) => {
      const source = clause.gloss_tokens[i];
      return token.gloss === source.gloss && token.source_word === source.source_word &&
        token.token_type === source.token_type && token.pose_source === 'lexicon' &&
        source.pose_source === 'lexicon' && !token.pose_origin && !source.pose_origin &&
        token.nmm === source.nmm &&
        near(token.start_sec, source.start_sec - clause.start_sec) &&
        near(token.end_sec, source.end_sec - clause.start_sec);
    }) && plan.frames.every(frame => frame.cue_id === cue.id &&
      cue.gloss_tokens.some(token => token.gloss === frame.active_gloss && token.token_type === frame.active_token_type));
}

function waitSmallRetry(signal: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    if (signal.aborted) { resolve(); return; }
    const finish = () => {
      clearTimeout(timer);
      signal.removeEventListener('abort', finish);
      resolve();
    };
    const timer = setTimeout(finish, 150);
    signal.addEventListener('abort', finish, { once: true });
  });
}

/** Transport-independent ordered preview controller. Consumers explicitly
 * enable it and call finish(active.key) only when that clip/text item ends.
 * A gap or backlog limit halts automatic previews; captions remain upstream.
 */
export class LiveAvatarQueue {
  private readonly options: QueueOptions;
  private readonly listeners = new Set<() => void>();
  private readonly maxCount: number;
  private readonly maxSeconds: number;
  private readonly fps: number;
  private pending: Job[] = [];
  private scope: StreamScope | null = null;
  private highestIndex = 0;
  private recentMetadata = new Map<number, string>();
  private preparing: { job: Job; controller: AbortController } | null = null;
  private active: QueueItem | null = null;
  private halted: string | null = null;
  private paused = false;
  private enabled = false;
  private epoch = 0;
  private snapshot: LiveAvatarQueueSnapshot = {
    active: null, pendingCount: 0, pendingSeconds: 0, preparing: false, paused: false, halted: null,
  };

  constructor(options: QueueOptions) {
    this.options = options;
    this.maxCount = options.maxCount ?? 8;
    this.maxSeconds = options.maxSeconds ?? 30;
    this.fps = options.fps ?? 30;
    if (!Number.isInteger(this.maxCount) || this.maxCount < 1 || !Number.isFinite(this.maxSeconds) ||
        this.maxSeconds <= 0 || !Number.isInteger(this.fps) || this.fps < 1 || this.fps > 60) {
      throw Error('Invalid preview queue limits.');
    }
  }

  subscribe = (listener: () => void) => { this.listeners.add(listener); return () => { this.listeners.delete(listener); }; };
  getSnapshot = (): LiveAvatarQueueSnapshot => this.snapshot;

  private queuedSeconds() {
    return this.pending.reduce((sum, job) => sum + job.duration, this.preparing?.job.duration ?? 0);
  }

  private publish() {
    this.snapshot = {
      active: this.active, pendingCount: this.pending.length + (this.preparing ? 1 : 0),
      pendingSeconds: this.queuedSeconds(), preparing: !!this.preparing,
      paused: this.paused, halted: this.halted,
    };
    for (const listener of this.listeners) listener();
  }

  private invalidate() {
    this.epoch++;
    this.preparing?.controller.abort();
    this.preparing = null;
    this.pending = [];
    this.active = null;
  }

  setEnabled(enabled: boolean) {
    if (this.enabled === enabled) return;
    this.enabled = enabled;
    this.clear();
  }

  clear = () => {
    this.invalidate();
    this.highestIndex = 0;
    this.recentMetadata.clear();
    this.scope = null;
    this.paused = false;
    this.halted = null;
    this.publish();
  };

  setPaused = (paused: boolean) => {
    this.paused = paused;
    this.publish();
    if (!paused) void this.pump();
  };

  private halt(reason: string) {
    // Keep an already displayed clip/caption stable, but never silently jump
    // over a missing or overflowed cue and continue signing.
    this.epoch++;
    this.preparing?.controller.abort();
    this.preparing = null;
    this.pending = [];
    this.halted = reason;
    this.publish();
  }

  accept = (event: StreamEmissionEvent) => {
    if (event.type === 'clear') { this.clear(); return; }
    if (!this.enabled) return;
    if (event.type === 'unavailable') { this.halt(event.reason); return; }
    if (!sameScope(this.scope, event.scope)) {
      this.clear();
      this.scope = { ...event.scope };
    }
    if (this.halted) return;
    for (const clause of event.clauses) {
      const index = clause.cue_index;
      if (!Number.isSafeInteger(index) || index < 1 ||
          clause.cue_id !== `stream-${String(index).padStart(4, '0')}` ||
          !isNumber(clause.start_sec) || !isNumber(clause.end_sec) || clause.end_sec <= clause.start_sec) {
        this.halt('Invalid live cue metadata; captions only until the stream is reset.');
        return;
      }
      const metadata = JSON.stringify(clause);
      if (metadata.length > 128_000) {
        this.halt(`Live cue ${index} exceeds preview metadata limit; captions only until reset.`);
        return;
      }
      if (index <= this.highestIndex) {
        const prior = this.recentMetadata.get(index);
        if (prior !== undefined && prior !== metadata) {
          this.halt(`Conflicting live cue ${index}; captions only until reset.`);
          return;
        }
        continue; // duplicate response is not a repeat utterance
      }
      if (index !== this.highestIndex + 1) {
        this.halt(`Missing live cue(s) ${this.highestIndex + 1}–${index - 1}; captions only until reset.`);
        return;
      }
      const duration = clause.end_sec - clause.start_sec;
      if (this.pending.length + (this.preparing ? 1 : 0) >= this.maxCount ||
          this.queuedSeconds() + duration > this.maxSeconds) {
        this.halt(`Live preview backlog limit reached at cue ${index}; captions only until reset.`);
        return;
      }
      const scope = { ...event.scope };
      // Keep a copy isolated from caller mutations while async rendering runs.
      this.pending.push({ key: `${scope.streamKey}/${scope.generation}/${index}`, scope,
        clause: structuredClone(clause), duration });
      this.highestIndex = index;
      this.recentMetadata.set(index, metadata);
      while (this.recentMetadata.size > 8) this.recentMetadata.delete(this.recentMetadata.keys().next().value!);
    }
    this.publish();
    void this.pump();
  };

  finish = (key: string) => {
    if (this.active?.key !== key) return;
    this.active = null;
    this.publish();
    void this.pump();
  };

  private async pump() {
    if (!this.enabled || this.halted || this.paused || this.active || this.preparing || !this.pending.length) return;
    const job = this.pending.shift()!;
    const controller = new AbortController();
    const epoch = this.epoch;
    this.preparing = { job, controller };
    this.publish();
    const request = { scope: job.scope, clause: job.clause, fps: this.fps };
    let result: StreamPlanResult;
    try {
      result = await this.options.fetchPlan(request, controller.signal);
      if (result.kind === 'unavailable' && result.retryable && !controller.signal.aborted) {
        await waitSmallRetry(controller.signal);
        if (!controller.signal.aborted) result = await this.options.fetchPlan(request, controller.signal);
      }
    } catch {
      result = { kind: 'unavailable', reason: 'Captured preview request failed.', retryable: false };
    }
    if (controller.signal.aborted || epoch !== this.epoch || this.preparing?.job !== job) return;
    this.preparing = null;
    let plan: CaptionPlan | null = null;
    let warnings: string[] = [...job.clause.warnings];
    if (result.kind === 'captured_preview') {
      try {
        const validated = this.options.validatePlan(result.plan);
        if (validated && matchesExactClip(validated, job.clause, this.fps)) plan = validated;
      } catch { /* fail closed */ }
      warnings.push(...result.warnings);
      if (!plan) warnings.push('Captured preview did not match the authoritative cue; captions only.');
    } else if (result.kind === 'text_only') {
      warnings.push(...result.warnings);
    } else {
      warnings.push(result.kind === 'unavailable' ? result.reason : 'Captured preview cancelled; captions only.');
    }
    this.active = {
      key: job.key, scope: job.scope, clause: job.clause,
      kind: plan ? 'captured_preview' : 'text_only', plan, warnings: [...new Set(warnings)],
    };
    this.publish();
  }
}

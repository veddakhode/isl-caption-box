import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { GlossToken, NMMTag, PoseSource, TokenType } from './types.ts';
import type { StreamEmissionEvent, StreamPlanRequest, StreamPlanResult, StreamScope } from './liveAvatarQueue.ts';
import { readBoundedStreamPlanResponse } from './streamPlanResponse.ts';

export type LiveStreamStatus = 'idle' | 'connecting' | 'live_ws' | 'fallback_http' | 'error';

type ChunkKind = 'rolling' | 'final';
type TransportOutcome = 'ok' | 'unavailable' | 'uncertain' | 'busy' | 'handled';

export type FlushReason = 'sentence_boundary' | 'max_words' | 'max_buffer_sec' | 'manual_flush';

export interface StreamClause {
  cue_index: number;
  cue_id: string;
  start_sec: number;
  end_sec: number;
  source_text: string;
  english_text: string;
  source_language: string;
  source_language_label: string;
  translation_backend: string;
  gloss_tokens: GlossToken[];
  nmm_markers: NMMTag[];
  flush_reason: FlushReason;
  warnings: string[];
}

export interface StreamUpdate {
  session_id: string;
  stream_generation?: number;
  flushed: boolean;
  emitted: StreamClause[];
  pending_text: string;
  pending_word_count: number;
  deduplicated_words: number;
  buffer_age_sec: number;
}

export interface UseLiveStreamOptions {
  apiBaseUrl?: string;
  sourceLang?: string;
  maxBufferSec?: number;
  maxWords?: number;
  wpm?: number;
  preferNeural?: boolean;
  sessionId?: string;
  wsTimeoutMs?: number;
  httpTimeoutMs?: number;
  maxEmittedClauses?: number;
  onStreamEvent?: (event: StreamEmissionEvent) => void;
}

export interface UseLiveStreamResult {
  status: LiveStreamStatus;
  speechSupported: boolean;
  isListening: boolean;
  pendingText: string;
  emittedClauses: StreamClause[];
  lastLatencyMs: number | null;
  error: string | null;
  connect: () => void;
  disconnect: () => void;
  sendChunk: (text: string) => Promise<void>;
  flush: () => Promise<void>;
  reset: () => Promise<void>;
  startMic: () => void;
  stopMic: () => void;
  requestStreamPlan: (request: StreamPlanRequest, signal: AbortSignal) => Promise<StreamPlanResult>;
}

const DEFAULT_API_BASE_URL = '/';
const DEFAULT_SOURCE_LANG = 'auto';
const DEFAULT_MAX_BUFFER_SEC = 2.0;
const DEFAULT_MAX_WORDS = 16;
const DEFAULT_WPM = 130;
const DEFAULT_WS_TIMEOUT_MS = 2500;
const DEFAULT_HTTP_TIMEOUT_MS = 10000;
const DEFAULT_MAX_EMITTED_CLAUSES = 50;

const VALID_NMM_TAGS: ReadonlySet<string> = new Set<NMMTag>([
  'neutral',
  'topic',
  'yn_question',
  'wh_question',
  'negation',
]);

const VALID_TOKEN_TYPES: ReadonlySet<string> = new Set<TokenType>([
  'time',
  'topic',
  'sign',
  'fingerspell',
  'wh',
  'neg',
]);

const VALID_POSE_SOURCES: ReadonlySet<string> = new Set<PoseSource>([
  'lexicon',
  'procedural_baseline',
  'fingerspell_placeholder',
]);

const VALID_FLUSH_REASONS: ReadonlySet<string> = new Set<FlushReason>([
  'sentence_boundary',
  'max_words',
  'max_buffer_sec',
  'manual_flush',
]);

const SPEECH_LANG_MAP: Readonly<Record<string, string>> = {
  en: 'en-IN',
  eng: 'en-IN',
  eng_Latn: 'en-IN',
  hi: 'hi-IN',
  hin: 'hi-IN',
  hin_Deva: 'hi-IN',
  ta: 'ta-IN',
  tam: 'ta-IN',
  tam_Taml: 'ta-IN',
  te: 'te-IN',
  tel: 'te-IN',
  tel_Telu: 'te-IN',
  bn: 'bn-IN',
  ben: 'bn-IN',
  ben_Beng: 'bn-IN',
  mr: 'mr-IN',
  mar: 'mr-IN',
  mar_Deva: 'mr-IN',
  gu: 'gu-IN',
  guj: 'gu-IN',
  guj_Gujr: 'gu-IN',
  kn: 'kn-IN',
  kan: 'kn-IN',
  kan_Knda: 'kn-IN',
  ml: 'ml-IN',
  mal: 'ml-IN',
  mal_Mlym: 'ml-IN',
  pa: 'pa-IN',
  pan: 'pa-IN',
  pan_Guru: 'pa-IN',
  or: 'or-IN',
  ory: 'or-IN',
  ory_Orya: 'or-IN',
  as: 'as-IN',
  asm: 'as-IN',
  asm_Beng: 'as-IN',
  ur: 'ur-IN',
  urd: 'ur-IN',
  urd_Arab: 'ur-IN',
  ne: 'ne-NP',
  npi: 'ne-NP',
  npi_Deva: 'ne-NP',
  sa: 'sa-IN',
  san: 'sa-IN',
  san_Deva: 'sa-IN',
  kok: 'kok-IN',
  gom: 'kok-IN',
  gom_Deva: 'kok-IN',
  mai: 'mai-IN',
  mai_Deva: 'mai-IN',
  mni: 'mni-IN',
  mni_Mtei: 'mni-IN',
  mni_Beng: 'mni-IN',
  brx: 'brx-IN',
  brx_Deva: 'brx-IN',
  doi: 'doi-IN',
  doi_Deva: 'doi-IN',
  ks: 'ks-IN',
  kas: 'ks-IN',
  kas_Arab: 'ks-IN',
  kas_Deva: 'ks-IN',
  sat: 'sat-IN',
  sat_Olck: 'sat-IN',
  sd: 'sd-IN',
  snd: 'sd-IN',
  snd_Arab: 'sd-IN',
  snd_Deva: 'sd-IN',
};

const FATAL_SPEECH_ERRORS: ReadonlySet<string> = new Set([
  'not-allowed',
  'service-not-allowed',
  'audio-capture',
  'language-not-supported',
]);

interface SpeechRecognitionAlternativeLike {
  readonly transcript: string;
}

interface SpeechRecognitionResultLike {
  readonly isFinal: boolean;
  readonly length: number;
  readonly [index: number]: SpeechRecognitionAlternativeLike | undefined;
}

interface SpeechRecognitionResultListLike {
  readonly length: number;
  readonly [index: number]: SpeechRecognitionResultLike | undefined;
}

interface SpeechRecognitionEventLike {
  readonly resultIndex: number;
  readonly results: SpeechRecognitionResultListLike;
}

interface SpeechRecognitionErrorEventLike {
  readonly error: string;
  readonly message?: string;
}

interface SpeechRecognitionLike {
  continuous: boolean;
  interimResults: boolean;
  lang: string;
  onresult: ((event: SpeechRecognitionEventLike) => void) | null;
  onerror: ((event: SpeechRecognitionErrorEventLike) => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
}

type SpeechRecognitionCtor = new () => SpeechRecognitionLike;

function getSpeechRecognitionCtor(): SpeechRecognitionCtor | null {
  if (typeof window === 'undefined') return null;
  const win = window as Window & {
    SpeechRecognition?: unknown;
    webkitSpeechRecognition?: unknown;
  };
  if (typeof win.SpeechRecognition === 'function') {
    return win.SpeechRecognition as SpeechRecognitionCtor;
  }
  if (typeof win.webkitSpeechRecognition === 'function') {
    return win.webkitSpeechRecognition as SpeechRecognitionCtor;
  }
  return null;
}

function resolveSpeechLang(sourceLang: string): string {
  const trimmed = sourceLang.trim();
  if (!trimmed || trimmed.toLowerCase() === 'auto') return '';
  if (trimmed in SPEECH_LANG_MAP) return SPEECH_LANG_MAP[trimmed];
  const lower = trimmed.toLowerCase();
  if (lower in SPEECH_LANG_MAP) return SPEECH_LANG_MAP[lower];
  if (/^[a-z]{2,3}-[A-Z]{2}$/.test(trimmed)) return trimmed;
  return '';
}

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

function isStringArray(value: unknown): value is string[] {
  return Array.isArray(value) && value.every((item) => typeof item === 'string');
}

function isGlossToken(value: unknown): value is GlossToken {
  if (!isPlainRecord(value)) return false;
  return (
    typeof value.gloss === 'string' &&
    typeof value.token_type === 'string' &&
    VALID_TOKEN_TYPES.has(value.token_type) &&
    typeof value.source_word === 'string' &&
    isFiniteNumber(value.start_sec) &&
    isFiniteNumber(value.end_sec) &&
    typeof value.pose_source === 'string' &&
    VALID_POSE_SOURCES.has(value.pose_source) &&
    typeof value.nmm === 'string' &&
    VALID_NMM_TAGS.has(value.nmm)
  );
}

function isNmmTagArray(value: unknown): value is NMMTag[] {
  return Array.isArray(value) && value.every((item) => typeof item === 'string' && VALID_NMM_TAGS.has(item));
}

function isStreamClause(value: unknown): value is StreamClause {
  if (!isPlainRecord(value)) return false;
  return (
    isFiniteNumber(value.cue_index) &&
    typeof value.cue_id === 'string' &&
    isFiniteNumber(value.start_sec) &&
    isFiniteNumber(value.end_sec) &&
    typeof value.source_text === 'string' &&
    typeof value.english_text === 'string' &&
    typeof value.source_language === 'string' &&
    typeof value.source_language_label === 'string' &&
    typeof value.translation_backend === 'string' &&
    Array.isArray(value.gloss_tokens) &&
    value.gloss_tokens.every(isGlossToken) &&
    isNmmTagArray(value.nmm_markers) &&
    typeof value.flush_reason === 'string' &&
    VALID_FLUSH_REASONS.has(value.flush_reason) &&
    isStringArray(value.warnings)
  );
}

export function isStreamUpdate(value: unknown): value is StreamUpdate {
  if (!isPlainRecord(value)) return false;
  return (
    typeof value.session_id === 'string' &&
    (value.stream_generation === undefined || (Number.isSafeInteger(value.stream_generation) &&
      (value.stream_generation as number) >= 0)) &&
    typeof value.flushed === 'boolean' &&
    Array.isArray(value.emitted) &&
    value.emitted.every(isStreamClause) &&
    typeof value.pending_text === 'string' &&
    isFiniteNumber(value.pending_word_count) &&
    isFiniteNumber(value.deduplicated_words) &&
    isFiniteNumber(value.buffer_age_sec)
  );
}

type ParsedWsPayload =
  | { kind: 'update'; update: StreamUpdate }
  | { kind: 'error'; message: string; code?: string }
  | { kind: 'control' }
  | { kind: 'invalid'; message: string };

function parseWsPayload(raw: unknown): ParsedWsPayload {
  if (isStreamUpdate(raw)) {
    return { kind: 'update', update: raw };
  }
  if (!isPlainRecord(raw)) {
    return { kind: 'invalid', message: 'Received non-object WebSocket payload from streaming server.' };
  }

  const msgType = typeof raw.type === 'string' ? raw.type : null;
  if (msgType === 'error') {
    const errText =
      typeof raw.error === 'string'
        ? raw.error
        : typeof raw.detail === 'string'
          ? raw.detail
          : typeof raw.message === 'string'
            ? raw.message
            : 'Streaming server returned an error.';
    return { kind: 'error', message: errText, code: typeof raw.error_code === 'string' ? raw.error_code : undefined };
  }
  if (msgType === 'pong' || msgType === 'ready' || msgType === 'connected') {
    return { kind: 'control' };
  }
  if (isPlainRecord(raw.payload) && isStreamUpdate(raw.payload)) {
    return { kind: 'update', update: raw.payload };
  }
  if (isPlainRecord(raw.data) && isStreamUpdate(raw.data)) {
    return { kind: 'update', update: raw.data };
  }
  if (typeof raw.error === 'string' && raw.error.trim()) {
    return { kind: 'error', message: raw.error, code: typeof raw.error_code === 'string' ? raw.error_code : undefined };
  }
  if (typeof raw.detail === 'string' && raw.detail.trim()) {
    return { kind: 'error', message: raw.detail };
  }
  return { kind: 'invalid', message: 'Received incompatible StreamUpdate payload over WebSocket.' };
}

export function resolveStreamEndpoints(apiBaseUrl?: string): { wsUrl: string; httpUrl: string; sessionUrl: string } {
  const raw = (apiBaseUrl ?? DEFAULT_API_BASE_URL).trim() || DEFAULT_API_BASE_URL;
  const fallbackOrigin =
    typeof window !== 'undefined' && window.location?.origin ? window.location.origin : 'http://127.0.0.1:8000';

  try {
    const parsed = new URL(raw, fallbackOrigin);
    const isSecure = parsed.protocol === 'https:' || parsed.protocol === 'wss:';
    const wsProtocol = isSecure ? 'wss:' : 'ws:';
    const httpProtocol = isSecure ? 'https:' : 'http:';

    let basePath = parsed.pathname.replace(/\/+$/, '');
    basePath = basePath.replace(/\/api\/(ws\/stream|stream-chunk|stream-session)$/, '');
    basePath = basePath.replace(/\/api$/, '');

    return {
      wsUrl: `${wsProtocol}//${parsed.host}${basePath}/api/ws/stream`,
      httpUrl: `${httpProtocol}//${parsed.host}${basePath}/api/stream-chunk`,
      sessionUrl: `${httpProtocol}//${parsed.host}${basePath}/api/stream-session`,
    };
  } catch {
    return {
      wsUrl: 'ws://127.0.0.1:8000/api/ws/stream',
      httpUrl: 'http://127.0.0.1:8000/api/stream-chunk',
      sessionUrl: 'http://127.0.0.1:8000/api/stream-session',
    };
  }
}

function extractHttpErrorDetail(body: unknown, statusCode: number): string {
  if (isPlainRecord(body)) {
    if (typeof body.detail === 'string' && body.detail.trim()) {
      return `HTTP ${statusCode}: ${body.detail}`;
    }
    if (typeof body.error === 'string' && body.error.trim()) {
      return `HTTP ${statusCode}: ${body.error}`;
    }
  }
  return `Streaming API returned HTTP ${statusCode}.`;
}

function combinePendingText(serverText: string, interimText: string): string {
  const s = serverText.trim();
  const i = interimText.trim();
  if (s && i) return `${s} ${i}`;
  return s || i;
}

export function useLiveStream(options: UseLiveStreamOptions = {}): UseLiveStreamResult {
  const {
    apiBaseUrl = DEFAULT_API_BASE_URL,
    sourceLang = DEFAULT_SOURCE_LANG,
    maxBufferSec = DEFAULT_MAX_BUFFER_SEC,
    maxWords = DEFAULT_MAX_WORDS,
    wpm = DEFAULT_WPM,
    preferNeural = true,
    sessionId: providedSessionId,
    wsTimeoutMs = DEFAULT_WS_TIMEOUT_MS,
    httpTimeoutMs = DEFAULT_HTTP_TIMEOUT_MS,
    maxEmittedClauses = DEFAULT_MAX_EMITTED_CLAUSES,
    onStreamEvent,
  } = options;

  const speechSupported = useMemo(() => getSpeechRecognitionCtor() !== null, []);
  const endpoints = useMemo(() => resolveStreamEndpoints(apiBaseUrl), [apiBaseUrl]);
  // Reconnect uses a server-issued bearer capability, never a client-chosen name.
  // Keep it in memory only (not localStorage, console logs or URLs).
  const sessionTokenRef = useRef<string | null>(providedSessionId?.trim() || null);
  const sessionAudienceRef = useRef(endpoints.sessionUrl);
  const sessionRequestRef = useRef<Promise<string | null> | null>(null);
  const operationQueueRef = useRef<Promise<void>>(Promise.resolve());
  const streamEventRef = useRef(onStreamEvent);
  streamEventRef.current = onStreamEvent;
  const streamScopeRef = useRef<StreamScope | null>(null);
  const lastServerGenerationRef = useRef<number | undefined>(undefined);
  const streamSerialRef = useRef(0);
  const scopePrefixRef = useRef(globalThis.crypto?.randomUUID?.() ?? Math.random().toString(36).slice(2));
  const notifyStream = useCallback((event: StreamEmissionEvent) => {
    // A UI observer cannot disrupt the caption transport.
    try { streamEventRef.current?.(event); } catch { /* observer errors isolated */ }
  }, []);
  const clearStreamScope = useCallback((reason: string) => {
    streamScopeRef.current = null;
    notifyStream({ type: 'clear', reason });
  }, [notifyStream]);

  const [status, setStatus] = useState<LiveStreamStatus>('idle');
  const [isListening, setIsListening] = useState<boolean>(false);
  const [serverPendingText, setServerPendingText] = useState<string>('');
  const [interimText, setInterimText] = useState<string>('');
  const [emittedClauses, setEmittedClauses] = useState<StreamClause[]>([]);
  const [lastLatencyMs, setLastLatencyMs] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);

  const unmountedRef = useRef<boolean>(false);
  const statusRef = useRef<LiveStreamStatus>('idle');
  const wsRef = useRef<WebSocket | null>(null);
  const wsOpenedRef = useRef<boolean>(false);
  const wsTimerRef = useRef<number | null>(null);
  const connectSeqRef = useRef<number>(0);
  const intentionalCloseRef = useRef<boolean>(false);
  const pendingWsRef = useRef<{
    sentAt: number; epoch: number; timer: number; settle: (outcome: TransportOutcome) => void;
  } | null>(null);
  const [silenceDeadline, setSilenceDeadline] = useState<{ at: number; epoch: number } | null>(null);
  const finalIdRef = useRef(0);
  const finalIdPrefixRef = useRef(globalThis.crypto?.randomUUID?.() ?? Math.random().toString(36).slice(2));
  const activeAbortControllersRef = useRef<Set<AbortController>>(new Set());
  const streamOriginMsRef = useRef<number>(performance.now());
  const sessionEpochRef = useRef<number>(0);
  const serverSessionActiveRef = useRef<boolean>(false);
  const recognitionRef = useRef<SpeechRecognitionLike | null>(null);
  const sendChunkRef = useRef<(text: string, kind?: ChunkKind) => Promise<void>>(async () => {});

  const configRef = useRef({
    endpoints,
    sourceLang,
    maxBufferSec,
    maxWords,
    wpm,
    preferNeural,
    wsTimeoutMs,
    httpTimeoutMs,
    maxEmittedClauses,
  });
  configRef.current = {
    endpoints,
    sourceLang,
    maxBufferSec,
    maxWords,
    wpm,
    preferNeural,
    wsTimeoutMs,
    httpTimeoutMs,
    maxEmittedClauses,
  };

  const setStatusSync = useCallback((next: LiveStreamStatus) => {
    statusRef.current = next;
    if (!unmountedRef.current) {
      setStatus(next);
    }
  }, []);

  const clearWsTimer = useCallback(() => {
    if (wsTimerRef.current !== null) {
      window.clearTimeout(wsTimerRef.current);
      wsTimerRef.current = null;
    }
  }, []);

  const closeSocketOnly = useCallback(() => {
    clearWsTimer();
    const pending = pendingWsRef.current;
    pendingWsRef.current = null;
    if (pending) {
      window.clearTimeout(pending.timer);
      pending.settle('uncertain');
    }
    wsOpenedRef.current = false;
    const sock = wsRef.current;
    wsRef.current = null;
    if (sock) {
      sock.onopen = null;
      sock.onmessage = null;
      sock.onerror = null;
      sock.onclose = null;
      if (sock.readyState === WebSocket.CONNECTING || sock.readyState === WebSocket.OPEN) {
        try {
          sock.close(1000, 'client_disconnect');
        } catch {
          // Ignore close errors during teardown.
        }
      }
    }
  }, [clearWsTimer]);

  const abortInFlightHttp = useCallback(() => {
    for (const controller of activeAbortControllersRef.current) {
      controller.abort();
    }
    activeAbortControllersRef.current.clear();
  }, []);

  const applyStreamUpdate = useCallback((update: StreamUpdate, latencyMs: number | null) => {
    if (unmountedRef.current || update.session_id !== sessionTokenRef.current) return;
    const generation = update.stream_generation;
    if (generation === undefined) {
      if (update.emitted.length) notifyStream({ type: 'unavailable', reason: 'This API does not support authoritative live previews; captions only.' });
    } else {
      if (streamScopeRef.current?.generation !== generation) {
        clearStreamScope('stream generation changed');
        streamScopeRef.current = { streamKey: `${scopePrefixRef.current}-${++streamSerialRef.current}`, generation };
      }
      if (lastServerGenerationRef.current !== undefined && lastServerGenerationRef.current !== generation) setEmittedClauses([]);
      lastServerGenerationRef.current = generation;
      if (update.emitted.length) notifyStream({ type: 'emitted', scope: { ...streamScopeRef.current! }, clauses: update.emitted });
    }
    setServerPendingText(update.pending_text);
    setSilenceDeadline(update.pending_text ? {
      // The server decides whether the clause is ready; a small scheduling
      // margin avoids a tight re-tick loop when timestamps are rounded.
      at: performance.now() + Math.max(25, (configRef.current.maxBufferSec - update.buffer_age_sec) * 1000 + 25),
      epoch: sessionEpochRef.current,
    } : null);
    if (latencyMs !== null && Number.isFinite(latencyMs)) {
      setLastLatencyMs(Math.max(0, Math.round(latencyMs)));
    }
    if (update.emitted.length > 0) {
      const cap = Math.max(1, configRef.current.maxEmittedClauses);
      setEmittedClauses((prev) => {
        const seen = new Set(prev.map((clause) => clause.cue_id));
        const additions = update.emitted.filter((clause) => !seen.has(clause.cue_id));
        if (additions.length === 0) return prev;
        const merged = [...prev, ...additions];
        return merged.length > cap ? merged.slice(merged.length - cap) : merged;
      });
    }
  }, [clearStreamScope, notifyStream]);

  const ensureSession = useCallback(async (): Promise<string | null> => {
    const cfg = configRef.current;
    if (sessionAudienceRef.current !== cfg.endpoints.sessionUrl) {
      // Never forward an issued bearer capability to a different API endpoint.
      sessionTokenRef.current = null;
      lastServerGenerationRef.current = undefined;
      sessionAudienceRef.current = cfg.endpoints.sessionUrl;
      serverSessionActiveRef.current = false;
      clearStreamScope('stream endpoint changed');
      closeSocketOnly();
      setServerPendingText('');
      setSilenceDeadline(null);
      setEmittedClauses([]);
    }
    if (sessionTokenRef.current) return sessionTokenRef.current;
    if (sessionRequestRef.current) return sessionRequestRef.current;
    const epoch = sessionEpochRef.current;
    const request = (async () => {
      const controller = new AbortController();
      activeAbortControllersRef.current.add(controller);
      const timer = window.setTimeout(() => controller.abort(), cfg.httpTimeoutMs);
      try {
        const response = await fetch(cfg.endpoints.sessionUrl, { method: 'POST', signal: controller.signal });
        const data: unknown = await response.json().catch(() => null);
        if (unmountedRef.current || epoch !== sessionEpochRef.current ||
            cfg.endpoints.sessionUrl !== configRef.current.endpoints.sessionUrl) return null;
        if (!response.ok || !isPlainRecord(data) || typeof data.session_id !== 'string' ||
            !/^[A-Za-z0-9_-]{43}$/.test(data.session_id)) {
          setError('Could not create a private stream session. Use a matching Pipeline API version.');
          setStatusSync('error');
          return null;
        }
        sessionTokenRef.current = data.session_id;
        serverSessionActiveRef.current = true;
        return data.session_id;
      } catch {
        if (!unmountedRef.current && epoch === sessionEpochRef.current) {
          setStatusSync('error');
          setError('Could not establish a private stream session. Check the local Pipeline API.');
        }
        return null;
      } finally {
        activeAbortControllersRef.current.delete(controller);
        window.clearTimeout(timer);
      }
    })();
    sessionRequestRef.current = request;
    try {
      return await request;
    } finally {
      if (sessionRequestRef.current === request) sessionRequestRef.current = null;
    }
  }, [clearStreamScope, closeSocketOnly, setStatusSync]);

  const clearExpiredSession = useCallback(() => {
    clearStreamScope('stream session expired');
    sessionTokenRef.current = null;
    lastServerGenerationRef.current = undefined;
    serverSessionActiveRef.current = false;
    streamOriginMsRef.current = performance.now();
    setServerPendingText('');
    setSilenceDeadline(null);
    setInterimText('');
    setEmittedClauses([]);
    setLastLatencyMs(null);
  }, [clearStreamScope]);

  const enqueueOperation = useCallback((work: () => Promise<void>): Promise<void> => {
    const epoch = sessionEpochRef.current;
    const result = operationQueueRef.current.then(async () => {
      if (!unmountedRef.current && epoch === sessionEpochRef.current) await work();
    });
    operationQueueRef.current = result.catch(() => {});
    return result;
  }, []);

  const buildRequestPayload = useCallback(
    (text: string, flushFlag: boolean, resetFlag: boolean, kind: ChunkKind = 'rolling', chunkId?: string) => {
      const cfg = configRef.current;
      if (sessionAudienceRef.current !== cfg.endpoints.sessionUrl) {
        throw new Error('The stream endpoint changed; reconnect before sending captions.');
      }
      const elapsedSec = Math.max(0, (performance.now() - streamOriginMsRef.current) / 1000);
      return {
        session_id: sessionTokenRef.current,
        text,
        chunk_kind: kind,
        ...(chunkId ? { chunk_id: chunkId } : {}),
        timestamp_sec: Number(elapsedSec.toFixed(4)),
        flush: flushFlag,
        reset: resetFlag,
        source_lang: cfg.sourceLang.trim() || DEFAULT_SOURCE_LANG,
        wpm: cfg.wpm,
        max_buffer_sec: cfg.maxBufferSec,
        max_words: cfg.maxWords,
        prefer_neural: cfg.preferNeural,
      };
    },
    [],
  );

  const postChunkHttp = useCallback(
    async (payload: ReturnType<typeof buildRequestPayload>): Promise<TransportOutcome> => {
      const cfg = configRef.current;
      const epoch = sessionEpochRef.current;
      const controller = new AbortController();
      activeAbortControllersRef.current.add(controller);
      const timeoutId = window.setTimeout(() => controller.abort(), cfg.httpTimeoutMs);
      const startMs = performance.now();

      try {
        const response = await fetch(cfg.endpoints.httpUrl, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
          signal: controller.signal,
        });

        const rawJson: unknown = await response.json().catch(() => null);
        if (unmountedRef.current || epoch !== sessionEpochRef.current ||
            payload.session_id !== sessionTokenRef.current || cfg.endpoints.httpUrl !== configRef.current.endpoints.httpUrl) return 'handled';

        if (!response.ok) {
          if (response.status === 404) {
            clearExpiredSession();
            setError('Stream session expired. Previous pending captions were cleared; retry the chunk to start a new session.');
            setStatusSync('error');
            return 'handled';
          }
          setStatusSync('error');
          setError(extractHttpErrorDetail(rawJson, response.status));
          return response.status === 409 ? 'busy' : response.status >= 500 ? 'uncertain' : 'handled';
        }

        if (!isStreamUpdate(rawJson) || rawJson.session_id !== payload.session_id) {
          setStatusSync('error');
          setError('HTTP /api/stream-chunk returned an incompatible StreamUpdate payload.');
          return 'uncertain';
        }

        serverSessionActiveRef.current = true;
        const latencyMs = performance.now() - startMs;
        setStatusSync('fallback_http');
        setError(null);
        applyStreamUpdate(rawJson, latencyMs);
        return 'ok';
      } catch (err) {
        if (unmountedRef.current || epoch !== sessionEpochRef.current) return 'handled';
        if (err instanceof DOMException && err.name === 'AbortError') {
          setStatusSync('error');
          setError(`HTTP /api/stream-chunk timed out after ${cfg.httpTimeoutMs} ms.`);
          return 'uncertain';
        }
        setStatusSync('error');
        setError(
          `Could not reach streaming API at ${cfg.endpoints.httpUrl}. Ensure the Pipeline API is running.`,
        );
        return 'uncertain';
      } finally {
        window.clearTimeout(timeoutId);
        activeAbortControllersRef.current.delete(controller);
      }
    },
    [applyStreamUpdate, clearExpiredSession, setStatusSync],
  );

  const sendViaWsIfOpen = useCallback(
    (payload: ReturnType<typeof buildRequestPayload>): Promise<TransportOutcome> => {
      const sock = wsRef.current;
      if (!sock || sock.readyState !== WebSocket.OPEN || !sessionTokenRef.current) return Promise.resolve('unavailable');
      // The operation queue waits for this reply. Never drop old FIFO entries.
      return new Promise((settle) => {
        const epoch = sessionEpochRef.current;
        const timer = window.setTimeout(() => {
          if (pendingWsRef.current?.settle !== settle) return;
          closeSocketOnly();
          setStatusSync('fallback_http');
          setError('WebSocket reply timed out; caption delivery is uncertain.');
        }, configRef.current.httpTimeoutMs);
        pendingWsRef.current = { sentAt: performance.now(), epoch, timer, settle };
        try {
          sock.send(JSON.stringify(payload));
          serverSessionActiveRef.current = true;
        } catch {
          closeSocketOnly();
        }
      });
    },
    [closeSocketOnly, setStatusSync],
  );

  const deliverChunk = useCallback(async (payload: ReturnType<typeof buildRequestPayload>) => {
    const epoch = sessionEpochRef.current;
    const endpoint = configRef.current.endpoints.httpUrl;
    const valid = () => !unmountedRef.current && epoch === sessionEpochRef.current &&
      payload.session_id === sessionTokenRef.current && endpoint === configRef.current.endpoints.httpUrl;
    let outcome = await sendViaWsIfOpen(payload);
    if (!valid()) return;
    if (outcome === 'unavailable') {
      outcome = await postChunkHttp(payload);
    }
    if (!valid()) return;
    if (outcome === 'busy' || (outcome === 'uncertain' && payload.chunk_kind === 'final' && payload.chunk_id)) {
      // Exactly one retry with the identical request and ID. A busy reply
      // means no mutation; a lost reply may already have emitted a cue.
      const uncertain = outcome === 'uncertain';
      await new Promise<void>((resolve) => window.setTimeout(resolve, 150));
      if (!valid()) return;
      const retry = await postChunkHttp(payload);
      if (valid() && uncertain && retry === 'ok') {
        setError('Retried the final caption safely; a prior emitted cue may have been lost before reconnect.');
      }
    } else if (outcome === 'uncertain') {
      setError('Caption delivery is uncertain. Rolling captions and flush/reset are not automatically replayed.');
    }
  }, [postChunkHttp, sendViaWsIfOpen]);

  const connect = useCallback(() => {
    if (unmountedRef.current) return;
    const existing = wsRef.current;
    if (existing && (existing.readyState === WebSocket.OPEN || existing.readyState === WebSocket.CONNECTING)) {
      return;
    }

    const cfg = configRef.current;
    const seq = ++connectSeqRef.current;
    intentionalCloseRef.current = false;
    closeSocketOnly();

    if (typeof WebSocket === 'undefined') {
      setStatusSync('fallback_http');
      setError('WebSocket is unavailable in this environment — using HTTP POST /api/stream-chunk fallback.');
      return;
    }

    setStatusSync('connecting');
    setError(null);

    let sock: WebSocket;
    try {
      sock = new WebSocket(cfg.endpoints.wsUrl);
    } catch {
      setStatusSync('fallback_http');
      setError(`Could not open ${cfg.endpoints.wsUrl} — fell back to HTTP POST /api/stream-chunk.`);
      return;
    }

    wsRef.current = sock;
    wsOpenedRef.current = false;

    const fallbackToHttp = (reason: string) => {
      if (seq !== connectSeqRef.current || unmountedRef.current || intentionalCloseRef.current) return;
      closeSocketOnly();
      setStatusSync('fallback_http');
      setError(reason);
    };

    wsTimerRef.current = window.setTimeout(() => {
      fallbackToHttp(
        `WebSocket connection to ${cfg.endpoints.wsUrl} timed out — using HTTP POST /api/stream-chunk fallback.`,
      );
    }, cfg.wsTimeoutMs);

    sock.onopen = () => {
      if (seq !== connectSeqRef.current || unmountedRef.current) return;
      clearWsTimer();
      wsOpenedRef.current = true;
      serverSessionActiveRef.current = true;
      setStatusSync('live_ws');
      setError(null);
    };

    sock.onmessage = (event: MessageEvent) => {
      if (seq !== connectSeqRef.current || unmountedRef.current) return;
      if (typeof event.data !== 'string') {
        setError('Received unsupported binary WebSocket message from streaming server.');
        return;
      }

      let decoded: unknown;
      try {
        decoded = JSON.parse(event.data);
      } catch {
        setError('Received invalid JSON frame over WebSocket.');
        return;
      }

      const parsed = parseWsPayload(decoded);
      if (parsed.kind === 'control') return;
      const pending = pendingWsRef.current;
      if (!pending) return;
      pendingWsRef.current = null;
      window.clearTimeout(pending.timer);
      // Release the queue even when the reply is stale after reset.
      if (pending.epoch !== sessionEpochRef.current) {
        pending.settle('handled');
        return;
      }
      if (parsed.kind === 'error' || parsed.kind === 'invalid') {
        if (parsed.kind === 'error' && parsed.code === 'session_expired') {
          clearExpiredSession();
          closeSocketOnly();
          setStatusSync('error');
          setError('Stream session expired. Previous pending captions were cleared; retry the chunk to start a new session.');
        } else {
          setError(parsed.message);
        }
        pending.settle(parsed.kind === 'error' && parsed.code === 'session_busy' ? 'busy' : 'handled');
        return;
      }

      if (parsed.update.session_id !== sessionTokenRef.current) {
        setError('WebSocket reply did not match the active private stream session.');
        pending.settle('uncertain');
        return;
      }
      const latencyMs = performance.now() - pending.sentAt;
      setError(null);
      applyStreamUpdate(parsed.update, latencyMs);
      pending.settle('ok');
    };

    sock.onerror = () => {
      if (seq !== connectSeqRef.current || unmountedRef.current || intentionalCloseRef.current) return;
      if (!wsOpenedRef.current) {
        fallbackToHttp(
          `WebSocket ${cfg.endpoints.wsUrl} unavailable — fell back to HTTP POST /api/stream-chunk.`,
        );
      }
    };

    sock.onclose = () => {
      if (seq !== connectSeqRef.current || unmountedRef.current) return;
      if (intentionalCloseRef.current) {
        closeSocketOnly();
        setStatusSync('idle');
        return;
      }
      if (!wsOpenedRef.current) {
        fallbackToHttp(
          `WebSocket ${cfg.endpoints.wsUrl} unavailable — fell back to HTTP POST /api/stream-chunk.`,
        );
      } else {
        fallbackToHttp('WebSocket disconnected — switched to HTTP POST /api/stream-chunk fallback.');
      }
    };
  }, [applyStreamUpdate, clearExpiredSession, clearWsTimer, closeSocketOnly, setStatusSync]);

  const stopMic = useCallback(() => {
    const rec = recognitionRef.current;
    recognitionRef.current = null;
    if (rec) {
      rec.onresult = null;
      rec.onerror = null;
      rec.onend = null;
      try {
        rec.stop();
      } catch {
        // Ignore stop errors if recognition already ended.
      }
    }
    if (!unmountedRef.current) {
      setIsListening(false);
      setInterimText('');
    }
  }, []);

  const disconnect = useCallback(() => {
    intentionalCloseRef.current = true;
    connectSeqRef.current += 1;
    sessionEpochRef.current += 1;
    clearStreamScope('stream disconnected');
    closeSocketOnly();
    abortInFlightHttp();
    stopMic();
    setSilenceDeadline(null);
    if (!unmountedRef.current) {
      setStatusSync('idle');
      setError(null);
    }
  }, [abortInFlightHttp, clearStreamScope, closeSocketOnly, setStatusSync, stopMic]);

  const sendChunk = useCallback(
    (text: string, kind: ChunkKind = 'rolling'): Promise<void> => {
      const cleaned = text.trim();
      if (!cleaned || unmountedRef.current) return Promise.resolve();
      return enqueueOperation(async () => {
        if (!await ensureSession()) return;
        const chunkId = kind === 'final' ? `${finalIdPrefixRef.current}-${++finalIdRef.current}` : undefined;
        await deliverChunk(buildRequestPayload(cleaned, false, false, kind, chunkId));
      });
    },
    [buildRequestPayload, deliverChunk, enqueueOperation, ensureSession],
  );
  sendChunkRef.current = sendChunk;

  const flush = useCallback((): Promise<void> => enqueueOperation(async () => {
    if (!sessionTokenRef.current) return;
    await deliverChunk(buildRequestPayload('', true, false));
  }), [buildRequestPayload, deliverChunk, enqueueOperation]);

  const reset = useCallback(async (): Promise<void> => {
    if (unmountedRef.current) return;
    sessionEpochRef.current += 1;
    clearStreamScope('stream reset');
    streamOriginMsRef.current = performance.now();
    setServerPendingText('');
    setSilenceDeadline(null);
    setInterimText('');
    setEmittedClauses([]);
    setLastLatencyMs(null);
    setError(null);

    // Serialize reset after any already submitted HTTP operation. Unsent prior
    // operations are invalidated by the epoch above.
    await enqueueOperation(async () => {
      if (!sessionTokenRef.current) return;
      if (serverSessionActiveRef.current) {
        await deliverChunk(buildRequestPayload('', false, true));
      }
    });
  }, [buildRequestPayload, clearStreamScope, deliverChunk, enqueueOperation]);

  // One timer per latest server response, not per word or recognition event.
  // The server remains authoritative about whether silence has exceeded its
  // window; each tick receives a regular ordered reply.
  useEffect(() => {
    if (!silenceDeadline) return;
    const timer = window.setTimeout(() => {
      if (silenceDeadline.epoch !== sessionEpochRef.current || !sessionTokenRef.current ||
          sessionAudienceRef.current !== configRef.current.endpoints.sessionUrl) return;
      void enqueueOperation(async () => {
        if (silenceDeadline.epoch !== sessionEpochRef.current || !sessionTokenRef.current ||
          sessionAudienceRef.current !== configRef.current.endpoints.sessionUrl) return;
        await deliverChunk(buildRequestPayload('', false, false));
      });
    }, Math.max(0, silenceDeadline.at - performance.now()));
    return () => window.clearTimeout(timer);
  }, [silenceDeadline, buildRequestPayload, deliverChunk, enqueueOperation]);

  const startMic = useCallback(() => {
    if (unmountedRef.current) return;
    const Ctor = getSpeechRecognitionCtor();
    if (!Ctor) {
      setError(
        'Browser Web Speech API (SpeechRecognition) is not supported in this browser. Use manual chunk input instead.',
      );
      return;
    }
    if (recognitionRef.current) {
      return;
    }

    let rec: SpeechRecognitionLike;
    try {
      rec = new Ctor();
    } catch {
      setError('Could not initialize browser SpeechRecognition.');
      return;
    }

    rec.continuous = true;
    rec.interimResults = true;
    const speechLang = resolveSpeechLang(configRef.current.sourceLang);
    if (speechLang) {
      rec.lang = speechLang;
    }

    const seenFinalIndices = new Set<number>();
    rec.onresult = (event: SpeechRecognitionEventLike) => {
      if (unmountedRef.current || recognitionRef.current !== rec) return;
      let interim = '';
      const finals: string[] = [];

      for (let i = event.resultIndex; i < event.results.length; i += 1) {
        const result = event.results[i];
        const transcript = result?.[0]?.transcript?.trim() ?? '';
        if (!transcript) continue;
        if (result?.isFinal) {
          if (!seenFinalIndices.has(i)) {
            seenFinalIndices.add(i);
            finals.push(transcript);
          }
        } else {
          interim = interim ? `${interim} ${transcript}` : transcript;
        }
      }

      setInterimText(interim);
      for (const final of finals) void sendChunkRef.current(final, 'final');
    };

    rec.onerror = (event: SpeechRecognitionErrorEventLike) => {
      if (unmountedRef.current) return;
      const code = event.error || 'unknown';
      const msg =
        code === 'not-allowed' || code === 'service-not-allowed'
          ? 'Microphone permission denied — allow mic access or use manual chunk input.'
          : code === 'audio-capture'
            ? 'No microphone detected — connect a mic or use manual chunk input.'
            : code === 'language-not-supported'
              ? `Speech recognition does not support "${configRef.current.sourceLang}" in this browser.`
              : `Speech recognition error (${code}).`;
      setError(msg);
      if (FATAL_SPEECH_ERRORS.has(code)) {
        stopMic();
      }
    };

    rec.onend = () => {
      if (recognitionRef.current === rec) {
        recognitionRef.current = null;
      }
      if (!unmountedRef.current) {
        setIsListening(false);
        setInterimText('');
      }
    };

    recognitionRef.current = rec;
    try {
      rec.start();
      setError(null);
      setIsListening(true);
    } catch {
      recognitionRef.current = null;
      setIsListening(false);
      setError('Could not start microphone speech recognition.');
    }
  }, [stopMic]);

  // Clean up WebSocket, in-flight HTTP requests, and SpeechRecognition on unmount.
  useEffect(() => {
    unmountedRef.current = false;
    return () => {
      unmountedRef.current = true;
      intentionalCloseRef.current = true;
      connectSeqRef.current += 1;
      clearStreamScope('stream unmounted');
      closeSocketOnly();
      abortInFlightHttp();
      const rec = recognitionRef.current;
      recognitionRef.current = null;
      if (rec) {
        rec.onresult = null;
        rec.onerror = null;
        rec.onend = null;
        try {
          rec.stop();
        } catch {
          // Ignore teardown errors.
        }
      }
    };
  }, [abortInFlightHttp, clearStreamScope, closeSocketOnly]);

  const requestStreamPlan = useCallback(async (
    request: StreamPlanRequest, signal: AbortSignal,
  ): Promise<StreamPlanResult> => {
    const token = sessionTokenRef.current;
    const scope = streamScopeRef.current;
    const cfg = configRef.current;
    const valid = () => !signal.aborted && !unmountedRef.current && token !== null &&
      token === sessionTokenRef.current && request.scope.streamKey === streamScopeRef.current?.streamKey &&
      request.scope.generation === streamScopeRef.current?.generation &&
      cfg.endpoints.sessionUrl === configRef.current.endpoints.sessionUrl;
    if (!scope || !valid() || sessionAudienceRef.current !== cfg.endpoints.sessionUrl) return { kind: 'cancelled' };
    const controller = new AbortController();
    const abort = () => controller.abort();
    signal.addEventListener('abort', abort, { once: true });
    activeAbortControllersRef.current.add(controller);
    const timeout = window.setTimeout(abort, cfg.httpTimeoutMs);
    try {
      const response = await fetch(cfg.endpoints.httpUrl.replace(/stream-chunk$/, 'stream-plan'), {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, cache: 'no-store',
        body: JSON.stringify({ session_id: token, stream_generation: request.scope.generation,
          cue_index: request.clause.cue_index, fps: request.fps }),
        signal: controller.signal,
      });
      const data = await readBoundedStreamPlanResponse(response);
      if (!valid()) return { kind: 'cancelled' };
      if (!response.ok) {
        const code = isPlainRecord(data) && isPlainRecord(data.detail) ? data.detail.code : undefined;
        return { kind: 'unavailable', reason: `Captured preview unavailable (HTTP ${response.status}); captions only.`,
          retryable: response.status === 429 || response.status >= 500 || (response.status === 409 && code === 'session_busy') };
      }
      if (!isPlainRecord(data) || data.stream_generation !== request.scope.generation ||
          data.cue_index !== request.clause.cue_index || data.cue_id !== request.clause.cue_id ||
          data.source_text !== request.clause.source_text || data.english_text !== request.clause.english_text ||
          !isStringArray(data.warnings)) {
        return { kind: 'unavailable', reason: 'Preview response did not match the authoritative cue; captions only.', retryable: false };
      }
      if (data.render_status === 'text_only' && data.plan === null) return { kind: 'text_only', warnings: data.warnings };
      if (data.render_status === 'captured_preview' && isPlainRecord(data.plan)) {
        return { kind: 'captured_preview', plan: data.plan, warnings: data.warnings };
      }
      return { kind: 'unavailable', reason: 'Unsupported preview response; captions only.', retryable: false };
    } catch {
      return valid() ? { kind: 'unavailable', reason: 'Captured preview request failed; captions only.', retryable: true }
        : { kind: 'cancelled' };
    } finally {
      signal.removeEventListener('abort', abort);
      activeAbortControllersRef.current.delete(controller);
      window.clearTimeout(timeout);
    }
  }, []);

  const pendingText = useMemo(
    () => combinePendingText(serverPendingText, interimText),
    [serverPendingText, interimText],
  );

  return {
    status,
    speechSupported,
    isListening,
    pendingText,
    emittedClauses,
    lastLatencyMs,
    error,
    connect,
    disconnect,
    sendChunk,
    flush,
    reset,
    startMic,
    stopMic,
    requestStreamPlan,
  };
}

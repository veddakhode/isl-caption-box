import { useEffect, useId, useRef, useState, type CSSProperties, type FormEvent } from 'react';
import {
  Activity,
  AlertTriangle,
  ArrowRightToLine,
  Mic,
  MicOff,
  Radio,
  RotateCcw,
  Send,
} from 'lucide-react';
import { NMM_LABELS } from './types.ts';
import type { StreamEmissionEvent, StreamPlanRequest, StreamPlanResult } from './liveAvatarQueue.ts';
import {
  useLiveStream,
  type LiveStreamStatus,
  type StreamClause,
} from './useLiveStream.ts';

export interface LiveStreamPanelProps {
  apiBaseUrl?: string;
  initialSourceLang?: string;
  maxBufferSec?: number;
  maxWords?: number;
  wpm?: number;
  preferNeural?: boolean;
  onSelectClause?: (clause: StreamClause) => void;
  autoPreviewEnabled?: boolean;
  onAutoPreviewChange?: (enabled: boolean) => void;
  onListeningChange?: (listening: boolean) => void;
  onStreamEvent?: (event: StreamEmissionEvent) => void;
  registerPlanRequester?: (requester: ((request: StreamPlanRequest, signal: AbortSignal) => Promise<StreamPlanResult>) | null) => void;
}

const STREAM_LANGUAGES: ReadonlyArray<{ value: string; label: string }> = [
  { value: 'auto', label: 'Auto-detect' },
  { value: 'eng_Latn', label: 'English' },
  { value: 'hin_Deva', label: 'Hindi (हिन्दी)' },
  { value: 'tam_Taml', label: 'Tamil (தமிழ்)' },
  { value: 'tel_Telu', label: 'Telugu (తెలుగు)' },
  { value: 'ben_Beng', label: 'Bengali (বাংলা)' },
  { value: 'mar_Deva', label: 'Marathi (मराठी)' },
  { value: 'guj_Gujr', label: 'Gujarati (ગુજરાતી)' },
  { value: 'kan_Knda', label: 'Kannada (ಕನ್ನಡ)' },
  { value: 'mal_Mlym', label: 'Malayalam (മലയാളം)' },
  { value: 'pan_Guru', label: 'Punjabi (ਪੰਜਾਬੀ)' },
  { value: 'ory_Orya', label: 'Odia (ଓଡ଼ିଆ)' },
  { value: 'asm_Beng', label: 'Assamese (অসমীয়া)' },
  { value: 'urd_Arab', label: 'Urdu (اردو)' },
  { value: 'npi_Deva', label: 'Nepali (नेपाली)' },
  { value: 'san_Deva', label: 'Sanskrit (संस्कृतम्)' },
  { value: 'gom_Deva', label: 'Konkani (कोंकणी)' },
  { value: 'mai_Deva', label: 'Maithili (मैथिली)' },
  { value: 'brx_Deva', label: "Bodo (बर')" },
  { value: 'doi_Deva', label: 'Dogri (डोगरी)' },
  { value: 'kas_Arab', label: 'Kashmiri (کٲشُر)' },
  { value: 'mni_Mtei', label: 'Manipuri (ꯃꯩꯇꯩꯂꯣꯟ)' },
  { value: 'sat_Olck', label: 'Santali (ᱥᱟᱱᱛᱟᱲᱤ)' },
  { value: 'snd_Arab', label: 'Sindhi (سنڌي)' },
];

const STATUS_META: Record<
  LiveStreamStatus,
  { label: string; dotColor: string; badgeStyle: CSSProperties }
> = {
  idle: {
    label: 'Idle',
    dotColor: 'var(--text-dim)',
    badgeStyle: {
      background: 'var(--panel-elevated)',
      borderColor: 'var(--border)',
      color: 'var(--text-muted)',
    },
  },
  connecting: {
    label: 'Connecting…',
    dotColor: 'var(--sky)',
    badgeStyle: {
      background: 'var(--sky-soft)',
      borderColor: 'rgba(56, 189, 248, 0.42)',
      color: 'var(--sky)',
    },
  },
  live_ws: {
    label: 'Live WS',
    dotColor: 'var(--teal)',
    badgeStyle: {
      background: 'var(--teal-soft)',
      borderColor: 'var(--teal-border)',
      color: 'var(--teal)',
    },
  },
  fallback_http: {
    label: 'HTTP Fallback',
    dotColor: 'var(--amber)',
    badgeStyle: {
      background: 'var(--amber-soft)',
      borderColor: 'var(--amber-border)',
      color: 'var(--amber)',
    },
  },
  error: {
    label: 'Error',
    dotColor: 'var(--rose)',
    badgeStyle: {
      background: 'var(--rose-soft)',
      borderColor: 'rgba(251, 113, 133, 0.42)',
      color: 'var(--rose)',
    },
  },
};

const FLUSH_REASON_LABELS: Record<StreamClause['flush_reason'], string> = {
  sentence_boundary: 'sentence',
  max_words: 'max words',
  max_buffer_sec: 'buffer window',
  manual_flush: 'manual flush',
};

const styles: Record<string, CSSProperties> = {
  toolbar: {
    display: 'flex',
    alignItems: 'center',
    flexWrap: 'wrap',
    gap: 8,
  },
  statusBadge: {
    display: 'inline-flex',
    alignItems: 'center',
    gap: 6,
    padding: '3px 9px',
    borderRadius: 999,
    fontSize: '0.7rem',
    fontWeight: 650,
    border: '1px solid transparent',
    whiteSpace: 'nowrap',
  },
  statusDot: {
    width: 7,
    height: 7,
    borderRadius: '50%',
    flexShrink: 0,
  },
  latencyReadout: {
    display: 'inline-flex',
    alignItems: 'center',
    gap: 4,
    padding: '3px 8px',
    borderRadius: 7,
    border: '1px solid var(--border)',
    background: '#0d1218',
    fontFamily: 'var(--font-mono)',
    fontSize: '0.7rem',
    color: 'var(--text-muted)',
    fontVariantNumeric: 'tabular-nums',
    whiteSpace: 'nowrap',
  },
  compactBtn: {
    padding: '5px 9px',
    fontSize: '0.72rem',
  },
  chunkForm: {
    display: 'flex',
    alignItems: 'center',
    flexWrap: 'wrap',
    gap: 6,
  },
  chunkInput: {
    flex: '1 1 160px',
    minWidth: 0,
    borderRadius: 8,
    border: '1px solid var(--border)',
    background: '#0d1218',
    color: 'var(--text)',
    fontFamily: 'var(--font-sans)',
    fontSize: '0.78rem',
    padding: '6px 10px',
  },
  bufferBox: {
    borderRadius: 8,
    border: '1px dashed var(--border-strong)',
    background: '#0d1218',
    padding: '7px 10px',
    display: 'flex',
    flexDirection: 'column',
    gap: 3,
  },
  bufferLabel: {
    fontFamily: 'var(--font-mono)',
    fontSize: '0.62rem',
    fontWeight: 700,
    letterSpacing: '0.06em',
    textTransform: 'uppercase',
    color: 'var(--text-dim)',
  },
  bufferValue: {
    margin: 0,
    fontSize: '0.78rem',
    lineHeight: 1.35,
    color: 'var(--text)',
    wordBreak: 'break-word',
  },
  bufferPlaceholder: {
    margin: 0,
    fontSize: '0.74rem',
    color: 'var(--text-dim)',
    fontStyle: 'italic',
  },
  errorBanner: {
    background: 'var(--rose-soft)',
    border: '1px solid rgba(251, 113, 133, 0.42)',
    color: '#fecdd3',
    display: 'flex',
    alignItems: 'flex-start',
    gap: 6,
  },
  clauseList: {
    display: 'flex',
    flexDirection: 'column',
    gap: 7,
    maxHeight: 220,
    overflowY: 'auto',
    paddingRight: 2,
  },
  clauseMetaRow: {
    display: 'flex',
    alignItems: 'center',
    gap: 6,
    flexWrap: 'wrap',
  },
  clauseReason: {
    fontFamily: 'var(--font-mono)',
    fontSize: '0.6rem',
    color: 'var(--text-dim)',
    border: '1px solid var(--border)',
    borderRadius: 5,
    padding: '1px 5px',
  },
  clauseEnglish: {
    margin: 0,
    fontSize: '0.71rem',
    color: 'var(--text-muted)',
    lineHeight: 1.25,
  },
  emptyClauses: {
    margin: 0,
    fontSize: '0.73rem',
    color: 'var(--text-dim)',
  },
};

export function LiveStreamPanel({
  apiBaseUrl,
  initialSourceLang = 'auto',
  maxBufferSec = 2.0,
  maxWords = 16,
  wpm = 130,
  preferNeural = true,
  onSelectClause, autoPreviewEnabled = false, onAutoPreviewChange, onListeningChange, onStreamEvent, registerPlanRequester,
}: LiveStreamPanelProps) {
  const headingId = useId();
  const langSelectId = useId();
  const chunkInputId = useId();

  const [sourceLang, setSourceLang] = useState<string>(initialSourceLang);
  const [chunkDraft, setChunkDraft] = useState<string>('');
  const [isBusy, setIsBusy] = useState<boolean>(false);
  const previewEpoch = useRef(0);
  useEffect(() => () => { previewEpoch.current++; }, []);

  const {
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
    stopMic, requestStreamPlan,
  } = useLiveStream({
    apiBaseUrl,
    sourceLang,
    maxBufferSec,
    maxWords,
    wpm,
    preferNeural, onStreamEvent,
  });

  useEffect(() => {
    registerPlanRequester?.(requestStreamPlan);
    return () => registerPlanRequester?.(null);
  }, [registerPlanRequester, requestStreamPlan]);

  useEffect(() => {
    onListeningChange?.(isListening);
    return () => onListeningChange?.(false);
  }, [isListening, onListeningChange]);

  const handleToggleAutoPreview = async () => {
    if (isBusy || !onAutoPreviewChange) return;
    if (autoPreviewEnabled) { onAutoPreviewChange(false); return; }
    // Explicit fresh/reset session: never interpret old retained history as
    // current ordered playback. Stop speech capture during reset.
    const epoch = ++previewEpoch.current;
    setIsBusy(true);
    stopMic();
    try {
      await reset();
      if (epoch === previewEpoch.current) onAutoPreviewChange(true);
    } catch { /* transport reports errors; leave preview disabled */ }
    finally { if (epoch === previewEpoch.current) setIsBusy(false); }
  };
  const handleDisconnect = () => { onAutoPreviewChange?.(false); disconnect(); };

  const statusMeta = STATUS_META[status];
  const isConnectedOrTrying = status === 'live_ws' || status === 'connecting' || status === 'fallback_http';
  const micTooltip = !speechSupported
    ? 'Browser Web Speech API (SpeechRecognition) is not supported here — use manual chunk input instead.'
    : isListening
      ? 'Stop microphone speech capture'
      : 'Start microphone speech capture via Web Speech API';

  const handleSubmitChunk = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    const text = chunkDraft.trim();
    if (!text || isBusy) return;
    setIsBusy(true);
    try {
      await sendChunk(text);
      setChunkDraft('');
    } finally {
      setIsBusy(false);
    }
  };

  const handleFlush = async () => {
    if (isBusy) return;
    setIsBusy(true);
    try {
      await flush();
    } finally {
      setIsBusy(false);
    }
  };

  const handleReset = async () => {
    if (isBusy) return;
    setIsBusy(true);
    try {
      await reset();
      setChunkDraft('');
    } finally {
      setIsBusy(false);
    }
  };

  const handleToggleMic = () => {
    if (!speechSupported) return;
    if (isListening) {
      stopMic();
    } else {
      startMic();
    }
  };

  const displayedClauses = [...emittedClauses].reverse();

  return (
    <section className="panel" aria-labelledby={headingId}>
      <div className="panel-head">
        <h2 id={headingId} style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
          <Radio size={14} aria-hidden="true" style={{ color: statusMeta.dotColor }} />
          <span>Live Stream (L4)</span>
        </h2>
        <span className="panel-meta">{maxBufferSec.toFixed(1)}s SOV buffer</span>
      </div>

      {onAutoPreviewChange && <div className="live-auto-toggle">
        <button type="button" className="btn btn--secondary" aria-pressed={autoPreviewEnabled} disabled={isBusy}
          onClick={()=>void handleToggleAutoPreview()}>{autoPreviewEnabled?'Disable live avatar preview':'Enable live avatar preview (resets stream)'}</button>
        <p className="helper-note">Optional captured-only preview. Enabling clears prior live history and stops the mic during reset. Missing or unavailable clips remain captions only.</p>
      </div>}
      {/* Status + Latency + Connection + Mic Toolbar */}
      <div style={styles.toolbar}>
        <span
          role="status"
          aria-live="polite"
          style={{ ...styles.statusBadge, ...statusMeta.badgeStyle }}
        >
          <span
            aria-hidden="true"
            style={{ ...styles.statusDot, background: statusMeta.dotColor }}
          />
          <span>{statusMeta.label}</span>
        </span>

        <span style={styles.latencyReadout} aria-label="Last streaming round-trip latency">
          <Activity size={11} aria-hidden="true" />
          <span>{lastLatencyMs !== null ? `${lastLatencyMs} ms` : '-- ms'}</span>
        </span>

        <label className="sr-only" htmlFor={langSelectId}>
          Streaming source language
        </label>
        <select
          id={langSelectId}
          className="compact-select"
          value={sourceLang}
          onChange={(e) => setSourceLang(e.target.value)}
          disabled={isListening || isBusy}
          aria-label="Streaming source language"
          style={{ fontFamily: 'var(--font-sans)', fontSize: '0.72rem', padding: '4px 7px' }}
        >
          {STREAM_LANGUAGES.map((lang) => (
            <option key={lang.value} value={lang.value}>
              {lang.label}
            </option>
          ))}
        </select>

        <button
          type="button"
          className={`btn ${isConnectedOrTrying ? 'btn--ghost' : 'btn--secondary'}`}
          style={styles.compactBtn}
          onClick={isConnectedOrTrying ? handleDisconnect : connect}
          disabled={isBusy}
          aria-label={isConnectedOrTrying ? 'Disconnect live stream' : 'Connect live stream WebSocket'}
        >
          {isConnectedOrTrying ? 'Disconnect' : 'Connect'}
        </button>

        <button
          type="button"
          className={`btn ${isListening ? 'btn--primary' : 'btn--secondary'}`}
          style={styles.compactBtn}
          onClick={handleToggleMic}
          disabled={!speechSupported || isBusy}
          aria-pressed={isListening}
          aria-label={isListening ? 'Stop microphone capture' : 'Start microphone capture'}
          title={micTooltip}
        >
          {isListening ? <MicOff size={13} aria-hidden="true" /> : <Mic size={13} aria-hidden="true" />}
          <span>{isListening ? 'Stop Mic' : 'Start Mic'}</span>
        </button>
      </div>

      {!speechSupported && (
        <p className="helper-note">
          Browser Web Speech API is unavailable here — mic capture is disabled. Send text chunks below instead.
        </p>
      )}

      {/* Manual Chunk Input + Send / Flush / Reset */}
      <form onSubmit={handleSubmitChunk} style={styles.chunkForm}>
        <label className="sr-only" htmlFor={chunkInputId}>
          Manual caption chunk
        </label>
        <input
          id={chunkInputId}
          type="text"
          value={chunkDraft}
          disabled={isBusy}
          onChange={(e) => setChunkDraft(e.target.value)}
          placeholder="Type partial caption chunk…"
          style={styles.chunkInput}
          autoComplete="off"
        />
        <button
          type="submit"
          className="btn btn--primary"
          style={styles.compactBtn}
          disabled={isBusy || !chunkDraft.trim()}
          aria-label="Send chunk"
        >
          <Send size={13} aria-hidden="true" />
          <span>Send</span>
        </button>
        <button
          type="button"
          className="btn btn--secondary"
          style={styles.compactBtn}
          onClick={handleFlush}
          disabled={isBusy}
          aria-label="Flush pending clause buffer"
          title="Force-flush buffered words into an ISL clause"
        >
          <ArrowRightToLine size={13} aria-hidden="true" />
          <span>Flush</span>
        </button>
        <button
          type="button"
          className="btn btn--ghost"
          style={styles.compactBtn}
          onClick={handleReset}
          disabled={isBusy}
          aria-label="Reset stream session"
          title="Clear buffer, history, and backend session state"
        >
          <RotateCcw size={13} aria-hidden="true" />
          <span>Reset</span>
        </button>
      </form>

      {/* Error or Fallback Notice */}
      {error && (
        <div
          className={`notice-banner ${status === 'error' ? '' : 'notice-banner--amber'}`}
          style={status === 'error' ? styles.errorBanner : undefined}
          role={status === 'error' ? 'alert' : 'status'}
        >
          {status === 'error' && (
            <AlertTriangle size={13} aria-hidden="true" style={{ marginTop: 2, flexShrink: 0 }} />
          )}
          <span>{error}</span>
        </div>
      )}

      {/* Pending SOV Buffer Preview */}
      <div style={styles.bufferBox} aria-live="polite" aria-label="Pending SOV clause buffer">
        <span style={styles.bufferLabel}>Pending Buffer</span>
        {pendingText ? (
          <p style={styles.bufferValue}>{pendingText}</p>
        ) : (
          <p style={styles.bufferPlaceholder}>Empty — waiting for speech or chunk input.</p>
        )}
      </div>

      {/* Emitted Clauses (Gloss & NMM Chips) */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
        <div className="panel-head">
          <span style={styles.bufferLabel}>Emitted Clauses</span>
          <span className="panel-meta">{emittedClauses.length} emitted</span>
        </div>

        {displayedClauses.length === 0 ? (
          <p style={styles.emptyClauses}>No finalized clauses emitted yet.</p>
        ) : (
          <div style={styles.clauseList} role="list" aria-label="Emitted streaming clauses">
            {displayedClauses.map((clause) => (
              <article
                key={clause.cue_id}
                role="listitem"
                className="cue-card"
              >
                <div className="cue-card-top">
                  <div style={styles.clauseMetaRow}>
                    {onSelectClause ? (
                      <button
                        type="button"
                        className="cue-jump-btn"
                        onClick={() => onSelectClause(clause)}
                        aria-label={`Generate separate unvalidated Studio preview for clause ${clause.cue_index}`}
                        title="Separate unvalidated Studio preview; not authoritative live signing"
                      >
                        <span className="cue-index">#{clause.cue_index} · Studio preview</span>
                        <span className="mono-time mono-time--dim">
                          {clause.start_sec.toFixed(1)}s–{clause.end_sec.toFixed(1)}s
                        </span>
                      </button>
                    ) : (
                      <>
                        <span className="cue-index">#{clause.cue_index}</span>
                        <span className="mono-time mono-time--dim">
                          {clause.start_sec.toFixed(1)}s–{clause.end_sec.toFixed(1)}s
                        </span>
                      </>
                    )}
                    <span style={styles.clauseReason}>
                      {FLUSH_REASON_LABELS[clause.flush_reason]}
                    </span>
                  </div>
                  <div className="cue-nmm-list">
                    {clause.nmm_markers.map((marker) => (
                      <span
                        key={`${clause.cue_id}-${marker}`}
                        className={`mini-nmm mini-nmm--${NMM_LABELS[marker].tone}`}
                        title={NMM_LABELS[marker].cue}
                      >
                        {NMM_LABELS[marker].badge}
                      </span>
                    ))}
                  </div>
                </div>

                <p className="cue-source">{clause.source_text}</p>
                {clause.english_text && clause.english_text !== clause.source_text && (
                  <p style={styles.clauseEnglish}>{clause.english_text}</p>
                )}

                {clause.warnings.length > 0 && (
                  <div className="warning-list" role="status">
                    {clause.warnings.map((warning, idx) => (
                      <p className="warning-item" key={idx}>{warning}</p>
                    ))}
                  </div>
                )}
                <div className="cue-tokens">
                  {clause.gloss_tokens.map((tok, idx) => (
                    <span
                      key={`${clause.cue_id}-g-${idx}-${tok.gloss}`}
                      className={`gloss-token-btn gloss-token-btn--${tok.token_type}`}
                      style={{ cursor: 'default' }}
                      title={`${tok.source_word} (${tok.token_type}, ${tok.pose_source})`}
                    >
                      {tok.gloss}
                    </span>
                  ))}
                </div>
              </article>
            ))}
          </div>
        )}
      </div>
    </section>
  );
}

export default LiveStreamPanel;

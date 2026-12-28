import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from 'react';
import { CaptionBoxStage } from './CaptionBoxStage.tsx';
import { LiveAvatarQueue, type QueueItem } from './liveAvatarQueue.ts';
import './liveAvatarViewport.css';

function useVisiblePage() {
  const [visible, setVisible] = useState(() => document.visibilityState !== 'hidden');
  useEffect(() => {
    const update = () => setVisible(document.visibilityState !== 'hidden');
    document.addEventListener('visibilitychange', update);
    return () => document.removeEventListener('visibilitychange', update);
  }, []);
  return visible;
}

// Each authoritative item owns its own clock and renderer lifetime. A late end
// callback can only finish the matching queue key, never a newer item.
function LiveItem({ item, paused, finish }: { item: QueueItem; paused: boolean; finish: (key: string) => void }) {
  const clock = useRef(0);
  const textClock = useRef(0);
  const [time, setTime] = useState(0);
  const [ready, setReady] = useState(false);
  const [renderError, setRenderError] = useState(false);
  const visible = useVisiblePage();
  const duration = item.clause.end_sec - item.clause.start_sec;
  const captured = item.kind === 'captured_preview' && item.plan !== null && !renderError;
  const complete = useCallback(() => finish(item.key), [finish, item.key]);
  const onReady = useCallback((isReady: boolean, error?: string | null) => {
    setReady(isReady);
    if (error) setRenderError(true);
  }, []);
  useEffect(() => {
    if (!captured || ready) return;
    const timer = window.setTimeout(() => setRenderError(true), 8000);
    return () => window.clearTimeout(timer);
  }, [captured, ready]);
  useEffect(() => {
    if (captured || paused || !visible) return;
    let frame = 0;
    let previous = performance.now();
    const tick = (now: number) => {
      // Match the renderer's bounded elapsed clock. Never skip unread text
      // because a suspended browser tab or slow frame elapsed wall time.
      textClock.current = Math.min(duration, textClock.current + Math.max(0, Math.min(.08, (now - previous)/1000)));
      previous = now;
      setTime(textClock.current);
      if (textClock.current >= duration) complete();
      else frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [captured, paused, visible, duration, complete]);
  return <div className="live-avatar-item" data-testid="live-avatar-item" data-cue-index={item.clause.cue_index} data-preview-kind={captured ? 'captured_preview' : 'text_only'}>
    <div className="live-avatar-captions" aria-live="polite" aria-atomic="true">
      <span className="live-avatar-eyebrow">Cue {item.clause.cue_index} · {item.clause.source_language_label}</span>
      <p data-testid="live-avatar-caption">{item.clause.source_text}</p>
      {item.clause.english_text && item.clause.english_text !== item.clause.source_text && <p className="live-avatar-pivot">{item.clause.english_text}</p>}
    </div>
    <div className="live-avatar-surface">
      {captured && item.plan ? <>
        {!ready && <p className="live-avatar-placeholder" role="status">Preparing built-in preview signer…</p>}
        <div className="live-avatar-motion" aria-hidden={!ready} style={{visibility:ready?'visible':'hidden'}}>
          <CaptionBoxStage plan={item.plan} currentTimeRef={clock} isPlaying={ready && !paused && visible} playbackRate={1}
            videoElement={null} vrmFile={null} exportMode={false} presentation="educator" boxSize="L"
            showGloss={false} showNmm={false} showMotionTrails={false} handClarityMode
            onReadyChange={onReady} onTimeUpdate={setTime} onEnded={complete}/>
        </div>
      </> : <p className="live-avatar-placeholder" role="status">{renderError ? 'Signer unavailable (rendering failed). Captions only.' : 'Sign unavailable. Captions only; no substitute motion.'}</p>}
    </div>
    <p className="live-avatar-kind" role="status">{captured ? (ready ? 'Captured motion · unvalidated · built-in preview signer' : 'Loading signer') : 'Text-only cue'}{paused ? ' · Paused' : ''}</p>
    <progress aria-label="Current live cue progress" max={duration} value={Math.min(duration, captured ? time : textClock.current)}/>
    {item.warnings.length > 0 && <details className="live-avatar-warnings"><summary>Preview limitations ({item.warnings.length})</summary><ul>{item.warnings.map((warning,i)=><li key={i}>{warning}</li>)}</ul></details>}
  </div>;
}

export function LiveAvatarViewport({queue,onDisable}: {queue: LiveAvatarQueue; onDisable: () => void}) {
  const snapshot = useSyncExternalStore(queue.subscribe, queue.getSnapshot, queue.getSnapshot);
  return <section className="stage-column live-avatar-viewport" aria-label="Authoritative live avatar preview" data-testid="live-avatar-viewport">
    <div className="panel">
      <div className="panel-head"><h2>Live avatar preview</h2><span className="panel-meta">Captured-only · unvalidated</span></div>
      <p className="helper-note">Captions are queued in server-emitted order. Signing plays only when the exact captured clip is available, not a retranslated or procedural substitute. Your Studio plan and lesson video stay separate.</p>
      <div className="live-avatar-toolbar">
        <button type="button" className="btn btn--secondary" disabled={!!snapshot.halted} onClick={()=>queue.setPaused(!snapshot.paused)} aria-label={snapshot.paused?'Resume live avatar':'Pause live avatar'}>
          {snapshot.paused?'Resume preview':'Pause preview'}
        </button>
        <button type="button" className="btn btn--ghost" onClick={onDisable}>Return to Studio preview</button>
        <span className="live-avatar-backlog" aria-live="polite" data-testid="live-avatar-backlog">{snapshot.pendingCount} waiting · {snapshot.pendingSeconds.toFixed(1)}s backlog</span>
      </div>
      {snapshot.halted ? <div className="notice-banner notice-banner--amber" role="alert" data-testid="live-avatar-halted">{snapshot.halted} Read finalized captions in the Live Stream panel. Reset that stream before restarting preview.</div>
        : snapshot.active ? <LiveItem key={snapshot.active.key} item={snapshot.active} paused={snapshot.paused} finish={queue.finish}/>
        : <div className="live-avatar-empty" role="status">{snapshot.paused?'Preview paused. Captions continue in the Live Stream panel.':snapshot.preparing?'Preparing exact captured preview…':'Waiting for a finalized live cue. Captions remain available in the Live Stream panel.'}</div>}
    </div>
  </section>;
}

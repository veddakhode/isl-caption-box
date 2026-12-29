import { useEffect, useRef, useState, type ChangeEvent, type CSSProperties, type ReactNode, type RefObject } from 'react';
import { AlertTriangle, BookOpen, Captions, ChevronLeft, Film, GripHorizontal, GripVertical, Hand, Maximize, Minimize, Moon, Pause, Play, RotateCcw, Settings2, Sun, Upload, Volume2, VolumeX } from 'lucide-react';
import type { CaptionPlan } from './types.ts';
import { clampShare, defaultEduLayout, persistEduLayout, portraitMediaBounds, presetVideoShare, readEduLayout, type EduPreset } from './educatorLayout.ts';
import { mountStudioGrainCanvas, type StudioTheme } from './studioTheme.ts';
import './digitalEducator.css';

interface Props {
  theme?: StudioTheme;
  onToggleTheme?: () => void;
  headingRef: RefObject<HTMLHeadingElement>;
  plan: CaptionPlan;
  planUsable: boolean;
  videoUrl: string | null;
  videoName: string | null;
  videoElement: HTMLVideoElement | null;
  videoDuration: number;
  duration: number;
  time: number;
  playing: boolean;
  rate: number;
  playbackError: string | null;
  captionNotice: string | null;
  avatar: { mode: 'builtin' | 'vrm'; name: string; error?: string | null };
  rigReady: boolean;
  renderError: string | null;
  signer: ReactNode;
  onStudio: () => void;
  onVideoRef: (element: HTMLVideoElement | null) => void;
  onVideoMetadata: (element: HTMLVideoElement) => void;
  onVideoTime: (time: number) => void;
  onVideoEnd: () => void;
  onVideoError: (element: HTMLVideoElement) => void;
  onUploadVideo: (event: ChangeEvent<HTMLInputElement>) => void;
  onUploadCaptions: (event: ChangeEvent<HTMLInputElement>) => void;
  onRemoveVideo: () => void;
  onPlayPause: () => void;
  onSeek: (time: number) => void;
  onReset: () => void;
  onRate: (rate: number) => void;
  showGloss: boolean;
  showNmm: boolean;
  handClarity: boolean;
  motionTrails: boolean;
  onGloss: (show: boolean) => void;
  onNmm: (show: boolean) => void;
  onHandClarity: (show: boolean) => void;
  onMotionTrails: (show: boolean) => void;
}
const RATES = [0.5, 0.75, 1, 1.25, 1.5];
const clamp = (value: number, min: number, max: number) => Math.min(max, Math.max(min, value));
const clock = (t: number) => {
  const seconds = Number.isFinite(t) ? Math.max(0, Math.floor(t)) : 0;
  return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')}`;
};

export function DigitalEducator(p: Props) {
  const activeTheme: StudioTheme = p.theme ?? 'day';
  const rootRef = useRef<HTMLDivElement>(null);
  const gridRef = useRef<HTMLDivElement>(null);
  const noiseCanvasRef = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = noiseCanvasRef.current;
    if (!canvas) return;
    return mountStudioGrainCanvas(canvas);
  }, []);
  const [preferences,setPreferences]=useState(readEduLayout);
  const [gridWidth,setGridWidth]=useState(0);
  const precedingSplit=useRef(60);
  const dragStart=useRef<{x:number;y:number;share:number}|null>(null);
  useEffect(()=>persistEduLayout(preferences),[preferences]);
  useEffect(()=>{const node=gridRef.current;if(!node)return;const update=()=>setGridWidth(node.clientWidth);update();const ro=new ResizeObserver(update);ro.observe(node);return()=>ro.disconnect();},[]);
  const usableWidth=Math.max(1,gridWidth-44);
  const stacked=gridWidth>0&&usableWidth<700;
  const arrangement=stacked?'stacked':'wide';
  const choice=preferences[arrangement];
  const layout=choice.preset;
  const portrait=portraitMediaBounds(gridWidth||340,Boolean(p.videoUrl));
  const minShare=stacked?portrait.min:!gridWidth?35:Math.max(35,Math.ceil(360/usableWidth*100));
  const maxShare=stacked?portrait.max:!gridWidth?70:Math.min(70,Math.floor(100-320/usableWidth*100));
  const share=clampShare(choice.video,minShare,maxShare);
  const mobileVideoHeight=Math.round(portrait.total*share/100);
  const mobileSignerHeight=portrait.total-mobileVideoHeight;
  const [cc, setCc] = useState(true);
  const [isl, setIsl] = useState(true);
  const [pivot, setPivot] = useState(true);
  const [captionSize, setCaptionSize] = useState('standard');
  const [volume, setVolume] = useState(1);
  const [muted, setMuted] = useState(false);
  const [fullscreen, setFullscreen] = useState(false);
  const [immersive, setImmersive] = useState(false);
  const [buffering, setBuffering] = useState(false);
  const [fullscreenNotice, setFullscreenNotice] = useState('');
  useEffect(() => {
    if (p.videoElement) { p.videoElement.volume = volume; p.videoElement.muted = muted; }
  }, [p.videoElement, volume, muted]);
  useEffect(() => {
    const check = () => setFullscreen(document.fullscreenElement === rootRef.current);
    document.addEventListener('fullscreenchange', check);
    return () => document.removeEventListener('fullscreenchange', check);
  }, []);
  useEffect(()=>{if(!immersive)return;const esc=(event:KeyboardEvent)=>{if(event.key==="Escape")setImmersive(false);};document.addEventListener("keydown",esc);return ()=>document.removeEventListener("keydown",esc);},[immersive]);
  const toggleFullscreen = async () => {
    setFullscreenNotice('');
    if(immersive){setImmersive(false);return;}
    try {
      if (document.fullscreenElement === rootRef.current) await document.exitFullscreen();
      else if (rootRef.current?.requestFullscreen) await rootRef.current.requestFullscreen();
      else {setImmersive(true);setFullscreenNotice('Immersive player mode; use Exit fullscreen or Escape to return.');}
    } catch { setImmersive(true);setFullscreenNotice('Immersive player mode; use Exit fullscreen or Escape to return.'); }
  };
  const cue = p.planUsable ? p.plan.cues.find(c => p.time >= c.start_sec && p.time <= c.end_sec) : undefined;
  const token = cue?.gloss_tokens.find(t => p.time >= t.start_sec && p.time <= t.end_sec);
  const unavailable = !cue || !token || token.pose_source === 'fingerspell_placeholder';
  const blocked = Boolean(p.renderError);
  const hideSigner = !isl || unavailable || blocked;
  const signStatus = !isl ? 'ISL preview off' : p.renderError ? (p.renderError.startsWith('Educator framing') ? 'Signing frame unavailable · text only' : 'Signer unavailable: WebGL error') : p.avatar.error ? 'Selected avatar failed · built-in fallback only' : !p.planUsable ? 'No matching timed caption plan · signing unavailable' : !cue ? 'No timed sign at this point' : !token || token.pose_source === 'fingerspell_placeholder' ? 'Sign unavailable · text only' : !p.rigReady ? 'Loading preview signer…' : token.pose_origin === 'neural_generated' ? 'AI-generated motion · unvalidated' : token.pose_source === 'lexicon' ? 'Captured motion · unvalidated' : 'Procedural preview · unvalidated';
  const canPlay = p.duration > 0 && (!p.videoUrl || p.videoDuration > 0);
  const chooseLayout=(next: string)=>{
    if(next==='videoOnly'){setIsl(false);return;}
    const preset=next as EduPreset;
    setIsl(true);
    setPreferences(prev=>({...prev,[arrangement]:{preset,video:presetVideoShare(preset,arrangement,prev[arrangement].video)}}));
  };
  const adjustSplit=(value:number)=>setPreferences(prev=>({...prev,[arrangement]:{preset:'custom',video:clampShare(Math.round(value),minShare,maxShare)}}));
  const updateSplit=(clientX:number,clientY:number)=>{
    const start=dragStart.current;
    if(!start)return;
    const delta=stacked?(clientY-start.y)/portrait.total*100:(clientX-start.x)/usableWidth*100;
    adjustSplit(start.share+delta);
  };
  const resetLayouts=()=>setPreferences(defaultEduLayout());
  const captionText = cc && cue ? cue.source_text : cc ? (!p.planUsable ? 'Load matching timed captions for this lesson. Sample captions are not automatically synchronized.' : 'No timed caption at this point.') : 'Captions are off.';
  const eduSpeechPaused = p.playing && !cue;
  return (
    <div className={`educator-shell ${immersive ? "edu-immersive" : ""} ${p.playing ? "is-speech-active" : ""} ${eduSpeechPaused ? "is-speech-paused" : ""}`} data-educator-theme={activeTheme} ref={rootRef} data-testid="educator-view">
      <canvas ref={noiseCanvasRef} className="edu-bg-noise-canvas" aria-hidden="true" />
      <div className="edu-voice-aurora" aria-hidden="true" />
      <header className="edu-header">
        <div className="edu-brand"><span className="edu-brand-mark" aria-hidden="true"><BookOpen size={20}/></span><div><strong>SignSaath</strong><span>Digital Educator · Learning preview</span></div></div>
        <div className="edu-header-actions">
          {p.onToggleTheme && (
            <button
              type="button"
              className="edu-theme-icon-btn"
              onClick={p.onToggleTheme}
              aria-label={activeTheme === 'day' ? 'Switch to Night mode' : 'Switch to Day mode'}
              title={activeTheme === 'day' ? 'Switch to Night mode' : 'Switch to Day mode'}
            >
              {activeTheme === 'day' ? <Moon size={16} aria-hidden="true" /> : <Sun size={16} aria-hidden="true" />}
            </button>
          )}
          <button className="edu-button edu-quiet" onClick={p.onStudio}><ChevronLeft size={18}/> Studio</button>
        </div>
      </header>
      <main className="edu-main">
        <div className="edu-title-row">
          <div className="edu-title"><p className="edu-eyebrow">ACCESSIBLE LEARNING PLAYER</p><h1 ref={p.headingRef} tabIndex={-1}>{p.videoName ? p.videoName.replace(/\.[^.]+$/, '') : 'Lesson preview'}</h1><p className="edu-subtitle">Watch, read, and preview signing together.</p></div>

        </div>
        <div className="edu-workspace">
          <div className={`edu-grid ${stacked ? "edu-stacked" : ""} ${!cc ? "edu-cc-off" : ""} ${!isl ? "edu-isl-off" : ""} ${isl && layout==="focus" ? "edu-signer-focus" : ""}`} ref={gridRef} style={{'--edu-video-fr': `${share}fr`, '--edu-sign-fr': `${100-share}fr`, '--edu-mobile-video': `${mobileVideoHeight}px`, '--edu-mobile-signer': `${mobileSignerHeight}px`} as CSSProperties}>
            <section className="edu-video-panel" aria-label="Lesson video" aria-hidden={isl && layout==="focus"}>
              <div className="edu-panel-heading"><div><Film size={17}/><h2>Lesson video</h2></div><span>{p.videoUrl ? 'Local file' : 'Not loaded'}</span></div>
              <div className={`edu-video-surface ${p.videoUrl ? "" : "edu-video-surface--empty"}`}>
                {p.videoUrl ? <video key={p.videoUrl} ref={p.onVideoRef} src={p.videoUrl} playsInline preload="metadata" onLoadedMetadata={e => p.onVideoMetadata(e.currentTarget)} onTimeUpdate={e => p.onVideoTime(e.currentTarget.currentTime)} onEnded={p.onVideoEnd} onError={e=>p.onVideoError(e.currentTarget)} onWaiting={()=>setBuffering(true)} onPlaying={()=>setBuffering(false)} onCanPlay={()=>setBuffering(false)} /> : <div className="edu-video-empty"><span className="edu-empty-icon"><Film size={36}/></span><h3>No lesson video loaded</h3><p>Upload a video from your device, or play the timed caption preview without one.</p><label className="edu-button edu-light-button"><Upload size={18}/> Upload lesson video<input type="file" aria-label="Upload lesson video" accept="video/*" onChange={p.onUploadVideo}/></label></div>}
                {p.videoUrl && p.playbackError && <div className="edu-media-notice" role="alert"><AlertTriangle size={19}/>{p.playbackError}</div>}
                {p.videoUrl && !p.videoDuration && !p.playbackError && <div className="edu-media-notice" role="status">Loading video…</div>}
                {p.videoUrl && p.videoDuration>0 && buffering && p.playing && !p.playbackError && <div className="edu-media-notice" role="status">Buffering…</div>}
              </div>
              <div className="edu-video-footer"><span>{p.videoUrl ? 'Video stays on this device; matching caption timing is user-supplied.' : 'Captions are timed text, not automatic video transcription.'}</span>{p.videoUrl && <button className="edu-text-button" onClick={p.onRemoveVideo}>Remove video</button>}</div>
            </section>
            <div role="separator" aria-label="Resize video and signer panels" aria-orientation={stacked?'horizontal':'vertical'} aria-valuemin={minShare} aria-valuemax={maxShare} aria-valuenow={share} aria-valuetext={`${share}% video, ${100-share}% signer`} tabIndex={0} className="edu-divider"
              onFocus={()=>{precedingSplit.current=share;}}
              onPointerDown={e=>{precedingSplit.current=share;dragStart.current={x:e.clientX,y:e.clientY,share};e.currentTarget.setPointerCapture(e.pointerId);}}
              onPointerMove={e=>{if(e.currentTarget.hasPointerCapture(e.pointerId))updateSplit(e.clientX,e.clientY);}}
              onPointerUp={()=>{dragStart.current=null;const snap=[35,40,50,60,65,70].find(n=>Math.abs(n-share)<=2);if(snap!==undefined)adjustSplit(snap);}}
              onPointerCancel={()=>{dragStart.current=null;adjustSplit(precedingSplit.current);}}
              onDoubleClick={()=>chooseLayout('balanced')}
              onKeyDown={e=>{let next:number|undefined;const step=e.shiftKey?10:5;if((!stacked&&e.key==='ArrowLeft')||(stacked&&e.key==='ArrowUp'))next=share-step;if((!stacked&&e.key==='ArrowRight')||(stacked&&e.key==='ArrowDown'))next=share+step;if(e.key==='Home')next=maxShare;if(e.key==='End')next=minShare;if(e.key==='Escape')next=precedingSplit.current;if(next!==undefined){e.preventDefault();adjustSplit(next);}}}>
              {stacked?<GripHorizontal size={18}/>:<GripVertical size={18}/>}<span className="edu-split-value" aria-hidden="true">{share}%/{100-share}%</span>
            </div>
            <section className="edu-signer-panel" aria-label="Indian Sign Language preview" aria-hidden={!isl}>
              <div className="edu-panel-heading"><div><Hand size={17}/><h2>ISL signing preview</h2></div><span>{p.avatar.mode === 'vrm' ? 'Local VRM' : 'Built-in rig'}</span></div>
              <div className="edu-sign-status" role={p.avatar.error || blocked ? 'alert' : undefined}><AlertTriangle size={15}/><span>{signStatus}</span></div>
              <div className="edu-signer-surface">
                <div data-testid="educator-signer-content" aria-hidden={hideSigner} className={`edu-signer-content ${hideSigner ? 'edu-signer-hidden' : ''}`}>{p.signer}</div>
                {hideSigner && <div className="edu-signer-empty"><Hand size={34}/><h3>{!isl ? 'ISL preview is off' : blocked ? 'Signer unavailable' : !cue ? 'Waiting for a timed cue' : 'Sign unavailable'}</h3><p>{!isl ? 'Turn ISL back on whenever you want.' : blocked ? 'WebGL could not render the signer.' : !cue ? 'No timed caption is active.' : cc ? 'Read the caption below. No verified motion is available.' : 'Turn CC on to read the available text.'}</p></div>}
              </div>
            </section>
            <section hidden={!cc} className={`edu-captions edu-captions--${captionSize}`} aria-label="Separate closed captions" data-testid="educator-captions">
              <div className="edu-caption-label"><Captions size={19}/><span>CLOSED CAPTIONS</span><span className="edu-caption-language">{p.plan.source_language_label}</span></div>
              <p className="edu-caption-text" lang={p.plan.source_language.split('_')[0]} dir="auto" aria-live="polite">{captionText}</p>
              {cc && cue && pivot && p.plan.source_language !== 'eng_Latn' && cue.english_text && <p className="edu-caption-pivot" lang="en">{cue.english_text}</p>}
            </section>
            <section className="edu-transport" aria-label="Lesson playback controls">
              <div className="edu-seek-row"><span>{clock(p.time)}</span><input type="range" aria-label="Seek lesson timeline" min={0} max={Math.max(0.01,p.duration)} step={0.01} value={clamp(p.time,0,Math.max(0,p.duration))} disabled={!canPlay} onChange={e => p.onSeek(Number(e.target.value))}/><span>{clock(p.duration)}</span></div>
              <div className="edu-control-row">
                <button className="edu-button edu-primary" onClick={p.onPlayPause} disabled={!canPlay} aria-label={p.playing ? 'Pause lesson' : 'Play lesson'}>{p.playing ? <Pause size={20}/> : <Play size={20}/>}<span>{p.playing ? 'Pause' : 'Play'}</span></button>
                <button className="edu-button edu-quiet" aria-label="Replay 10 seconds" onClick={() => p.onSeek(Math.max(0,p.time-10))} disabled={!canPlay}><RotateCcw size={17}/> 10s</button>
                <button className="edu-button edu-quiet" aria-label="Restart lesson" onClick={p.onReset} disabled={!canPlay}>Restart</button>
                <div className="edu-audio" aria-label="Audio controls">
                  <button className="edu-button edu-quiet edu-icon-button" aria-label={muted ? 'Unmute audio' : 'Mute audio'} aria-pressed={muted} disabled={!p.videoUrl} onClick={() => setMuted(!muted)}>{muted ? <VolumeX size={20}/> : <Volume2 size={20}/>}</button>
                  <input type="range" aria-label="Volume" min={0} max={1} step={0.05} value={volume} disabled={!p.videoUrl} onChange={e => {setVolume(Number(e.target.value));setMuted(false);}}/>
                </div>
                <label className="edu-speed"><span>Speed</span><select aria-label="Playback speed" value={p.rate} onChange={e => p.onRate(Number(e.target.value))}>{RATES.map(rate => <option key={rate} value={rate}>{rate}×</option>)}</select></label>
                <button className="edu-button edu-quiet" aria-label={fullscreen || immersive ? 'Exit fullscreen' : 'Fullscreen'} onClick={toggleFullscreen}>{fullscreen || immersive ? <Minimize size={18}/> : <Maximize size={18}/>}<span className="edu-wide-label">{fullscreen || immersive ? 'Exit fullscreen' : 'Fullscreen'}</span></button>
              </div>
              <div className="edu-accessibility-row" aria-label="Accessibility and layout controls">
                <button className={`edu-button edu-switch ${cc ? 'edu-on' : ''}`} aria-label="Closed captions" aria-pressed={cc} onClick={() => setCc(!cc)}><Captions size={19}/><span>CC</span><strong>{cc ? 'On' : 'Off'}</strong></button>
                <button className={`edu-button edu-switch ${isl ? 'edu-on' : ''}`} aria-label="Indian Sign Language preview" aria-pressed={isl} onClick={() => setIsl(!isl)}><Hand size={19}/><span>ISL</span><strong>{isl ? 'On' : 'Off'}</strong></button>
                <label className="edu-layout"><span>Layout</span><select aria-label="Player layout" value={isl ? layout : 'videoOnly'} onChange={e=>chooseLayout(e.target.value)}><option value="balanced">Balanced</option><option value="equal">Equal</option><option value="signer">Signer emphasis</option><option value="video">Video emphasis</option><option value="focus">Signer focus</option><option value="videoOnly">Video only</option>{layout==='custom'&&<option value="custom">Custom split</option>}</select></label>
              </div>
              {p.duration > 0 && p.time >= p.duration - .05 && !p.playing && <p className="edu-inline-notice" role="status">Lesson complete. Choose Replay or Restart to review.</p>}
              {fullscreenNotice && <p className="edu-inline-notice" role="status">{fullscreenNotice}</p>}
            </section>
          </div>
        </div>
        <div className="edu-bottom">
          <section className="edu-input-card"><div><h2>Lesson materials</h2><p>Use your local video and matching timed captions. Reattach captions after replacing the video.</p>{p.captionNotice && <p role="status">{p.captionNotice}</p>}</div><div className="edu-input-actions"><label className="edu-button edu-quiet"><Upload size={16}/> {p.videoUrl ? 'Replace video' : 'Choose video'}<input type="file" aria-label="Choose or replace lesson video" accept="video/*" onChange={p.onUploadVideo}/></label><label className="edu-button edu-quiet"><Captions size={17}/> Load captions<input type="file" aria-label="Load timed captions" accept=".srt,.vtt,.txt" onChange={p.onUploadCaptions}/></label><button className="edu-button edu-quiet" onClick={p.onStudio}>Edit plan in Studio</button></div></section>
          <details className="edu-settings"><summary><Settings2 size={19}/> Accessibility settings</summary><div className="edu-settings-grid"><div className="edu-layout-adjust"><span>Signer size: {100-share}%</span><button className="edu-button edu-quiet" aria-label="Decrease signer size" disabled={!isl||layout==='focus'||share>=maxShare} onClick={()=>adjustSplit(share+5)}>−</button><button className="edu-button edu-quiet" aria-label="Increase signer size" disabled={!isl||layout==='focus'||share<=minShare} onClick={()=>adjustSplit(share-5)}>+</button><button className="edu-button edu-quiet" onClick={resetLayouts}>Reset layout</button></div><label>Caption size<select value={captionSize} onChange={e => setCaptionSize(e.target.value)}><option value="standard">Standard</option><option value="large">Large</option><option value="extra">Extra large</option></select></label><label><input type="checkbox" checked={pivot} onChange={e=>setPivot(e.target.checked)}/> English translation (when available)</label><label><input type="checkbox" checked={p.showGloss} onChange={e=>p.onGloss(e.target.checked)}/> Gloss labels</label><label><input type="checkbox" checked={p.showNmm} onChange={e=>p.onNmm(e.target.checked)}/> Facial marker badges</label><label><input type="checkbox" checked={p.handClarity} onChange={e=>p.onHandClarity(e.target.checked)}/> Hand clarity</label><label><input type="checkbox" checked={p.motionTrails} onChange={e=>p.onMotionTrails(e.target.checked)}/> Motion trails</label></div></details>
        </div>
        <p className="edu-trust"><AlertTriangle size={15}/> Signing is an unvalidated preview, not a replacement for an ISL interpreter. Use the captions when motion is missing or uncertain.</p>
      </main>
    </div>
  );
}

import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { flushSync } from 'react-dom';
import {
  Check,
  Copy,
  Download,
  ExternalLink,
  FileJson,
  FileText,
  Film,
  GripHorizontal,
  Languages,
  Pause,
  Play,
  Radio,
  RotateCcw,
  Share2,
  SlidersHorizontal,
  Sparkles,
  Upload,
  UserRound,
  AlertTriangle,
} from 'lucide-react';
import './studioWorkspace.css';
import { CaptionBoxStage, type CaptionBoxStageHandle } from './CaptionBoxStage.tsx';
import { isExportModeUrl, registerExportHook } from './exportHook.ts';
import { LOCAL_AVATAR_URL, localAvatarSelected, checkAvatarFileSelection } from './avatarPolicy.ts';
import { validateLocalVideoFile, validateVideoMetadata, probeLocalVideo } from './localMedia.ts';
import { LiveStreamPanel } from './LiveStreamPanel.tsx';
import { LiveAvatarViewport } from './LiveAvatarViewport.tsx';
import { LiveAvatarQueue, type StreamPlanRequest, type StreamPlanResult } from './liveAvatarQueue.ts';
import { DigitalEducator } from './DigitalEducator.tsx';
import { parseCaptionPlan, readPlanResponse, PLAN_LIMITS } from './planValidation.ts';
import { SAMPLE_PLANS } from './samplePlans.ts';
import {
  buildCaptionPlanOffline,
  captionPlanToSrt,
  formatSrtTime,
  parseSubtitlesOrScript,
} from './subtitles.ts';
import {
  NMM_LABELS,
  type BoxSize,
  type CaptionPlan,
} from './types.ts';
import type { StreamClause } from './useLiveStream.ts';

type InspectorTab = 'script' | 'live' | 'avatar' | 'export';
type StudioTheme = 'quiet-teal' | 'ivory-indigo' | 'night-ink';
function parseStudioTheme(value: string | null): StudioTheme {
  return value === 'ivory-indigo' || value === 'night-ink' ? value : 'quiet-teal';
}
const STUDIO_THEME_KEY = 'signsaath.studio.theme';
function readStudioTheme(): StudioTheme {
  try { return parseStudioTheme(localStorage.getItem(STUDIO_THEME_KEY)); }
  catch { return 'quiet-teal'; }
}

const SPEEDS = [0.5, 0.75, 1, 1.25, 1.5, 2] as const;
const BOX_SIZES: BoxSize[] = ['S', 'M', 'L'];

function formatClock(sec: number): string {
  const s = Math.max(0, sec);
  const m = Math.floor(s / 60);
  const rem = Math.floor(s % 60);
  const tenth = Math.floor((s - Math.floor(s)) * 10);
  return `${String(m).padStart(2, '0')}:${String(rem).padStart(2, '0')}.${tenth}`;
}

function downloadBlob(content: string, filename: string, mime: string): void {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

const DEFAULT_SCRIPT = `Hello! Welcome to accessible video captions.
Tomorrow, where does the morning train leave?
Do you need help right now?
Please do not wait outside the station.`;

const MAX_EMBEDDED_CAPTION_LEN = 2000;
const SOURCE_LANG_RE = /^[a-zA-Z0-9_-]{2,32}$/;

function isAllowedEmbeddedOrigin(origin: string): boolean {
  if (!origin || origin === 'null') return false;
  if (origin === window.location.origin) return true;
  try {
    const parsed = new URL(origin);
    if (parsed.protocol === 'chrome-extension:') return true;
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') return false;
    const host = parsed.hostname.toLowerCase();
    if (host === 'localhost' || host === '127.0.0.1' || host === '[::1]') return true;
    // Allow embedding YouTube video hosts when running inside an iframe drawer from the Chrome extension.
    if (window.parent !== window) {
      return (
        host === 'youtube.com' ||
        host.endsWith('.youtube.com') ||
        host === 'youtube-nocookie.com' ||
        host.endsWith('.youtube-nocookie.com') ||
        host === 'youtu.be'
      );
    }
    return false;
  } catch {
    return false;
  }
}

function parseEmbeddedCaptionMessage(data: unknown): { text: string; sourceLang?: string } | null {
  if (typeof data !== 'object' || data === null || Array.isArray(data)) return null;
  const record = data as Record<string, unknown>;
  if (record.type !== 'ISL_CAPTION_UPDATE') return null;

  // Support both direct { type, text, source_lang? } and extension envelope { type, payload: { text, sourceLanguage? } }.
  const payload =
    typeof record.payload === 'object' && record.payload !== null && !Array.isArray(record.payload)
      ? (record.payload as Record<string, unknown>)
      : null;

  const rawText = typeof record.text === 'string' ? record.text : payload && typeof payload.text === 'string' ? payload.text : '';
  const text = rawText.trim();
  if (!text || text.length > MAX_EMBEDDED_CAPTION_LEN) return null;

  const rawLang =
    typeof record.source_lang === 'string'
      ? record.source_lang
      : payload && typeof payload.sourceLanguage === 'string'
        ? payload.sourceLanguage
        : undefined;
  const trimmedLang = rawLang?.trim();
  const sourceLang = trimmedLang && SOURCE_LANG_RE.test(trimmedLang) ? trimmedLang : undefined;

  return { text, sourceLang };
}

function boundedOfflinePlan(text: string): CaptionPlan {
  if (text.length > PLAN_LIMITS.text) throw new Error('Caption text is too long.');
  const { cues } = parseSubtitlesOrScript(text);
  const duration = Math.max(1.5, ...cues.map(c => c.end_sec)) + .45;
  if (cues.length > PLAN_LIMITS.cues || !Number.isFinite(duration) || duration > PLAN_LIMITS.seconds ||
      Math.ceil(duration * 30) + 1 > PLAN_LIMITS.frames) throw new Error('Caption timeline exceeds the preview limit.');
  const result = buildCaptionPlanOffline(text, 30);
  if (!parseCaptionPlan(result)) throw new Error('Caption timeline is invalid.');
  return result;
}

type PlanApiResult =
  | { ok: true; plan: CaptionPlan }
  | { ok: false; apiState: 'online' | 'offline'; notice: string };

async function requestPipelinePlan(
  text: string,
  format: 'srt' | 'vtt' | 'text',
  sourceLang: string,
): Promise<PlanApiResult> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), 15000);
  try {
    const response = await fetch('/api/plan', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        text,
        format,
        source_lang: sourceLang,
        fps: 30,
      }),
      signal: controller.signal,
    });
    if (response.ok) {
      const payload = await readPlanResponse(response);
      if (payload) {
        return { ok: true, plan: payload };
      }
      return {
        ok: false,
        apiState: 'offline',
        notice: 'Pipeline API returned an incompatible CaptionPlan payload — fell back to offline planner.',
      };
    }
    if (response.status >= 400 && response.status < 500) {
      const detail = ` (HTTP ${response.status})`;
      return {
        ok: false,
        apiState: 'online',
        notice: `Pipeline API rejected input${detail} — fell back to offline planner.`,
      };
    }
    return {
      ok: false,
      apiState: 'offline',
      notice: `Pipeline API returned HTTP ${response.status} — fell back to offline planner.`,
    };
  } catch {
    return {
      ok: false,
      apiState: 'offline',
      notice: 'Could not reach /api/plan — fell back to local offline planner.',
    };
  } finally {
    window.clearTimeout(timer);
  }
}

export function App() {
  const exportMode = useMemo(() => isExportModeUrl(), []);
  const [educatorMode, setEducatorMode] = useState(() => new URLSearchParams(window.location.search).get("view") === "educator");
  // Switching views removes the invoking control. Keep keyboard focus in the new
  // view, but do not steal focus on a direct-link initial mount.
  const pendingViewFocus = useRef(false);
  const educatorHeading = useRef<HTMLHeadingElement>(null);
  const studioEducatorButton = useRef<HTMLButtonElement>(null);
  useLayoutEffect(() => {
    if (!pendingViewFocus.current) return;
    pendingViewFocus.current = false;
    (educatorMode ? educatorHeading.current : studioEducatorButton.current)?.focus();
  }, [educatorMode]);
  const stageRef = useRef<CaptionBoxStageHandle | null>(null);
  const studioScriptInput = useRef<HTMLTextAreaElement | null>(null);
  const studioToolsHeading = useRef<HTMLHeadingElement | null>(null);
  const studioPreviewHeading = useRef<HTMLHeadingElement | null>(null);
  const currentTimeRef = useRef<number>(0);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const pipDragRef = useRef<{ startX: number; startY: number; origX: number; origY: number } | null>(null);
  const lastEmbeddedKeyRef = useRef<string>('');
  const healthCheckSeqRef = useRef<number>(0);

  const [plan, setPlan] = useState<CaptionPlan>(SAMPLE_PLANS[0].plan);
  const [selectedPreset, setSelectedPreset] = useState<string>('en');
  const [scriptInput, setScriptInput] = useState<string>(DEFAULT_SCRIPT);
  const [currentTime, setCurrentTime] = useState<number>(0);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [embeddedLivePlaying, setEmbeddedLivePlaying] = useState<boolean>(false);
  const [playbackRate, setPlaybackRate] = useState<number>(1);
  const [boxSize, setBoxSize] = useState<BoxSize>('M');
  const [showGloss, setShowGloss] = useState<boolean>(true);
  const [showNmm, setShowNmm] = useState<boolean>(true);
  const [showMotionTrails, setShowMotionTrails] = useState<boolean>(true);
  const [handClarityMode, setHandClarityMode] = useState<boolean>(true);
  const [pipEnabled, setPipEnabled] = useState<boolean>(true);
  const [pipOffset, setPipOffset] = useState<{ x: number; y: number }>({ x: 20, y: 20 });

  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const activeVideoUrlRef=useRef<string|null>(null);
  activeVideoUrlRef.current=videoUrl;
  const videoUploadRef=useRef<AbortController|null>(null);
  useEffect(()=>()=>videoUploadRef.current?.abort(),[]);
  const [captionAssociation, setCaptionAssociation] = useState<{videoUrl: string; plan: CaptionPlan} | null>(null);
  const [videoEl, setVideoEl] = useState<HTMLVideoElement | null>(null);
  const [videoName, setVideoName] = useState<string | null>(null);
  const [videoDuration, setVideoDuration] = useState(0);
  const [educatorPlaybackError, setEducatorPlaybackError] = useState<string | null>(null);
  const [educatorRenderError, setEducatorRenderError] = useState<string | null>(null);
  const [educatorGloss, setEducatorGloss] = useState(false);
  const [educatorNmm, setEducatorNmm] = useState(false);
  const [educatorTrails, setEducatorTrails] = useState(false);
  const educatorDuration = educatorMode && videoUrl && videoDuration > 0 ? videoDuration : plan.duration_sec;

  const [vrmFile, setVrmFile] = useState<File | null>(null);
  const [useLocalMount, setUseLocalMount] = useState(() => localAvatarSelected(window.location.search));
  const selectedAvatarUrl = useLocalMount ? LOCAL_AVATAR_URL : null;
  const [isDraggingVrm, setIsDraggingVrm] = useState<boolean>(false);
  const [avatarStatus, setAvatarStatus] = useState<{
    mode: 'builtin' | 'vrm';
    name: string;
    vrmVersion?: string;
    error?: string | null;
  }>({ mode: 'builtin', name: 'Built-in Fallback Signer', error: null });

  const [usePipelineApi, setUsePipelineApi] = useState<boolean>(false);
  const [activeTab, setActiveTab] = useState<InspectorTab>('script');
  const [studioTheme, setStudioTheme] = useState<StudioTheme>(readStudioTheme);
  const [autoLiveEnabled, setAutoLiveEnabled] = useState(false);
  const livePlanRequester = useRef<((request: StreamPlanRequest, signal: AbortSignal) => Promise<StreamPlanResult>) | null>(null);
  const [liveQueue] = useState(() => new LiveAvatarQueue({
    fetchPlan: (request, signal) => livePlanRequester.current?.(request, signal) ?? Promise.resolve({ kind: 'cancelled' }),
    validatePlan: parseCaptionPlan,
  }));
  const registerLiveRequester = useCallback((requester: typeof livePlanRequester.current) => {
    livePlanRequester.current = requester;
    if (!requester) liveQueue.clear();
  }, [liveQueue]);
  const [apiState, setApiState] = useState<'idle' | 'checking' | 'online' | 'offline'>('idle');
  const [isGenerating, setIsGenerating] = useState<boolean>(false);
  const [plannerNotice, setPlannerNotice] = useState<string | null>(null);
  const [copiedCmd, setCopiedCmd] = useState<boolean>(false);
  const [isRigReady, setIsRigReady] = useState<boolean>(false);
  const planRequestSeqRef = useRef<number>(0);
  const invalidatePlanRequest = useCallback(() => {
    ++planRequestSeqRef.current;
    setIsGenerating(false);
  }, []);


  const setAutoLivePreview = useCallback((enabled: boolean) => {
    if (enabled) {
      invalidatePlanRequest();
      videoRef.current?.pause();
      setIsPlaying(false);
      setPlannerNotice(null);
      setIsRigReady(false);
    }
    liveQueue.setEnabled(enabled);
    setAutoLiveEnabled(enabled);
  }, [invalidatePlanRequest, liveQueue]);
  useEffect(() => {
    if (activeTab !== 'live' || educatorMode || exportMode) {
      liveQueue.setEnabled(false);
      setAutoLiveEnabled(false);
    }
  }, [activeTab, educatorMode, exportMode, liveQueue]);
  useEffect(() => () => liveQueue.setEnabled(false), [liveQueue]);

  const exportCommand = useMemo(
    () =>
      `node scripts/export_overlay.mjs --plan caption-plan-${plan.source_language}.json --out isl-overlay-${plan.source_language}.webm --fps ${plan.fps}`,
    [plan.fps, plan.source_language],
  );

  // Set transparent body class cleanly for Playwright ?export=1 capture.
  useEffect(() => {
    if (exportMode) {
      document.documentElement.classList.add('is-export-mode');
      document.body.classList.add('is-export-mode');
    } else {
      document.documentElement.classList.remove('is-export-mode');
      document.body.classList.remove('is-export-mode');
    }
  }, [exportMode]);

  // Keep optional mode background consistent in full-page and immersive layouts.
  useEffect(() => {
    const active = educatorMode && !exportMode;
    document.title = exportMode ? 'Overlay export | SignSaath' : active ? 'Digital Educator | SignSaath' : 'SignSaath Studio';
    document.documentElement.classList.toggle('is-educator-mode', active);
    document.body.classList.toggle('is-educator-mode', active);
    return () => {document.documentElement.classList.remove('is-educator-mode');document.body.classList.remove('is-educator-mode');};
  }, [educatorMode, exportMode]);

  // Register deterministic export hook on window.__ISL_EXPORT_API__.
  useEffect(() => {
    const unregister = registerExportHook({
      getDuration: () => plan.duration_sec,
      getFps: () => plan.fps,
      setTime: (t: number) => {
        flushSync(() => {
          currentTimeRef.current = t;
          setCurrentTime(t);
          setIsPlaying(false);
          setEmbeddedLivePlaying((prev) => (prev ? false : prev));
        });
        stageRef.current?.renderTimeExact(t, true);
      },
      loadPlan: (nextPlan: CaptionPlan) => {
        invalidatePlanRequest();
        flushSync(() => {
          setPlan(nextPlan);
          setSelectedPreset('custom');
          currentTimeRef.current = 0;
          setCurrentTime(0);
          setIsPlaying(false);
          setEmbeddedLivePlaying(false);
        });
        stageRef.current?.renderTimeExact(0, true);
      },
      getState: () =>
        stageRef.current?.getStateSnapshot() ?? {
          ready: false,
          timeSec: currentTimeRef.current,
          durationSec: plan.duration_sec,
          fps: plan.fps,
          cueId: null,
          activeGloss: null,
          avatarMode: 'builtin',
          avatarName: avatarStatus.name,
          sourceLanguage: plan.source_language,
          planVersion: plan.version,
          translationBackend: plan.translation_backend,
          exportMode,
        },
    });
    return unregister;
  }, [plan, avatarStatus.name, exportMode, invalidatePlanRequest]);

  // Receive live caption updates from the Chrome extension's 3D iframe drawer or same-origin host.
  useEffect(() => {
    const onMessage = (event: MessageEvent) => {
      if (event.source !== window && event.source !== window.parent) return;
      if (!isAllowedEmbeddedOrigin(event.origin)) return;

      const parsed = parseEmbeddedCaptionMessage(event.data);
      if (!parsed) return;

      const dedupeKey = `${parsed.sourceLang ?? ''}|${parsed.text}`;
      if (dedupeKey === lastEmbeddedKeyRef.current) return;
      lastEmbeddedKeyRef.current = dedupeKey;

      let nextPlan: CaptionPlan;
      try { nextPlan = boundedOfflinePlan(parsed.text); }
      catch { setPlannerNotice('Caption update rejected; previous preview unchanged.'); return; }
      invalidatePlanRequest();
      setPlan(nextPlan);
      setSelectedPreset('live');
      setScriptInput(parsed.text);
      currentTimeRef.current = 0;
      setCurrentTime(0);
      if (exportMode) {
        setEmbeddedLivePlaying(true);
      } else {
        setIsPlaying(true);
      }
    };

    window.addEventListener('message', onMessage);
    return () => window.removeEventListener('message', onMessage);
  }, [exportMode, invalidatePlanRequest]);

  // Clean up object URL for uploaded video on replace/unmount.
  useEffect(() => {
    return () => {
      if (videoUrl) URL.revokeObjectURL(videoUrl);
    };
  }, [videoUrl]);

  const handleVideoRef = useCallback((el: HTMLVideoElement | null) => {
    videoRef.current = el;
    setVideoEl((prev) => (prev === el ? prev : el));
  }, []);

  // Probe optional Python backend when toggle is flipped ON.
  const handleToggleApi = useCallback(async (checked: boolean) => {
    const seq = ++healthCheckSeqRef.current;
    invalidatePlanRequest();
    setUsePipelineApi(checked);
    setPlannerNotice(null);
    if (!checked) {
      setApiState('idle');
      return;
    }
    setApiState('checking');
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), 2500);
    try {
      const res = await fetch('/api/health', { method: 'GET', signal: controller.signal });
      if (seq !== healthCheckSeqRef.current) return;
      if (!res.ok) {
        setApiState('offline');
        setPlannerNotice(`Pipeline API returned HTTP ${res.status} — using local offline planner automatically.`);
        return;
      }
      const data = (await res.json().catch(() => null)) as {
        status?: string;
        lexicon_entries?: number;
        translation_neural_available?: boolean;
      } | null;
      if (seq !== healthCheckSeqRef.current) return;
      if (!data || data.status !== 'ok') {
        setApiState('offline');
        setPlannerNotice('Endpoint at /api/health did not return a valid Pipeline API payload — using local offline planner.');
        return;
      }
      setApiState('online');
      const countText = typeof data.lexicon_entries === 'number' ? `, ${data.lexicon_entries} configured entries (not validated signs)` : '';
      const modeText = data.translation_neural_available
        ? 'IndicTrans2 neural MT ready'
        : 'heuristic fallback mode (neural IndicTrans2 not installed)';
      setPlannerNotice(`Pipeline API online — ${modeText}${countText}.`);
    } catch {
      if (seq !== healthCheckSeqRef.current) return;
      setApiState('offline');
      setPlannerNotice('No backend detected at http://127.0.0.1:8000 — using local offline planner.');
    } finally {
      window.clearTimeout(timer);
    }
  }, [invalidatePlanRequest]);

  const seekTo = useCallback(
    (timeSec: number) => {
      const clamped = Math.max(0, Math.min(educatorMode ? educatorDuration : plan.duration_sec, timeSec));
      currentTimeRef.current = clamped;
      setCurrentTime(clamped);
      if (videoRef.current && videoUrl) {
        const vDur = Number.isFinite(videoRef.current.duration) ? videoRef.current.duration : clamped;
        videoRef.current.currentTime = Math.min(clamped, Math.max(0, vDur - (educatorMode ? 0 : 0.05)));
      }
      stageRef.current?.renderTimeExact(Math.min(clamped, plan.duration_sec), true);
      currentTimeRef.current = clamped;
    },
    [plan.duration_sec, videoUrl, educatorMode, educatorDuration],
  );

  const handlePlayPause = useCallback(() => {
    if (isPlaying) {
      setIsPlaying(false);
      videoRef.current?.pause();
    } else {
      if (educatorMode) setEducatorPlaybackError(null);
      if (currentTimeRef.current >= (educatorMode ? educatorDuration : plan.duration_sec) - 0.05) {
        seekTo(0);
      }
      setIsPlaying(true);
      if (videoRef.current && videoUrl) {
        videoRef.current.playbackRate = playbackRate;
        videoRef.current.play().catch(() => {
          if (educatorMode) { setIsPlaying(false); setEducatorPlaybackError("Video could not start. Try Play again or choose another video."); }
        });
      }
    }
  }, [isPlaying, plan.duration_sec, playbackRate, seekTo, videoUrl, educatorMode, educatorDuration]);

  const handleReset = useCallback(() => {
    setIsPlaying(false);
    videoRef.current?.pause();
    seekTo(0);
  }, [seekTo]);

  const handleSpeedChange = useCallback((rate: number) => {
    setPlaybackRate(rate);
    if (videoRef.current) videoRef.current.playbackRate = rate;
  }, []);

  const handleSelectPreset = useCallback((presetId: string) => {
    const entry = SAMPLE_PLANS.find((p) => p.id === presetId);
    if (!entry) return;
    invalidatePlanRequest();
    setSelectedPreset(presetId);
    setPlan(entry.plan);
    setScriptInput(entry.plan.cues.map((c) => c.source_text).join('\n'));
    setPlannerNotice(null);
    setIsPlaying(false);
    videoRef.current?.pause();
    currentTimeRef.current = 0;
    setCurrentTime(0);
  }, [invalidatePlanRequest]);

  const handleGeneratePlan = useCallback(async () => {
    const trimmed = scriptInput.trim();
    if (!trimmed) {
      setPlannerNotice('Paste a script or upload an .srt / .vtt file first.');
      return;
    }

    const seq = ++planRequestSeqRef.current;
    setIsGenerating(true);
    setPlannerNotice(null);
    try {
      if (trimmed.length > PLAN_LIMITS.text) throw new Error('Caption text is too long.');
      const parsed = parseSubtitlesOrScript(trimmed);
      if (usePipelineApi) {
        const result = await requestPipelinePlan(trimmed, parsed.format, 'auto');
        if (seq !== planRequestSeqRef.current) return;
        if (result.ok) {
          setApiState('online');
          setPlan(result.plan);
          setCaptionAssociation(videoUrl && parsed.format !== 'text' ? {videoUrl, plan: result.plan} : null);
          setSelectedPreset('api');
          setIsPlaying(false);
          videoRef.current?.pause();
          currentTimeRef.current = 0;
          setCurrentTime(0);
          setPlannerNotice(
            `Generated via live Pipeline API (${result.plan.source_language_label} · ${result.plan.translation_backend}).`,
          );
          return;
        }
        setApiState(result.apiState);
        setPlannerNotice(result.notice);
      }

      const localPlan = boundedOfflinePlan(trimmed);
      setPlan(localPlan);
      setCaptionAssociation(videoUrl && parsed.format !== 'text' ? {videoUrl, plan: localPlan} : null);
      setSelectedPreset('custom');
      setIsPlaying(false);
      currentTimeRef.current = 0;
      setCurrentTime(0);
    } catch {
      if (seq === planRequestSeqRef.current) setPlannerNotice('Caption plan rejected. Split the clip or correct timestamps; previous preview unchanged.');
    } finally {
      if (seq === planRequestSeqRef.current) {
        setIsGenerating(false);
      }
    }
  }, [scriptInput, usePipelineApi, videoUrl]);

  const handleSelectStreamClause = useCallback(
    async (clause: StreamClause) => {
      const clauseText = clause.source_text.trim() || clause.english_text.trim();
      if (!clauseText) return;

      const seq = ++planRequestSeqRef.current;
      setScriptInput(clauseText);
      setPlannerNotice(null);
      videoRef.current?.pause();

      if (usePipelineApi) {
        setIsGenerating(true);
        try {
          const parsed = parseSubtitlesOrScript(clauseText);
          const result = await requestPipelinePlan(
            clauseText,
            parsed.format,
            clause.source_language || 'auto',
          );
          if (seq !== planRequestSeqRef.current) return;
          if (result.ok) {
            setApiState('online');
            setPlan(result.plan);
            setSelectedPreset('live');
            currentTimeRef.current = 0;
            setCurrentTime(0);
            setIsPlaying(true);
            setPlannerNotice(
              `Separate unvalidated Studio preview for clause #${clause.cue_index} via Pipeline API; not authoritative live signing (${result.plan.source_language_label} · ${result.plan.translation_backend}).`,
            );
            return;
          }
          setApiState(result.apiState);
          setPlannerNotice(`Separate unvalidated Studio preview; not authoritative live signing. ${result.notice}`);
        } catch {
          if (seq === planRequestSeqRef.current) {
            setIsPlaying(false);
            setPlannerNotice('Live clause rejected; previous preview unchanged.');
          }
          return;
        } finally {
          if (seq === planRequestSeqRef.current) {
            setIsGenerating(false);
          }
        }
      }

      let localPlan: CaptionPlan;
      try { localPlan = boundedOfflinePlan(clauseText); }
      catch {
        setIsPlaying(false);
        setPlannerNotice('Live clause rejected; previous preview unchanged.');
        return;
      }
      setPlan(localPlan);
      setSelectedPreset('live');
      currentTimeRef.current = 0;
      setCurrentTime(0);
      setIsPlaying(true);
      if (!usePipelineApi) {
        setPlannerNotice(`Separate unvalidated Studio preview for clause #${clause.cue_index} (offline planner), not authoritative live signing.`);
      }
    },
    [usePipelineApi],
  );

  const handleSubtitleUpload = useCallback(async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    invalidatePlanRequest();
    const seq = planRequestSeqRef.current;
    e.target.value = '';
    let text: string, localPlan: CaptionPlan;
    try {
      if (file.size > PLAN_LIMITS.text * 4) throw new Error('Caption file too large.');
      text = await file.text();
      if (seq !== planRequestSeqRef.current) return;
      localPlan = boundedOfflinePlan(text);
    } catch {
      if (seq === planRequestSeqRef.current) setPlannerNotice('Caption file rejected. Split the clip or correct timestamps; previous preview unchanged.');
      return;
    }
    videoRef.current?.pause();
    if (videoRef.current && Number.isFinite(videoRef.current.duration)) videoRef.current.currentTime = 0;
    setScriptInput(text);
    setPlan(localPlan);
    setCaptionAssociation(videoUrl && parseSubtitlesOrScript(text).format !== 'text' ? {videoUrl, plan: localPlan} : null);
    setSelectedPreset('custom');
    setIsPlaying(false);
    currentTimeRef.current = 0;
    setCurrentTime(0);
    setPlannerNotice(`Loaded ${file.name} (${localPlan.cues.length} cues detected).`);
  }, [invalidatePlanRequest, videoUrl]);

  const handleVideoUpload = useCallback(async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file=e.currentTarget.files?.[0];
    if(!file)return;
    e.currentTarget.value='';
    videoUploadRef.current?.abort();
    const controller=new AbortController();videoUploadRef.current=controller;
    let candidate:string|null=null;
    setPlannerNotice('Checking local video…');
    try{
      await validateLocalVideoFile(file);
      if(controller.signal.aborted)return;
      candidate=URL.createObjectURL(file);
      const metadata=await probeLocalVideo(candidate,controller.signal);
      if(controller.signal.aborted)return;
      // Only now replace the previous valid video/caption association.
      invalidatePlanRequest();setCaptionAssociation(null);setPlannerNotice(null);
      videoRef.current?.pause();setEducatorPlaybackError(null);setVideoDuration(metadata.duration);
      setVideoUrl(candidate);candidate=null;
      setVideoName(file.name);setPipEnabled(true);setIsPlaying(false);
      currentTimeRef.current=0;setCurrentTime(0);
    }catch(err){
      if(!controller.signal.aborted)setPlannerNotice(`Video rejected: ${err instanceof Error?err.message:'Invalid local video.'} Previous media unchanged.`);
    }finally{
      if(candidate)URL.revokeObjectURL(candidate);
      if(videoUploadRef.current===controller)videoUploadRef.current=null;
    }
  },[invalidatePlanRequest]);

  const handleClearVideo = useCallback(() => {
    videoUploadRef.current?.abort();
    invalidatePlanRequest();setCaptionAssociation(null);setPlannerNotice(null);
    videoRef.current?.pause();setVideoDuration(0);setEducatorPlaybackError(null);
    setVideoUrl(null);setVideoName(null);setVideoEl(null);setIsPlaying(false);
  },[invalidatePlanRequest]);

  const changePlayerView = useCallback((next: boolean) => {
    if (next) setAutoLivePreview(false);
    videoRef.current?.pause(); setIsPlaying(false); setIsRigReady(false); setEducatorRenderError(null);
    if (!next && currentTimeRef.current > plan.duration_sec) { currentTimeRef.current = plan.duration_sec; setCurrentTime(plan.duration_sec); }
    if (next) setPlaybackRate(prev => prev > 1.5 ? 1 : prev);
    pendingViewFocus.current = true;
    setEducatorMode(next);
    const url = new URL(window.location.href);
    if (next) url.searchParams.set('view', 'educator'); else url.searchParams.delete('view');
    window.history.replaceState(null, '', url);
  }, [plan.duration_sec, setAutoLivePreview]);
  const handleEducatorVideoError = useCallback((el:HTMLVideoElement) => {
    if(el!==videoRef.current || el.getAttribute('src')!==activeVideoUrlRef.current)return;
    invalidatePlanRequest();el.pause();
    setIsPlaying(false);setVideoDuration(0);setCaptionAssociation(null);
    setVideoUrl(null);setVideoName(null);setVideoEl(null);
    setEducatorPlaybackError('This video could not be played. Choose another local video.');
    setPlannerNotice('Video could not be played and was released. Choose another local video.');
  },[invalidatePlanRequest]);
  const handleEducatorMetadata = useCallback((el: HTMLVideoElement) => {
    if(el!==videoRef.current || el.getAttribute('src')!==activeVideoUrlRef.current)return;
    try{validateVideoMetadata(el.duration,el.videoWidth,el.videoHeight);}catch{handleEducatorVideoError(el);return;}
    setVideoDuration(el.duration); setEducatorPlaybackError(null);
    el.playbackRate=playbackRate;
    const next=Math.min(el.duration,currentTimeRef.current);
    el.currentTime=next;currentTimeRef.current=next;setCurrentTime(next);
  },[playbackRate,handleEducatorVideoError]);
  const handleEducatorVideoTime = useCallback((time: number) => {
    currentTimeRef.current = time; setCurrentTime(time);
    if (!isPlaying) { stageRef.current?.renderTimeExact(Math.min(time, plan.duration_sec), true); currentTimeRef.current = time; }
  }, [isPlaying, plan.duration_sec]);
  const handleEducatorStageTime = useCallback((time: number) => {
    const actual = videoRef.current && videoUrl ? videoRef.current.currentTime : time;
    currentTimeRef.current = actual; setCurrentTime(actual);
  }, [videoUrl]);
  const handleEducatorVideoEnd = useCallback(() => {
    setIsPlaying(false);
    const actual = videoRef.current?.currentTime ?? currentTimeRef.current;
    currentTimeRef.current = actual; setCurrentTime(actual);
  }, []);
  const handleEducatorReady = useCallback((ready: boolean, error?: string | null) => { setIsRigReady(ready); setEducatorRenderError(error ?? null); }, []);

  const selectLocalVrm=useCallback((file:File)=>{
    try{checkAvatarFileSelection(file);}catch(err){
      setPlannerNotice(`Avatar rejected: ${err instanceof Error?err.message:'Invalid local model.'} Previous selection unchanged.`);return;
    }
    setPlannerNotice(null);setUseLocalMount(false);setVrmFile(file);
  },[]);
  const handleVrmUpload = useCallback((e: React.ChangeEvent<HTMLInputElement>) => {
    const file=e.currentTarget.files?.[0];if(!file)return;
    e.currentTarget.value='';selectLocalVrm(file);
  },[selectLocalVrm]);

  const handleVrmDragOver = useCallback((e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDraggingVrm(true);
  }, []);

  const handleVrmDragLeave = useCallback(() => {
    setIsDraggingVrm(false);
  }, []);

  const handleVrmDrop = useCallback((e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDraggingVrm(false);
    const file = Array.from(e.dataTransfer.files).find((f) => f.name.toLowerCase().endsWith('.vrm'));
    if (file) {
      selectLocalVrm(file);
    } else {
      setPlannerNotice('Drop a .vrm humanoid avatar file to swap out the built-in signer.');
    }
  }, [selectLocalVrm]);

  const handleCopyCommand = useCallback(async () => {
    try {
      await navigator.clipboard.writeText(exportCommand);
      setCopiedCmd(true);
      setTimeout(() => setCopiedCmd(false), 1800);
    } catch {
      setPlannerNotice('Clipboard blocked — copy the export command manually.');
    }
  }, [exportCommand]);

  // Drag handler for PiP corner box when a base video is loaded.
  const handlePipPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!videoUrl || !pipEnabled) return;
    pipDragRef.current = {
      startX: e.clientX,
      startY: e.clientY,
      origX: pipOffset.x,
      origY: pipOffset.y,
    };
    e.currentTarget.setPointerCapture(e.pointerId);
  };

  const handlePipPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!pipDragRef.current) return;
    const dx = e.clientX - pipDragRef.current.startX;
    const dy = e.clientY - pipDragRef.current.startY;
    setPipOffset({
      x: Math.max(8, Math.min(480, pipDragRef.current.origX - dx)),
      y: Math.max(8, Math.min(340, pipDragRef.current.origY - dy)),
    });
  };

  const handlePipPointerUp = () => {
    pipDragRef.current = null;
  };

  // Export mode: frameless transparent caption box only (for Playwright omitBackground: true & extension drawer).
  if (exportMode) {
    return (
      <main className="export-root">
        <CaptionBoxStage
          ref={stageRef}
          plan={plan}
          currentTimeRef={currentTimeRef}
          isPlaying={embeddedLivePlaying}
          playbackRate={1}
          videoElement={null}
          vrmFile={null}
          exportMode
          boxSize="M"
          showGloss={showGloss}
          showNmm={showNmm}
          showMotionTrails={showMotionTrails}
          handClarityMode={handClarityMode}
          defaultAvatarUrl={selectedAvatarUrl}
          onTimeUpdate={setCurrentTime}
          onEnded={() => {
            setIsPlaying(false);
            setEmbeddedLivePlaying(false);
          }}
          onAvatarInfoChange={setAvatarStatus}
          onReadyChange={setIsRigReady}
        />
      </main>
    );
  }

  if (educatorMode) {
    return <DigitalEducator headingRef={educatorHeading} plan={plan} planUsable={!videoUrl || (captionAssociation?.videoUrl === videoUrl && captionAssociation.plan === plan)} videoUrl={videoUrl} videoName={videoName} videoElement={videoEl} videoDuration={videoDuration}
      duration={educatorDuration} time={currentTime} playing={isPlaying} rate={playbackRate} playbackError={educatorPlaybackError} captionNotice={plannerNotice}
      avatar={avatarStatus} rigReady={isRigReady} renderError={educatorRenderError} onStudio={() => changePlayerView(false)}
      onVideoRef={handleVideoRef} onVideoMetadata={handleEducatorMetadata} onVideoTime={handleEducatorVideoTime}
      onVideoEnd={handleEducatorVideoEnd} onVideoError={handleEducatorVideoError} onUploadVideo={handleVideoUpload}
      onUploadCaptions={handleSubtitleUpload} onRemoveVideo={handleClearVideo} onPlayPause={handlePlayPause} onSeek={seekTo} onReset={handleReset} onRate={handleSpeedChange}
      showGloss={educatorGloss} showNmm={educatorNmm} handClarity={handClarityMode} motionTrails={educatorTrails}
      onGloss={setEducatorGloss} onNmm={setEducatorNmm} onHandClarity={setHandClarityMode} onMotionTrails={setEducatorTrails}
      signer={<CaptionBoxStage ref={stageRef} plan={plan} currentTimeRef={currentTimeRef} isPlaying={isPlaying} playbackRate={playbackRate}
        videoElement={videoEl} vrmFile={vrmFile} exportMode={false} presentation="educator" cameraProfile="lesson_eye_level" boxSize="L" showGloss={educatorGloss}
        showNmm={educatorNmm} showMotionTrails={educatorTrails} handClarityMode={handClarityMode} defaultAvatarUrl={selectedAvatarUrl}
        onTimeUpdate={handleEducatorStageTime} onEnded={() => setIsPlaying(false)} onAvatarInfoChange={setAvatarStatus} onReadyChange={handleEducatorReady} />}/>;
  }

  const activeCueId =
    plan.cues.find((c) => currentTime >= c.start_sec && currentTime <= c.end_sec)?.id ?? null;
  const avatarVersionLabel = avatarStatus.vrmVersion ?? '1.0';
  const avatarTooltip = avatarStatus.mode === 'vrm'
    ? `${avatarStatus.name} · VRM ${avatarVersionLabel} (local preview only — operator verifies rights)`
    : 'Built-in articulated preview signer — not native-validated';

  const progressPct = plan.duration_sec > 0 ? Math.min(100, Math.max(0, (currentTime / plan.duration_sec) * 100)) : 0;

  return (
    <div className="studio-shell studio-workspace-v3" data-studio-theme={studioTheme}>
      <header className="studio-header">
        <h1 className="brand-title"><span>SignSaath</span>{' '}<span className="studio-brand-section">Studio</span></h1>
        <div className="header-badges">
          <label className="studio-theme-label"><span>Theme</span>
            <select value={studioTheme} onChange={(event) => {
              const theme = parseStudioTheme(event.target.value);
              setStudioTheme(theme);
              try { localStorage.setItem(STUDIO_THEME_KEY, theme); } catch { /* session-only preference */ }
            }} aria-label="Studio theme">
              <option value="quiet-teal">Quiet Teal</option>
              <option value="ivory-indigo">Ivory Indigo</option>
              <option value="night-ink">Night Ink</option>
            </select>
          </label>
          <a className="btn btn--secondary learn-studio-link" href="/learn">Learn ISL</a>
          <button ref={studioEducatorButton} type="button" className="btn btn--secondary" onClick={() => changePlayerView(true)}>Digital Educator</button>
        </div>
      </header>
      <div className="studio-intro">
        <div><h2>Studio workspace</h2><p>Preview, review, then adjust your caption plan.</p></div>
      </div>
      <div className="studio-tabs-wrap">
        <nav className="inspector-tabs" role="tablist" aria-label="Studio panels" onKeyDown={(event) => {
            const tabs: InspectorTab[] = ['script', 'live', 'avatar', 'export'];
            const current = tabs.indexOf(activeTab);
            const destination = event.key === 'ArrowRight' ? tabs[(current + 1) % tabs.length]
              : event.key === 'ArrowLeft' ? tabs[(current + tabs.length - 1) % tabs.length]
              : event.key === 'Home' ? tabs[0] : event.key === 'End' ? tabs[tabs.length - 1] : null;
            if (!destination) return;
            event.preventDefault();
            setActiveTab(destination);
            document.getElementById(`tab-${destination}`)?.focus();
          }}>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'script'}
              tabIndex={activeTab === 'script' ? 0 : -1}
              aria-controls="tab-panel-script"
              id="tab-script"
              className={`inspector-tab ${activeTab === 'script' ? 'is-active' : ''}`}
              onClick={() => setActiveTab('script')}
            >
              <Languages size={14} aria-hidden="true" />
              <span>Script</span>
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'live'}
              tabIndex={activeTab === 'live' ? 0 : -1}
              aria-controls="tab-panel-live"
              id="tab-live"
              className={`inspector-tab ${activeTab === 'live' ? 'is-active' : ''}`}
              onClick={() => setActiveTab('live')}
            >
              <Radio size={14} aria-hidden="true" />
              <span>Live L4</span>
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'avatar'}
              tabIndex={activeTab === 'avatar' ? 0 : -1}
              aria-controls="tab-panel-avatar"
              id="tab-avatar"
              className={`inspector-tab ${activeTab === 'avatar' ? 'is-active' : ''}`}
              onClick={() => setActiveTab('avatar')}
            >
              <UserRound size={14} aria-hidden="true" />
              <span>Avatar</span>
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'export'}
              tabIndex={activeTab === 'export' ? 0 : -1}
              aria-controls="tab-panel-export"
              id="tab-export"
              className={`inspector-tab ${activeTab === 'export' ? 'is-active' : ''}`}
              onClick={() => setActiveTab('export')}
            >
              <Share2 size={14} aria-hidden="true" />
              <span>Export</span>
            </button>
          </nav>
      </div>

      <main className="studio-grid">
        <div className="studio-player">
        {/* Preview stage and playback controls */}
        {activeTab === 'live' && autoLiveEnabled ? <>
          <div className="studio-section-heading studio-live-heading"><div><h2 ref={studioPreviewHeading} tabIndex={-1}>Live preview</h2><p>Captured-only · Signing not native-validated</p></div>
            <button type="button" className="btn btn--secondary studio-jump" onClick={() => studioToolsHeading.current?.focus()}>Live controls</button></div>
          <LiveAvatarViewport queue={liveQueue} onDisable={()=>setAutoLivePreview(false)}/>
        </> : <section className="stage-column studio-preview-card" aria-label="Caption box preview stage">
          <div className="studio-section-heading">
            <div><h2 ref={studioPreviewHeading} tabIndex={-1}>{plan.source_language_label} {plan.translation_backend === 'passthrough_demo' ? 'demo' : 'plan'}</h2>
              <p>{avatarStatus.mode === 'vrm' ? 'Local avatar' : 'Built-in signer'} · {plan.translation_backend === 'passthrough_demo' ? 'Procedural baseline' : 'Experimental preview'}</p></div>
            <button type="button" className="btn btn--secondary studio-jump" onClick={() => (activeTab === 'script' ? studioScriptInput.current : studioToolsHeading.current)?.focus()}>
              {activeTab === 'script' ? 'Edit script' : activeTab === 'live' ? 'Live controls' : activeTab === 'avatar' ? 'Avatar settings' : 'Export options'}
            </button>
          </div>
          <div className="studio-boundary studio-source-warning"><AlertTriangle size={18} aria-hidden="true" />
            <div><strong>Baseline Preview</strong><span>Signing not native-validated. Do not use as an ISL interpretation.</span></div>
          </div>
          <div className="studio-preview-layout">
          <div
            className={`stage-viewport ${videoUrl ? 'has-video' : ''}`}
          >
            <div className="stage-hud-top">
              <span className="stage-hud-pill">
                <span className="status-dot status-dot--live" aria-hidden="true" />
                {avatarStatus.error ? 'AVATAR FALLBACK' : isPlaying ? 'PLAYING' : isRigReady ? 'READY' : 'LOADING RIG'}
              </span>
              <span className="stage-hud-pill stage-hud-pill--mono">
                {plan.fps} fps · {formatClock(plan.duration_sec)} · {plan.cues.length} cues
              </span>
            </div>

            {!videoUrl && educatorPlaybackError && <div className="notice-banner notice-banner--amber" role="alert">{educatorPlaybackError}</div>}
            {videoUrl && (
              <video
                key={videoUrl}
                ref={handleVideoRef}
                src={videoUrl}
                className="base-video"
                playsInline
                onLoadedMetadata={e => handleEducatorMetadata(e.currentTarget)}
                onEnded={() => setIsPlaying(false)}
                onError={e=>handleEducatorVideoError(e.currentTarget)}
                onTimeUpdate={(e) => {
                  if (!isPlaying) {
                    const t = e.currentTarget.currentTime;
                    currentTimeRef.current = t;
                    setCurrentTime(t);
                    stageRef.current?.renderTimeExact(t, true);
                  }
                }}
              />
            )}

            {videoUrl && pipEnabled ? (
              <div
                className={`pip-anchor studio-pip-${boxSize.toLowerCase()}`}
                style={{ '--studio-pip-right': `${pipOffset.x}px`, '--studio-pip-bottom': `${pipOffset.y}px` } as React.CSSProperties}
              >
                <div
                  className="pip-drag-handle"
                  role="button" tabIndex={0} aria-label="Reposition overlay using arrow keys or drag"
                  onKeyDown={(event) => {
                    const movements: Record<string, [number, number]> = { ArrowLeft: [16, 0], ArrowRight: [-16, 0], ArrowUp: [0, 16], ArrowDown: [0, -16] };
                    const movement = movements[event.key];
                    if (!movement) return;
                    event.preventDefault();
                    setPipOffset(offset => ({ x: Math.max(8, Math.min(480, offset.x + movement[0])), y: Math.max(8, Math.min(340, offset.y + movement[1])) }));
                  }}
                  onPointerDown={handlePipPointerDown}
                  onPointerMove={handlePipPointerMove}
                  onPointerUp={handlePipPointerUp}
                  title="Drag to reposition caption box"
                >
                  <GripHorizontal size={14} />
                  <span>PiP Overlay · {boxSize}</span>
                </div>
                <CaptionBoxStage
                  ref={stageRef}
                  plan={plan}
                  currentTimeRef={currentTimeRef}
                  isPlaying={isPlaying}
                  playbackRate={playbackRate}
                  videoElement={videoEl}
                  vrmFile={vrmFile}
                  exportMode={false}
                  boxSize={boxSize}
                  showGloss={showGloss}
                  showNmm={showNmm}
                  showMotionTrails={showMotionTrails}
                  handClarityMode={handClarityMode}
                  defaultAvatarUrl={selectedAvatarUrl}
                  onTimeUpdate={setCurrentTime}
                  onEnded={() => setIsPlaying(false)}
                  onAvatarInfoChange={setAvatarStatus}
                  onReadyChange={setIsRigReady}
                />
              </div>
            ) : (
              <div className="stage-centered">
                <div className="stage-spotlight" aria-hidden="true" />
                <div className="stage-checkerboard" aria-hidden="true" />
                <CaptionBoxStage
                  ref={stageRef}
                  plan={plan}
                  currentTimeRef={currentTimeRef}
                  isPlaying={isPlaying}
                  playbackRate={playbackRate}
                  videoElement={null}
                  vrmFile={vrmFile}
                  exportMode={false}
                  boxSize={boxSize}
                  showGloss={showGloss}
                  showNmm={showNmm}
                  showMotionTrails={showMotionTrails}
                  handClarityMode={handClarityMode}
                  defaultAvatarUrl={selectedAvatarUrl}
                  onTimeUpdate={setCurrentTime}
                  onEnded={() => setIsPlaying(false)}
                  onAvatarInfoChange={setAvatarStatus}
                  onReadyChange={setIsRigReady}
                />
              </div>
            )}
          </div>

          </div>
          {videoUrl && (!captionAssociation || captionAssociation.videoUrl !== videoUrl || captionAssociation.plan !== plan) && <p className="studio-timing-warning" role="status">Load matching timed captions for this video; sample captions are not automatically synchronized.</p>}
          {/* Playback controls */}
          <div className="transport-dock" aria-label="Preview playback controls">
            <div className="transport-bar">
              <div className="scrubber-wrap">
                <span className="mono-time">{formatClock(currentTime)}</span>
                <input
                  type="range"
                  min={0}
                  max={plan.duration_sec}
                  step={0.01}
                  value={Math.min(currentTime, plan.duration_sec)}
                  onChange={(e) => seekTo(Number.parseFloat(e.target.value))}
                  className="scrubber"
                  style={{ '--progress': `${progressPct}%` } as React.CSSProperties}
                  aria-label="Seek timeline"
                />
                <span className="mono-time mono-time--dim">{formatClock(plan.duration_sec)}</span>
              </div>

              <div className="transport-buttons">
                <button
                  type="button"
                  className="btn btn--primary btn--play"
                  onClick={handlePlayPause}
                  aria-label={isPlaying ? 'Pause playback' : 'Play caption box'}
                >
                  {isPlaying ? <Pause size={15} /> : <Play size={15} />}
                  <span>{isPlaying ? 'Pause' : 'Play'}</span>
                </button>
                <button
                  type="button"
                  className="btn btn--ghost btn--icon"
                  onClick={handleReset}
                  aria-label="Reset to start"
                  title="Reset to start"
                >
                  <RotateCcw size={15} />
                </button>
              </div>

              <div className="transport-options">
                <label className="sr-only" htmlFor="speed-select">Playback speed</label>
                <select
                  id="speed-select"
                  className="compact-select"
                  value={playbackRate}
                  onChange={(e) => handleSpeedChange(Number.parseFloat(e.target.value))}
                  aria-label="Playback speed"
                >
                  {SPEEDS.map((sp) => (
                    <option key={sp} value={sp}>{sp}x</option>
                  ))}
                </select>

                <div className="segmented" role="group" aria-label="Caption box size">
                  {BOX_SIZES.map((sz) => (
                    <button
                      key={sz}
                      type="button"
                      className={`seg-btn ${boxSize === sz ? 'is-active' : ''}`}
                      aria-pressed={boxSize === sz}
                      onClick={() => setBoxSize(sz)}
                    >
                      {sz}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            <div className="studio-preview-disclosures">
            <details className="studio-preview-settings"><summary><SlidersHorizontal size={16} aria-hidden="true"/> Preview settings</summary>
            <div className="toggle-strip">
              <span className="toggle-strip-label">Overlays</span>
              <label className="toggle-chip">
                <input type="checkbox" checked={showGloss} onChange={(e) => setShowGloss(e.target.checked)} />
                <span>ISL Gloss</span>
              </label>
              <label className="toggle-chip">
                <input type="checkbox" checked={showNmm} onChange={(e) => setShowNmm(e.target.checked)} />
                <span>NMM Badges</span>
              </label>
              <label className="toggle-chip">
                <input
                  type="checkbox"
                  checked={showMotionTrails}
                  onChange={(e) => setShowMotionTrails(e.target.checked)}
                />
                <span>Motion Trails</span>
              </label>
              <label className="toggle-chip">
                <input
                  type="checkbox"
                  checked={handClarityMode}
                  onChange={(e) => setHandClarityMode(e.target.checked)}
                />
                <span>Hand Clarity</span>
              </label>
              {videoUrl && (
                <label className="toggle-chip">
                  <input type="checkbox" checked={pipEnabled} onChange={(e) => setPipEnabled(e.target.checked)} />
                  <span>Corner PiP</span>
                </label>
              )}
              <button
                type="button"
                className="avatar-chip"
                title={avatarTooltip}
                onClick={() => setActiveTab('avatar')}
              >
                <UserRound size={12} />
                <span className="avatar-chip-name">
                  {avatarStatus.mode === 'vrm'
                    ? avatarStatus.name
                    : 'Built-in'}
                </span>
                {avatarStatus.mode === 'vrm' && (
                  <span className="avatar-chip-license">
                    Local
                  </span>
                )}
              </button>
            </div>
            </details>
            <details className="studio-source-details"><summary>Preview source details</summary>
              <div className="studio-source-panel">
                <strong>{avatarStatus.mode === 'vrm' ? avatarStatus.name : 'Built-in'}</strong>
                <p>{avatarStatus.mode === 'vrm' ? 'Local preview · verify model rights' : 'Articulated preview signer'}</p>
                <p className="studio-plan-meta"><span>Plan source</span><span>{plan.translation_backend}</span></p>
                <p className="studio-plan-meta"><span>Plan version</span><span>{plan.version}</span></p>
              </div>
            </details>
            </div>
          </div>

        </section>}

        {/* Interactive Gloss & NMM Timeline Inspector */}
        {!(activeTab === 'live' && autoLiveEnabled) && (
          <section className="panel inspector-panel studio-review" aria-label="Review cues">
            <div className="panel-head">
              <div className="panel-title-group">
                <h2>Review cues</h2>
              </div>
              <span className="panel-meta">{plan.cues.length} cues · {plan.fps} fps</span>
            </div>
            <p className="helper-note">Select a cue to seek. Expand to inspect experimental glosses, facial markers and motion source.</p>
            <div className="cue-list">
              {plan.cues.map((cue) => {
                const isCueActive = cue.id === activeCueId;
                return (
                  <div
                    key={cue.id}
                    className={`cue-card ${isCueActive ? 'is-active' : ''}`}
                  >
                      <button
                        type="button"
                        className="cue-jump-btn"
                        onClick={() => seekTo(cue.start_sec)}
                        aria-current={isCueActive ? 'true' : undefined}
                        aria-label={`Seek cue ${cue.index}: ${cue.source_text}`}
                      >
                        <span className="cue-index">#{String(cue.index).padStart(2, '0')}</span>
                        <span className="mono-time mono-time--dim">
                          {formatClock(cue.start_sec)} – {formatClock(cue.end_sec)}
                        </span>
                      </button>
                    <p className="cue-source">{cue.source_text}</p>
                    <details className="studio-cue-details">
                      <summary>Gloss &amp; markers</summary>
                      <div className="cue-nmm-list">
                        {cue.nmm_markers.map((m) => (
                          <span key={m} className={`mini-nmm mini-nmm--${NMM_LABELS[m].tone}`}>
                            {NMM_LABELS[m].badge}
                          </span>
                        ))}
                      </div>
                    <div className="cue-tokens">
                      {cue.gloss_tokens.map((tok, ti) => {
                        const tokActive =
                          currentTime >= tok.start_sec && currentTime <= tok.end_sec;
                        return (
                          <button
                            key={`${cue.id}-${ti}-${tok.gloss}`}
                            type="button"
                            className={`gloss-token-btn gloss-token-btn--${tok.token_type} ${tokActive ? 'is-active' : ''}`}
                            onClick={() => seekTo(tok.start_sec + 0.02)}
                            title={`${tok.source_word} (${tok.token_type}, ${tok.pose_source})`}
                            aria-pressed={tokActive}
                          >
                            {tok.gloss}
                          </button>
                        );
                      })}
                    </div>
                    <span className="studio-cue-motion">{Array.from(new Set(cue.gloss_tokens.map(tok => tok.pose_source))).map(source => source === 'procedural_baseline' ? 'Procedural' : source === 'lexicon' ? 'Captured · unvalidated' : source === 'fingerspell_placeholder' ? 'Text only' : source).join(' / ') || 'No motion source'}</span>
                    </details>
                  </div>
                );
              })}
            </div>
          </section>
        )}
        </div>
        {/* Current workspace tools */}
        <aside className="controls-column" aria-label="Studio controls" data-active-tab={activeTab}>
          <div className="studio-section-heading">
            <div><h2 ref={studioToolsHeading} tabIndex={-1}>{activeTab === 'script' ? 'Script & subtitles' : activeTab === 'live' ? 'Live' : activeTab === 'avatar' ? 'Avatar & video' : 'Export'}</h2>
              <p>{activeTab === 'script' ? 'Start from a script or subtitles.' : activeTab === 'live' ? 'Review finalized live captions and preview eligible clips.' : activeTab === 'avatar' ? 'Use local media for the preview.' : 'Download caption assets or export an overlay.'}</p></div>
            <button type="button" className="btn btn--secondary studio-jump" onClick={() => studioPreviewHeading.current?.focus()}>Back to preview</button>
          </div>
          {/* SCRIPT TAB */}
          {activeTab === 'script' && (
            <div
              id="tab-panel-script"
              role="tabpanel"
              aria-labelledby="tab-script"
              className="tab-stack"
            >
              <div className="panel">
                <div className="panel-head">
                  <h3>Demo language</h3>
                  <span className="panel-meta">22 Indic via API</span>
                </div>
                <div className="preset-grid">
                  {SAMPLE_PLANS.map((sample) => (
                    <button
                      key={sample.id}
                      type="button"
                      className={`preset-chip ${selectedPreset === sample.id ? 'is-active' : ''}`}
                      aria-pressed={selectedPreset === sample.id}
                      onClick={() => handleSelectPreset(sample.id)}
                    >
                      <span className="preset-native">{sample.nativeName}</span>
                      <span className="preset-label">{sample.chipLabel}</span>
                    </button>
                  ))}
                </div>
                <p className="helper-note">Four built-in demos. Other scheduled Indic languages require the configured Pipeline API.</p>
              </div>

              <div className="panel">
                <div className="panel-head">
                  <h3>Script or subtitles</h3>
                  <label
                    className={`api-toggle ${apiState === 'online' ? 'is-online' : ''}`}
                    title={
                      apiState === 'online'
                        ? 'Pipeline API online at http://127.0.0.1:8000'
                        : apiState === 'checking'
                          ? 'Checking Pipeline API health...'
                          : apiState === 'offline'
                            ? 'Pipeline API offline — using local planner fallback'
                            : 'Optional FastAPI backend (http://127.0.0.1:8000)'
                    }
                  >
                    <input
                      type="checkbox"
                      checked={usePipelineApi}
                      onChange={(e) => handleToggleApi(e.target.checked)}
                    />
                    <span
                      className={`status-dot ${
                        apiState === 'online'
                          ? 'status-dot--teal'
                          : apiState === 'offline'
                            ? 'status-dot--amber'
                            : 'status-dot--dim'
                      }`}
                      aria-hidden="true"
                    />
                    <span>Pipeline API</span>
                  </label>
                </div>

                <p className="studio-api-state" role="status">{!usePipelineApi ? 'Local planner · API off' : apiState === 'online' ? 'API connected' : apiState === 'checking' ? 'Checking API connection' : apiState === 'offline' ? 'API unavailable · local fallback' : 'API enabled · not checked'}</p>
                <textarea
                  className="script-textarea" ref={studioScriptInput}
                  rows={4}
                  value={scriptInput}
                  onChange={(e) => { invalidatePlanRequest(); setScriptInput(e.target.value); }}
                  placeholder="Paste English or Indic script, or .srt / .vtt subtitle content..."
                  aria-label="Script or subtitle text"
                />

                <div className="action-row">
                  <button
                    type="button"
                    className="btn btn--primary flex-1"
                    onClick={handleGeneratePlan}
                    disabled={isGenerating}
                  >
                    <Sparkles size={14} />
                    <span>{isGenerating ? 'Planning...' : 'Generate Plan'}</span>
                  </button>

                  <label className="btn btn--secondary file-btn">
                    <Upload size={14} />
                    <span>Import file</span>
                    <input
                      type="file"
                      accept=".srt,.vtt,.txt"
                      onChange={handleSubtitleUpload}
                      className="studio-file-input" aria-label="Import SRT, VTT or TXT file"
                    />
                  </label>
                </div>

                {plannerNotice && (
                  <div className="notice-banner notice-banner--amber" role="status">
                    {plannerNotice}
                  </div>
                )}

                {plan.warnings.length > 0 && (
                  <div className="warning-list">
                    {plan.warnings.map((w, idx) => (
                      <p key={idx} className="warning-item">
                        <AlertTriangle size={12} />
                        <span>{w}</span>
                      </p>
                    ))}
                  </div>
                )}
              </div>
            </div>
          )}

          {/* LIVE STREAM (L4) TAB — unmounts cleanly when inactive to release WS/mic */}
          {activeTab === 'live' && (
            <div
              id="tab-panel-live"
              role="tabpanel"
              aria-labelledby="tab-live"
              className="tab-stack"
            >
              {plannerNotice && <div className="notice-banner notice-banner--amber" role="status">{plannerNotice}</div>}
              <LiveStreamPanel autoPreviewEnabled={autoLiveEnabled} onAutoPreviewChange={setAutoLivePreview}
                onStreamEvent={liveQueue.accept} registerPlanRequester={registerLiveRequester}
                onSelectClause={autoLiveEnabled || videoUrl ? undefined : (clause) => { void handleSelectStreamClause(clause); }}/>
              {!autoLiveEnabled && videoUrl && <p className="helper-note">Remove the lesson video before creating a separate unvalidated Studio preview from a live clause.</p>}
            </div>
          )}

          {/* AVATAR & VIDEO TAB */}
          {activeTab === 'avatar' && (
            <div
              id="tab-panel-avatar"
              role="tabpanel"
              aria-labelledby="tab-avatar"
              className="tab-stack"
            >
              <div
                className={`panel ${isDraggingVrm ? 'panel--drop-active' : ''}`}
                onDragOver={handleVrmDragOver}
                onDragLeave={handleVrmDragLeave}
                onDrop={handleVrmDrop}
              >
                <div className="panel-head">
                  <h2>Signer Avatar (.vrm)</h2>
                  <span className="panel-meta">VRM 0.x &amp; 1.0</span>
                </div>

                <div className="avatar-summary-card">
                  <div className="avatar-summary-icon" aria-hidden="true">
                    <UserRound size={18} />
                  </div>
                  <div className="avatar-summary-copy">
                    <strong>
                      {avatarStatus.mode === 'vrm'
                        ? avatarStatus.name
                        : 'Built-in Fallback Signer'}
                    </strong>
                    <span>
                      {avatarStatus.mode === 'vrm'
                        ? `VRM ${avatarVersionLabel} · Local preview`
                        : 'Built-in articulated preview (not native-validated)'}
                    </span>
                  </div>
                </div>

                <label className="dropzone">
                  <Upload size={18} className="dropzone-icon" aria-hidden="true" />
                  <span className="dropzone-title">
                    {vrmFile ? vrmFile.name : 'Drop a .vrm avatar or click to browse'}
                  </span>
                  <span className="dropzone-sub">Processed locally in WebGL · embedded resources only</span>
                  <input type="file" accept=".vrm" onChange={handleVrmUpload} className="studio-file-input" aria-label="Upload local VRM avatar" />
                </label>

                <button type="button" className="btn btn--ghost" onClick={() => { setVrmFile(null); setUseLocalMount(true); }}>
                  Use locally mounted, rights-reviewed VRM
                </button>
                {(vrmFile || useLocalMount) && (
                  <button
                    type="button"
                    className="btn btn--ghost"
                    onClick={() => { setVrmFile(null); setUseLocalMount(false); }}
                  >
                    Revert to Built-in Preview
                  </button>
                )}

                {plannerNotice && <div className="notice-banner notice-banner--amber" role="status">{plannerNotice}</div>}
                {avatarStatus.error && (
                  <div className="notice-banner notice-banner--amber" role="alert">
                    {avatarStatus.error} — reverted to built-in signer.
                  </div>
                )}

                <p className="helper-note">
                  Source CC0 avatars at{' '}
                  <a
                    href="https://opensourceavatars.com"
                    target="_blank"
                    rel="noreferrer"
                    className="inline-link"
                  >
                    opensourceavatars.com <ExternalLink size={11} />
                  </a>
                  . Verify model license metadata before public or commercial redistribution.
                </p>
              </div>

              <div className="panel">
                <div className="panel-head">
                  <h2>Background Video</h2>
                  <span className="panel-meta">PiP Preview</span>
                </div>
                <label className="dropzone">
                  <Film size={18} className="dropzone-icon" aria-hidden="true" />
                  <span className="dropzone-title">
                    {videoName ? videoName : 'Upload a video to preview PiP overlay'}
                  </span>
                  <span className="dropzone-sub">Synced via requestVideoFrameCallback · Never uploaded</span>
                  <input type="file" accept="video/*" onChange={handleVideoUpload} className="studio-file-input" aria-label="Upload background video" />
                </label>
                {videoUrl && (
                  <button type="button" className="btn btn--ghost" onClick={handleClearVideo}>
                    Remove Video
                  </button>
                )}
              </div>
            </div>
          )}

          {/* EXPORT TAB */}
          {activeTab === 'export' && (
            <div
              id="tab-panel-export"
              role="tabpanel"
              aria-labelledby="tab-export"
              className="tab-stack"
            >
              <div className="panel">
                <div className="panel-head">
                  <h2>Download Assets</h2>
                  <span className="panel-meta">CaptionPlan v{plan.version}</span>
                </div>
                <div className="export-card-grid">
                  <button
                    type="button"
                    className="export-card-btn"
                    onClick={() =>
                      downloadBlob(
                        JSON.stringify(plan, null, 2),
                        `caption-plan-${plan.source_language}.json`,
                        'application/json',
                      )
                    }
                  >
                    <FileJson size={18} />
                    <strong>Caption Plan JSON</strong>
                    <span>Frames, glosses &amp; NMMs</span>
                  </button>

                  <button
                    type="button"
                    className="export-card-btn"
                    onClick={() =>
                      downloadBlob(
                        captionPlanToSrt(plan),
                        `isl-captions-${plan.source_language}.srt`,
                        'text/plain;charset=utf-8',
                      )
                    }
                  >
                    <FileText size={18} />
                    <strong>SRT Subtitles</strong>
                    <span>{plan.cues.length} timed cues</span>
                  </button>
                </div>
              </div>

              <div className="panel">
                <div className="panel-head">
                  <h2>Transparent Video Overlay</h2>
                  <span className="panel-meta">VP9 / HEVC alpha</span>
                </div>

                <div className="code-export-box">
                  <code className="code-export-text">{exportCommand}</code>
                  <button
                    type="button"
                    className="copy-btn"
                    onClick={handleCopyCommand}
                    aria-label="Copy export_overlay command"
                    title="Copy command"
                  >
                    {copiedCmd ? <Check size={14} /> : <Copy size={14} />}
                  </button>
                </div>

                <p className="helper-note">
                  <Download size={11} className="inline-icon" /> Uses Playwright{' '}
                  <code>?export=1</code> (<code>omitBackground: true</code>) + FFmpeg{' '}
                  <code>yuva420p</code> to keep crisp alpha (browser MediaRecorder drops VP9 alpha).
                </p>
                <p className="helper-note mono-dim">
                  First cue timestamp: {formatSrtTime(plan.cues[0]?.start_sec ?? 0)}
                </p>
              </div>
            </div>
          )}
        </aside>
      </main>
    </div>
  );
}

export default App;

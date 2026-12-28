import type { CaptionPlan } from './types.ts';

// Match the local service's planning budgets. The wire cap also bounds decompressed JSON.
export const PLAN_LIMITS = {seconds:300, frames:9001, cues:600, text:16000, bytes:64*1024*1024} as const;
const tokenTypes = ['time','topic','sign','fingerspell','wh','neg'];
const poseSources = ['lexicon','procedural_baseline','fingerspell_placeholder'];
const nmms = ['neutral','topic','yn_question','wh_question','negation'];
const backends = ['indictrans2','identity_en','heuristic_fallback','passthrough_demo'];
const joints = ['spine','neck','head','left_shoulder','left_elbow','left_wrist','right_shoulder','right_elbow','right_wrist'];
const faces = ['brow_raise','brow_furrow','blink','mouth_open','mouth_smile'];
const eps=.001;
type RecordValue = Record<string, unknown>;
function obj(v: unknown): v is RecordValue { return typeof v==='object' && v!==null && !Array.isArray(v); }
function number(v: unknown,min:number,max:number): v is number {return typeof v==='number' && Number.isFinite(v)&&v>=min&&v<=max;}
function text(v: unknown,max:number,required=false): v is string {return typeof v==='string'&&v.length<=max&&(!required||v.trim().length>0);}
function oneOf(v: unknown,values: string[]): v is string {return typeof v==='string'&&values.includes(v);}
function list(v: unknown,max:number): v is unknown[] {return Array.isArray(v)&&v.length<=max;}
function vector(v: unknown,n:number,min:number,max:number): boolean {
  return Array.isArray(v)&&v.length===n&&Array.from(v).every(x=>number(x,min,max));
}
function pose(v: unknown): boolean {
  if(!obj(v)||!obj(v.upper_body)||!obj(v.face))return false;
  const upper=v.upper_body,face=v.face;
  // Archived capture landmarks may be in pixel space (not only normalized image space).
  // Reject absurd coordinates and angles rather than clipping/inventing motion.
  if(!joints.every(j=>vector(upper[j],3,-Math.PI*8,Math.PI*8)))return false;
  for(const side of ['left','right']){
    if(!vector(v[side+'_hand_curls'],5,0,1)||!number(v[side+'_hand_spread'],0,1)||!vector(v[side+'_wrist_rot'],3,-Math.PI*8,Math.PI*8))return false;
    const landmarks=v[side+'_hand_landmarks'];
    if(landmarks!==null&&landmarks!==undefined&&(!Array.isArray(landmarks)||landmarks.length!==21||!Array.from(landmarks).every(x=>vector(x,3,-1e6,1e6))))return false;
  }
  return faces.every(k=>number(face[k],0,1))&&['head_nod','head_shake'].every(k=>number(face[k],-1,1));
}

/** Validate externally supplied plans before they can enter rendering/export.
 * Returns null, never partial data. Legacy generated-source warning gets a conservative migration.
 * Provenance labels are assertions from the supplied plan, not evidence of signer validation.
 */
export function parseCaptionPlan(data: unknown): CaptionPlan | null {
  if(!obj(data)||data.version!=='1.0.0'||!text(data.source_language,64,true)||!text(data.source_language_label,256,true)||!oneOf(data.translation_backend,backends)||
     !number(data.fps,1,120)||!Number.isInteger(data.fps)||!number(data.duration_sec,0,PLAN_LIMITS.seconds)||
     !list(data.cues,PLAN_LIMITS.cues)||!list(data.frames,PLAN_LIMITS.frames)||!list(data.warnings,1000))return null;
  if(!Array.from(data.warnings).every(w=>text(w,8192)))return null;
  const legacyNeural=data.warnings.some(w=>typeof w==='string'&&w.includes('Frames exported from decoded L3 neural pose sequence'));
  const duration=data.duration_sec,fps=data.fps;
  if(Math.ceil(duration*fps)+1>PLAN_LIMITS.frames||data.frames.length===0)return null;
  let idx=0,totalTokens=0,totalText=0;
  const cueMap=new Map<string,{start_sec:number;end_sec:number;tokens: Array<{gloss:string;token_type:string;start_sec:number;end_sec:number}>}>();
  for(const c of data.cues){
    if(!obj(c)||!text(c.id,256,true)||cueMap.has(c.id)||!number(c.index,1,Number.MAX_SAFE_INTEGER)||!Number.isInteger(c.index)||c.index<=idx||
      !number(c.start_sec,0,duration+eps)||!number(c.end_sec,c.start_sec,duration+eps)||!text(c.source_text,PLAN_LIMITS.text)||!text(c.english_text,PLAN_LIMITS.text)||
      !list(c.gloss_tokens,PLAN_LIMITS.text)||!list(c.nmm_markers,32)||c.nmm_markers.length===0||!Array.from(c.nmm_markers).every(n=>oneOf(n,nmms)))return null;
    idx=c.index;totalTokens+=c.gloss_tokens.length;totalText+=c.source_text.length+c.english_text.length;
    if(totalTokens>PLAN_LIMITS.text||totalText>PLAN_LIMITS.text*4)return null;
    const tokens=[];
    for(const t of c.gloss_tokens){
      if(!obj(t)||!text(t.gloss,1024,true)||!text(t.source_word,1024)||!oneOf(t.token_type,tokenTypes)||!oneOf(t.pose_source,poseSources)||!oneOf(t.nmm,nmms)||
        !number(t.start_sec,Math.max(0,c.start_sec-eps),c.end_sec+eps)||!number(t.end_sec,t.start_sec,c.end_sec+eps)||
        (t.pose_origin!==undefined&&t.pose_origin!==null&&t.pose_origin!=='neural_generated')||
        (t.pose_origin==='neural_generated'&&t.pose_source!=='procedural_baseline'&&! (legacyNeural&&t.pose_source==='lexicon')))return null;
      tokens.push({gloss:t.gloss,token_type:t.token_type,start_sec:t.start_sec,end_sec:t.end_sec});
    }
    cueMap.set(c.id,{start_sec:c.start_sec,end_sec:c.end_sec,tokens});
  }
  let prev=-1;
  for(const f of data.frames){
    if(!obj(f)||!number(f.t,0,duration+eps)||f.t<prev||!pose(f.pose))return null;
    // A terminal duplicate caused by rounding is harmless, but a missing run of frames is not.
    if((prev<0&&f.t>eps)||(prev>=0&&f.t-prev>1/fps+eps))return null;
    prev=f.t;
    const c=typeof f.cue_id==='string'?cueMap.get(f.cue_id):undefined;
    if(f.cue_id!==null&&(!c||f.t<c.start_sec-eps||f.t>c.end_sec+eps))return null;
    const frameTime=f.t;
    if(f.active_gloss===null){if(f.active_token_type!==null)return null;}
    else if(!text(f.active_gloss,1024,true)||!oneOf(f.active_token_type,tokenTypes)||!c||
        !c.tokens.some(t=>t.gloss===f.active_gloss&&t.token_type===f.active_token_type&&frameTime>=t.start_sec-eps&&frameTime<=t.end_sec+eps))return null;
  }
  if(duration-prev>1/fps+eps)return null;
  const plan=data as unknown as CaptionPlan;
  if(!legacyNeural)return plan;
  return {...plan,cues:plan.cues.map(c=>({...c,gloss_tokens:c.gloss_tokens.map(t=>t.pose_source==='lexicon'?{...t,pose_source:'procedural_baseline',pose_origin:'neural_generated'}:t)}))};
}

/** Bound decoded bytes before JSON.parse; Content-Length alone is not trustworthy. */
export async function readPlanResponse(response:Response):Promise<CaptionPlan|null>{
  const length=response.headers.get('Content-Length');
  if(length!==null&&Number(length)>PLAN_LIMITS.bytes){await response.body?.cancel().catch(()=>{});return null;}
  if(!response.body)return null;
  const reader=response.body.getReader(),decoder=new TextDecoder('utf-8',{fatal:true});
  let size=0;const parts:string[]=[];
  try{
    for(;;){
      const {done,value}=await reader.read();if(done)break;
      size+=value.byteLength;
      if(size>PLAN_LIMITS.bytes){await reader.cancel();return null;}
      parts.push(decoder.decode(value,{stream:true}));
    }
    parts.push(decoder.decode());
    return parseCaptionPlan(JSON.parse(parts.join('')));
  }catch{await reader.cancel().catch(()=>{});return null;}finally{reader.releaseLock();}
}

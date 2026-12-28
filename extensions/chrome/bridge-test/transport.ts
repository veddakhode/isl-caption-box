/** Private B1 fixture only. No production entry, no caller-controlled URL or text. */
import { parseCaptionPlan } from '../../../apps/web/src/planValidation.ts';
import { readBoundedStreamPlanResponse } from '../../../apps/web/src/streamPlanResponse.ts';

const API = 'http://127.0.0.1:8000';
const FPS = 15;
const LIMIT = 2 * 1024 * 1024;
const SMALL = 128 * 1024;
const FIXTURES = Object.freeze({ second: 'Second.', unknown: 'Qzxwv.' });
const validToken = (v: unknown): v is string => typeof v === 'string' && /^[A-Za-z0-9_-]{43}$/.test(v);
const record = (v: unknown): v is Record<string, any> => !!v && typeof v === 'object' && !Array.isArray(v);
const sameList = (a: unknown,b: unknown) => Array.isArray(a)&&Array.isArray(b)&&a.length===b.length&&a.every((v,i)=>v===b[i]);
const near = (a: unknown,b: number) => typeof a==='number'&&Number.isFinite(a)&&Math.abs(a-b)<.001;
const exact = (v: unknown, keys: string[]) => record(v)&&Object.keys(v).length===keys.length&&keys.every(k=>Object.hasOwn(v,k));
const allowed = (key:string): key is keyof typeof FIXTURES => Object.hasOwn(FIXTURES,key);
const knownFrames = ['spine','neck','head','left_shoulder','left_elbow','left_wrist','right_shoulder','right_elbow','right_wrist'];
const knownFace = ['brow_raise','brow_furrow','blink','mouth_open','mouth_smile','head_nod','head_shake'];
const poseKeys = ['left_hand_curls','right_hand_curls','left_hand_spread','right_hand_spread','left_wrist_rot','right_wrist_rot','left_hand_landmarks','right_hand_landmarks'];
const pick = (v: any, keys: string[]) => Object.fromEntries(keys.filter(k=>Object.hasOwn(v,k)).map(k=>[k,v[k]]));
function projectPlan(plan:any) {
  // Do not forward unknown API properties, raw warning text or a credential.
  return {
    ...pick(plan,['version','source_language','source_language_label','translation_backend','fps','duration_sec']),
    warnings:['Private fixture preview only; not native-signer validated.'],
    cues:plan.cues.map((c:any)=>({
      ...pick(c,['id','index','start_sec','end_sec','source_text','english_text','nmm_markers']),
      gloss_tokens:c.gloss_tokens.map((t:any)=>pick(t,['gloss','token_type','source_word','start_sec','end_sec','pose_source','nmm'])),
    })),
    frames:plan.frames.map((f:any)=>({
      ...pick(f,['t','cue_id','active_gloss','active_token_type']),
      pose:{...pick(f.pose,poseKeys),upper_body:pick(f.pose.upper_body,knownFrames),face:pick(f.pose.face,knownFace)},
    })),
  };
}

function matchesClip(raw:unknown, clause:any) {
  const plan=parseCaptionPlan(raw);
  if(!plan||plan.fps!==FPS||plan.cues.length!==1||plan.frames.length>451||!near(plan.duration_sec,clause.end_sec-clause.start_sec)||
     plan.source_language!==clause.source_language||plan.source_language_label!==clause.source_language_label||
     plan.translation_backend!==clause.translation_backend)return null;
  const cue=plan.cues[0];
  if(cue.id!==clause.cue_id||cue.index!==clause.cue_index||cue.source_text!==clause.source_text||cue.english_text!==clause.english_text||
     !near(cue.start_sec,0)||!near(cue.end_sec,plan.duration_sec)||!sameList(cue.nmm_markers,clause.nmm_markers)||
     !cue.gloss_tokens.length||cue.gloss_tokens.length!==clause.gloss_tokens.length||
     !cue.gloss_tokens.every((t,i)=>{
       const c=clause.gloss_tokens[i];
       return t.gloss===c.gloss&&t.source_word===c.source_word&&t.token_type===c.token_type&&t.nmm===c.nmm&&
         t.pose_source==='lexicon'&&c.pose_source==='lexicon'&&!t.pose_origin&&!c.pose_origin&&
         near(t.start_sec,c.start_sec-clause.start_sec)&&near(t.end_sec,c.end_sec-clause.start_sec);
     })||!plan.frames.every(f=>f.cue_id===cue.id&&cue.gloss_tokens.some(t=>t.gloss===f.active_gloss&&t.token_type===f.active_token_type)))return null;
  return projectPlan(plan);
}

function validClause(c:unknown,source:string,index:number): c is Record<string,any> {
  return record(c)&&c.cue_index===index&&c.cue_id==='stream-'+String(index).padStart(4,'0')&&
    c.source_text===source&&c.english_text===source&&c.translation_backend==='identity_en'&&
    c.source_language==='eng_Latn'&&c.source_language_label==='English'&&
    typeof c.start_sec==='number'&&Number.isFinite(c.start_sec)&&c.start_sec>=0&&typeof c.end_sec==='number'&&Number.isFinite(c.end_sec)&&
    c.end_sec>c.start_sec&&c.end_sec-c.start_sec<=30&&Array.isArray(c.nmm_markers)&&c.nmm_markers.length<=32&&
    Array.isArray(c.gloss_tokens)&&c.gloss_tokens.length<=32&&c.gloss_tokens.every(record);
}

export type FixtureResult={source:string;english:string;index:number;kind:'captured_preview'|'text_only';plan:unknown};
export function validateViewerResult(result:unknown, index:number): result is FixtureResult {
  if(!exact(result,['source','english','index','kind','plan'])||!record(result)||result.index!==index||
     !Object.values(FIXTURES).includes(result.source)||result.english!==result.source)return false;
  if(result.kind==='text_only')return result.plan===null;
  if(result.kind!=='captured_preview'||result.source!==FIXTURES.second)return false;
  const p=parseCaptionPlan(result.plan);
  return !!p&&p.fps===FPS&&p.cues.length===1&&p.cues[0].index===index&&p.cues[0].id==='stream-'+String(index).padStart(4,'0')&&
    p.cues[0].source_text===result.source&&p.cues[0].english_text===result.english&&
    p.source_language==='eng_Latn'&&p.source_language_label==='English'&&p.translation_backend==='identity_en'&&p.duration_sec>0&&p.duration_sec<=30&&
    p.frames.length<=451&&p.cues[0].gloss_tokens.length>0&&p.cues[0].gloss_tokens.every(t=>t.pose_source==='lexicon'&&!t.pose_origin)&&
    p.frames.every(f=>f.cue_id===p.cues[0].id&&p.cues[0].gloss_tokens.some(t=>t.gloss===f.active_gloss&&t.token_type===f.active_token_type));
}

export class FixtureTransport {
  #token:string|null=null;
  #index=0;
  #closed=false;
  #active:AbortController|null=null;
  readonly #fetch:typeof fetch;
  readonly #diagnose:(code:string)=>void;
  constructor(fetcher:typeof fetch=globalThis.fetch.bind(globalThis),diagnose:(code:string)=>void=()=>{}){
    this.#fetch=fetcher;this.#diagnose=diagnose;
  }
  close(){this.#closed=true;this.#active?.abort();this.#active=null;this.#token=null;}
  async #request(endpoint:string,body:unknown,controller:AbortController,limit:number){
    if(this.#closed||controller.signal.aborted)throw Error('cancelled');
    const stage=endpoint.split('/').at(-1);
    this.#diagnose(`${stage}:request`);
    let response:Response;
    // Browser WorkerGlobalScope.fetch is a WebIDL method. Invoking unbound
    // through this.#fetch(...) supplies a FixtureTransport receiver rather than
    // the correct global, even though injected Node mocks tolerate that.
    const fetcher=this.#fetch;
    const options:RequestInit={method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify(body),signal:controller.signal,credentials:'omit',redirect:'error',
      cache:'no-store',referrerPolicy:'no-referrer'};
    try{response=await fetcher(API+endpoint,options);}
    catch(error){
      // Categorize without including the raw exception or request data.
      this.#diagnose(typeof (error as Error)?.message==='string'&&/illegal invocation/i.test((error as Error).message)
        ?`${stage}:illegal_invocation`:`${stage}:network_failed`);
      throw Error('unavailable');
    }
    this.#diagnose(`${stage}:http_${response.status}`);
    if(!response.ok){await response.body?.cancel().catch(()=>{});throw Error('api_unavailable');}
    const data=await readBoundedStreamPlanResponse(response,limit);
    if(this.#closed||controller.signal.aborted||!data)throw Error('unavailable');
    this.#diagnose(`${stage}:decoded`);return data;
  }
  async next(sample:string,sequence:number):Promise<FixtureResult|null>{
    if(this.#closed||this.#active||!allowed(sample)||sequence!==this.#index+1||sequence>8)return null;
    const controller=new AbortController();this.#active=controller;
    const timeout=setTimeout(()=>controller.abort(),8000);
    try{
      if(!this.#token){
        const session=await this.#request('/api/stream-session',{},controller,SMALL);
        if(!record(session)||!validToken(session.session_id))throw Error('invalid_session');
        this.#token=session.session_id;this.#diagnose("session_valid");
      }
      const token=this.#token,source=FIXTURES[sample];
      const response=await this.#request('/api/stream-chunk',{session_id:token,text:source,chunk_kind:'final',
        chunk_id:crypto.randomUUID(),timestamp_sec:sequence,prefer_neural:false,allow_non_commercial:false,source_lang:'en'},controller,SMALL);
      if(!record(response)||response.session_id!==token||response.stream_generation!==0||response.flushed!==true||
         response.pending_text!==''||!Array.isArray(response.emitted)||response.emitted.length!==1||
         !validClause(response.emitted[0],source,sequence))throw Error('bad_emission');
      const c=response.emitted[0];this.#diagnose("emission_valid");
      const preview=await this.#request('/api/stream-plan',{session_id:token,stream_generation:0,cue_index:sequence,fps:FPS},controller,LIMIT);
      if(!record(preview)||preview.stream_generation!==0||preview.cue_index!==sequence||preview.cue_id!==c.cue_id||
         preview.source_text!==source||preview.english_text!==source)throw Error('bad_preview');
      let result:FixtureResult={source,english:source,index:sequence,kind:'text_only',plan:null};
      if(preview.render_status==='captured_preview'&&sample==='second'){
        const plan=matchesClip(preview.plan,c);
        if(!plan)throw Error('bad_plan');
        result={...result,kind:'captured_preview',plan};
      }else if(preview.render_status!=='text_only'||preview.plan!==null)throw Error('bad_fallback');
      const json=JSON.stringify(result);
      if(json.includes(token)||json.length>LIMIT||!validateViewerResult(result,sequence)||this.#closed||controller.signal.aborted)throw Error('rejected');
      this.#index=sequence;this.#diagnose("result_valid");return result;
    }catch(error){
      const code=error instanceof Error&&['cancelled','unavailable','api_unavailable','invalid_session','bad_emission','bad_preview','bad_plan','bad_fallback','rejected'].includes(error.message)?error.message:'other';
      this.#diagnose(`failed:${code}`);this.close();return null;
    }
    finally{clearTimeout(timeout);if(this.#active===controller)this.#active=null;}
  }
}

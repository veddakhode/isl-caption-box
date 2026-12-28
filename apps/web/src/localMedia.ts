/** Browser-local lesson video preview budgets. No video bytes are uploaded. */
export const MAX_VIDEO_BYTES = 1024 * 1024 * 1024;
export const MAX_VIDEO_DIMENSION = 8192;
export const MAX_VIDEO_PIXELS = 32 * 1024 * 1024;
const GENERIC_VIDEO_TYPES=new Set(['','application/octet-stream','application/mp4','application/ogg','application/x-matroska']);
function reject(message:string):never{throw new Error(message);}
export async function validateLocalVideoFile(file:Pick<File,'size'|'type'|'slice'>):Promise<void>{
  if(file.size<12||file.size>MAX_VIDEO_BYTES)reject('Choose a non-empty local video no larger than 1 GiB.');
  const type=file.type.toLowerCase();
  if(!type.startsWith('video/')&&!GENERIC_VIDEO_TYPES.has(type))reject('Choose a supported local video file, not text, audio, or an image.');
  const b=new Uint8Array(await file.slice(0,512).arrayBuffer()),ascii=(i:number,j:number)=>String.fromCharCode(...b.subarray(i,j));
  const iso=['ftyp','moov','mdat','free','wide'].includes(ascii(4,8));
  const ebml=b[0]===0x1a&&b[1]===0x45&&b[2]===0xdf&&b[3]===0xa3;
  const ogg=ascii(0,4)==='OggS';
  const avi=ascii(0,4)==='RIFF'&&ascii(8,12)==='AVI ';
  const mpeg=b[0]===0&&b[1]===0&&b[2]===1&&(b[3]===0xba||b[3]===0xb3);
  const transport=b.length>376&&b[0]===0x47&&b[188]===0x47&&b[376]===0x47;
  if(!iso&&!ebml&&!ogg&&!avi&&!mpeg&&!transport)reject('Unrecognized local video container.');
}
export interface VideoMetadata {duration:number;width:number;height:number}
export function validateVideoMetadata(duration:number,width:number,height:number):VideoMetadata{
  if(!Number.isFinite(duration)||duration<=0||!Number.isSafeInteger(width)||!Number.isSafeInteger(height)||width<1||height<1)reject('The file has no finite playable video track.');
  if(width>MAX_VIDEO_DIMENSION||height>MAX_VIDEO_DIMENSION||width*height>MAX_VIDEO_PIXELS)reject('Video frame dimensions exceed the local preview limit.');
  return {duration,width,height};
}
/** Probe actual browser-decoded metadata offscreen before replacing the
 * existing lesson. Caller owns/revokes the candidate object URL. */
export function probeLocalVideo(url:string,signal:AbortSignal):Promise<VideoMetadata>{
  if(!url.startsWith('blob:'))return Promise.reject(new Error('Only local video object URLs are supported.'));
  return new Promise((resolve,rejectPromise)=>{
    if(signal.aborted){rejectPromise(new DOMException('Selection cancelled','AbortError'));return;}
    const video=document.createElement('video');
    video.preload='metadata';video.muted=true;video.playsInline=true;
    let settled=false;
    const cleanup=()=>{
      window.clearTimeout(timer);signal.removeEventListener('abort',abort);
      video.removeEventListener('loadedmetadata',loaded);video.removeEventListener('error',failed);
      video.removeAttribute('src');video.load();
    };
    const done=(result:VideoMetadata|Error)=>{
      if(settled)return;settled=true;cleanup();
      if(result instanceof Error)rejectPromise(result);else resolve(result);
    };
    const abort=()=>done(new DOMException('Selection cancelled','AbortError'));
    const failed=()=>done(new Error('This browser could not read the video format or codec.'));
    const loaded=()=>{try{done(validateVideoMetadata(video.duration,video.videoWidth,video.videoHeight));}catch(err){done(err instanceof Error?err:new Error('Invalid video metadata.'));}};
    const timer=window.setTimeout(()=>done(new Error('Local video metadata reading timed out.')),15000);
    signal.addEventListener('abort',abort,{once:true});video.addEventListener('loadedmetadata',loaded,{once:true});video.addEventListener('error',failed,{once:true});
    video.src=url;
  });
}

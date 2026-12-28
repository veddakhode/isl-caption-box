/** Geometry-only educator fit. Padded normalized-bone supports are not a
 * mesh visibility, occlusion, anatomy, or sign-accuracy guarantee. */
export type SupportPoint = readonly [number, number, number];
export type EyeAnchorSource = 'builtin_eye_geometry' | 'mapped_eye_bones' | 'estimated_head_offset';
export interface LessonAnchor { x:number; eyeY:number; z:number; scale:number; source:EyeAnchorSource }
export interface LessonFit { lookY:number; distance:number; aspect:number }
export interface SupportProjection {
  safe:boolean; maxAbsNdc:number; left:number; right:number; top:number; bottom:number;
  minDepth:number; maxDepth:number;
}
export const LESSON_FOV = 38;
export const LESSON_NEAR = .08;
export const LESSON_FAR = 30;
export const LESSON_MIN_MARGIN = {left:.08,right:.08,top:.10,bottom:.08} as const;
export const MAX_PREFLIGHT_SAMPLES = 48;
const MAX_SUPPORT_POINTS = MAX_PREFLIGHT_SAMPLES*256;
const TANGENT = Math.tan(LESSON_FOV*Math.PI/360);
const validAnchor=(a:LessonAnchor)=>[a.x,a.eyeY,a.z,a.scale].every(Number.isFinite)&&a.scale>=.25&&a.scale<=4;
const distanceCap=(a:LessonAnchor)=>Math.min(12,Math.max(3,8*a.scale));
/** Bounded actual discrete plan samples including both endpoints. */
export function lessonSampleIndices(count:number):number[]{
  if(!Number.isSafeInteger(count)||count<1)return [];
  const n=Math.min(count,MAX_PREFLIGHT_SAMPLES);
  return n===1?[0]:Array.from({length:n},(_,i)=>Math.round(i*(count-1)/(n-1)));
}
/** Analytic perspective projection for a frontal camera fixed at eye Y.
 * Returns per-side viewport margins; behind-camera or nonfinite is unsafe. */
export function projectLessonSupport(points:readonly SupportPoint[],anchor:LessonAnchor,fit:LessonFit):SupportProjection|null{
  if(!validAnchor(anchor)||![fit.lookY,fit.distance,fit.aspect].every(Number.isFinite)||fit.distance<=0||fit.aspect<.2||fit.aspect>5||
    !points.length||points.length>MAX_SUPPORT_POINTS)return null;
  const dy=fit.lookY-anchor.eyeY,length=Math.hypot(dy,fit.distance);
  const fy=dy/length,fz=-fit.distance/length,uy=fit.distance/length,uz=dy/length;
  const cameraZ=anchor.z+fit.distance;
  let minX=Infinity,maxX=-Infinity,minY=Infinity,maxY=-Infinity,minDepth=Infinity,maxDepth=-Infinity;
  for(const p of points){
    if(!Number.isFinite(p[0])||!Number.isFinite(p[1])||!Number.isFinite(p[2]))return null;
    const y=p[1]-anchor.eyeY,z=p[2]-cameraZ,depth=fy*y+fz*z;
    if(!Number.isFinite(depth)||depth<=0)return null;
    const xNdc=(p[0]-anchor.x)/(depth*TANGENT*fit.aspect),yNdc=(uy*y+uz*z)/(depth*TANGENT);
    if(!Number.isFinite(xNdc)||!Number.isFinite(yNdc))return null;
    minX=Math.min(minX,xNdc);maxX=Math.max(maxX,xNdc);minY=Math.min(minY,yNdc);maxY=Math.max(maxY,yNdc);
    minDepth=Math.min(minDepth,depth);maxDepth=Math.max(maxDepth,depth);
  }
  const left=(1+minX)/2,right=(1-maxX)/2,top=(1-maxY)/2,bottom=(1+minY)/2;
  const safe=minDepth>LESSON_NEAR+.01&&maxDepth<LESSON_FAR-.1&&left>=LESSON_MIN_MARGIN.left&&right>=LESSON_MIN_MARGIN.right&&top>=LESSON_MIN_MARGIN.top&&bottom>=LESSON_MIN_MARGIN.bottom;
  return {safe,maxAbsNdc:Math.max(Math.abs(minX),Math.abs(maxX),Math.abs(minY),Math.abs(maxY)),left,right,top,bottom,minDepth,maxDepth};
}
function fitAtLook(points:readonly SupportPoint[],anchor:LessonAnchor,aspect:number,lookY:number,minDistance:number):LessonFit|null{
  let lo=minDistance,hi=distanceCap(anchor);
  const candidate=(distance:number)=>({lookY,distance,aspect});
  if(lo>hi||!projectLessonSupport(points,anchor,candidate(hi))?.safe)return null;
  if(projectLessonSupport(points,anchor,candidate(lo))?.safe)return candidate(lo);
  for(let i=0;i<16;i++){const mid=(lo+hi)/2;if(projectLessonSupport(points,anchor,candidate(mid))?.safe)hi=mid;else lo=mid;}
  const guarded=candidate(Math.min(distanceCap(anchor),hi*1.006));
  return projectLessonSupport(points,anchor,guarded)?.safe?guarded:null;
}
/** Fit stable plan+rig+aspect camera, minimizing excess distance over
 * bounded target-height candidates centered on the measured sign envelope. */
export function fitLessonCamera(points:readonly SupportPoint[],anchor:LessonAnchor,aspect:number):LessonFit|null{
  if(!validAnchor(anchor)||!Number.isFinite(aspect)||aspect<.2||aspect>5||!points.length||points.length>MAX_SUPPORT_POINTS)return null;
  let minY=Infinity,maxY=-Infinity;
  for(const p of points){if(!Number.isFinite(p[0])||!Number.isFinite(p[1])||!Number.isFinite(p[2]))return null;minY=Math.min(minY,p[1]);maxY=Math.max(maxY,p[1]);}
  const span=Math.max(.1,maxY-minY),center=(minY+maxY)/2;
  let best:LessonFit|null=null;
  for(let i=-5;i<=5;i++){
    const fit=fitAtLook(points,anchor,aspect,center+i*span*.04,Math.max(.6,.7*anchor.scale));
    if(fit&&(!best||fit.distance<best.distance))best=fit;
  }
  return best;
}
/** Actual pose guard: never move eye height, aim, or zoom inward within fit. */
export function expandLessonCamera(points:readonly SupportPoint[],anchor:LessonAnchor,fit:LessonFit):LessonFit|null{
  return projectLessonSupport(points,anchor,fit)?.safe?fit:fitAtLook(points,anchor,fit.aspect,fit.lookY,fit.distance);
}

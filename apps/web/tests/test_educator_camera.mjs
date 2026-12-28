import assert from 'node:assert/strict';
import * as THREE from 'three';
import {fitLessonCamera,expandLessonCamera,projectLessonSupport,lessonSampleIndices,LESSON_FOV,LESSON_MIN_MARGIN} from '../src/educatorCamera.ts';
const anchor={x:0,eyeY:1.64,z:0,scale:1,source:'mapped_eye_bones'};
const points=[[-.65,.8,.12],[.67,.75,.20],[-.25,1.83,.15],[.18,1.85,.04],[-.25,.65,-.1],[.23,.65,-.1],[.1,1.5,.45]];
for(const aspect of [.38,.8,1,1.6,2.5]){
 const fit=fitLessonCamera(points,anchor,aspect);assert.ok(fit);
 const p=projectLessonSupport(points,anchor,fit);assert.ok(p.safe);
 for(const side of ['left','right','top','bottom'])assert.ok(p[side]>=LESSON_MIN_MARGIN[side]);
 const camera=new THREE.PerspectiveCamera(LESSON_FOV,aspect,.08,30);
 camera.position.set(anchor.x,anchor.eyeY,anchor.z+fit.distance);camera.lookAt(anchor.x,fit.lookY,anchor.z);camera.updateMatrixWorld(true);
 const projected=points.map(p=>new THREE.Vector3(...p).project(camera));
 assert.ok(Math.abs(Math.max(...projected.flatMap(p=>[Math.abs(p.x),Math.abs(p.y)]))-p.maxAbsNdc)<1e-8);
 const extended=[...points,[.78,1.2,.30]];
 const expanded=expandLessonCamera(extended,anchor,fit);assert.ok(expanded&&expanded.distance>=fit.distance);assert.equal(expanded.lookY,fit.lookY);
 assert.equal(expandLessonCamera(points,anchor,expanded),expanded,'safe profile must not zoom inward');
 assert.equal(expandLessonCamera([[NaN,0,0]],anchor,fit),null);
 assert.equal(expandLessonCamera([[1e9,1,0]],anchor,fit),null);
 assert.equal(projectLessonSupport([[0,anchor.eyeY,anchor.z+fit.distance+1]],anchor,fit),null);
}
const wide=fitLessonCamera(points,anchor,1.6);const wider=expandLessonCamera([...points,[1.8,1.2,.3]],anchor,wide);assert.ok(wider.distance>wide.distance);
assert.deepEqual(lessonSampleIndices(3),[0,1,2]);assert.equal(lessonSampleIndices(9001).length,48);assert.equal(lessonSampleIndices(9001).at(-1),9000);assert.equal(new Set(lessonSampleIndices(9001)).size,48);
assert.equal(fitLessonCamera(points,anchor,0),null);assert.equal(fitLessonCamera(points,{...anchor,eyeY:Infinity},1),null);
console.log('Eye-height fit: exact THREE projection, margins, narrow/wide aspect, outward-only expansion, finite/depth and bounded sample checks passed.');

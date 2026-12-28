import assert from 'node:assert/strict';
import * as THREE from 'three';
import {validateLocalAvatar,checkAvatarFileSelection,localAvatarSelected,LOCAL_AVATAR_URL,MAX_AVATAR_BYTES} from '../src/avatarPolicy.ts';
import {registerExportHook} from '../src/exportHook.ts';
import {createVRMHumanoidAdapter} from '../src/retarget.ts';
function glb(obj,bin=null){
  const raw=Buffer.from(JSON.stringify(obj)),json=Buffer.concat([raw,Buffer.alloc((4-raw.length%4)%4,32)]);
  const data=bin&&Buffer.concat([bin,Buffer.alloc((4-bin.length%4)%4)]);
  const head=Buffer.alloc(20);head.writeUInt32LE(0x46546c67,0);head.writeUInt32LE(2,4);head.writeUInt32LE(20+json.length+(data?8+data.length:0),8);head.writeUInt32LE(json.length,12);head.writeUInt32LE(0x4e4f534a,16);
  const chunks=[head,json];
  if(data){const h=Buffer.alloc(8);h.writeUInt32LE(data.length,0);h.writeUInt32LE(0x004e4942,4);chunks.push(h,data);}
  return Buffer.concat(chunks);
}
const root={asset:{version:'2.0'},extensions:{VRMC_vrm:{specVersion:'1.0'}}};
const valid={...root,buffers:[{byteLength:12}],bufferViews:[{buffer:0,byteLength:12}],accessors:[{bufferView:0,componentType:5126,count:1,type:'VEC3'}],meshes:[{primitives:[{attributes:{POSITION:0}}]}],nodes:[{mesh:0}],scenes:[{nodes:[0]}],scene:0};
const validate=(data,bin)=>validateLocalAvatar(new Blob([glb(data,bin)]));
assert.equal(localAvatarSelected('?export=1'),false);
assert.equal(localAvatarSelected('?avatar=local'),true);
assert.equal(localAvatarSelected('?avatar=https://external.example/model.vrm'),false);
assert.equal(LOCAL_AVATAR_URL,'/local-avatar/avatar.vrm');
checkAvatarFileSelection({name:'preview.VRM',size:1024,type:'application/octet-stream'});
assert.throws(()=>checkAvatarFileSelection({name:'preview.html',size:1024,type:'text/html'}),/Choose/);
assert.throws(()=>checkAvatarFileSelection({name:'large.vrm',size:MAX_AVATAR_BYTES+1,type:''}),/100 MiB/);
await validate(valid,Buffer.alloc(12));
await validate({...root,extensions:{VRM:{meta:{title:'教育'}}},buffers:[{byteLength:12,uri:'data:application/octet-stream;base64,'+Buffer.alloc(12).toString('base64')}]});
const png=(w,h)=>{const b=Buffer.alloc(24);Buffer.from([137,80,78,71,13,10,26,10]).copy(b);b.writeUInt32BE(13,8);b.write('IHDR',12);b.writeUInt32BE(w,16);b.writeUInt32BE(h,20);return 'data:image/png;base64,'+b.toString('base64');};
await validate({...root,images:[{uri:png(16,16)}]});
const jpeg=Buffer.from([0xff,0xd8,0xff,0xc0,0,11,8,0,16,0,16,1,1,0x11,0,0xff,0xd9]);
await validate({...root,images:[{uri:'data:image/jpeg;base64,'+jpeg.toString('base64')}]});
const webp=Buffer.alloc(30);webp.write('RIFF');webp.writeUInt32LE(22,4);webp.write('WEBP',8);webp.write('VP8X',12);webp.writeUInt32LE(10,16);webp[24]=15;webp[27]=15;
await validate({...root,images:[{uri:'data:image/webp;base64,'+webp.toString('base64')}]});

const bad=[
  [{asset:{version:'2.0'}},/does not declare/],
  [{...root,buffers:[{byteLength:4,uri:'https://external.example/buffer.bin'}]},/external URLs/],
  [{...root,images:[{uri:'https://external.example/image.png'}]},/external URLs/],
  [{...root,buffers:[{byteLength:4,uri:'blob:https://external.example/u'}]},/external URLs/],
  [{...root,images:[{uri:'data:image/svg+xml;base64,AA=='}]},/Unsupported/],
  [{...root,images:[{uri:'data:image/png;base64,not@base64'}]},/Malformed/],
  [{...root,images:[{uri:png(8193,1)}]},/dimensions/],
  [{...root,images:[{uri:png(8192,8192)},{uri:png(2,2)}]},/pixel budget/],
  [{...root,buffers:[{byteLength:1000}]},/Missing/],
  [{...root,buffers:[{byteLength:12,uri:'data:application/octet-stream;base64,AA=='}]},/length/],
  [{...root,accessors:[{componentType:5126,count:100000000,type:'VEC3'}]},/accessor/],
  [{...root,accessors:Array(20).fill({componentType:5126,count:2_000_000,type:'VEC3'})},/budget/],
  [{...valid,bufferViews:[{buffer:0,byteLength:99}]},/beyond/,Buffer.alloc(12)],
  [{...valid,accessors:[{bufferView:0,componentType:5126,count:100,type:'VEC3'}]},/beyond/,Buffer.alloc(12)],
  [{...valid,accessors:[{componentType:5126,count:1,type:'VEC3',sparse:{count:1,indices:{bufferView:0,componentType:5125},values:{bufferView:0,byteOffset:8}}}]},/beyond/,Buffer.alloc(12)],
  [{...valid,nodes:[{children:[0]}]},/Cyclic/,Buffer.alloc(12)],
  [{...valid,nodes:[{children:[2]},{children:[2]},{}]},/tree/,Buffer.alloc(12)],
  [{...root,nodes:Array.from({length:130},(_,i)=>i<129?{children:[i+1]}:{})},/deep/],
  [{...root,extensionsUsed:['EXT_meshopt_compression']},/unsupported/],
  [{...root,nodes:[{translation:[1e100,0,0]}]},/transform/],
  [{...root,images:Array(129).fill({uri:png(1,1)})},/excessive/],
  [{...valid,meshes:[{primitives:[{attributes:{POSITION:9}}]}]},/reference/,Buffer.alloc(12)]
];
for(const [data,re,bin] of bad)await assert.rejects(validate(data,bin),re);
const proper=glb(valid,Buffer.alloc(12));
const truncated=proper.subarray(0,-3);
await assert.rejects(validateLocalAvatar(new Blob([truncated])),/GLB/);
const wrongBin=Buffer.from(proper);wrongBin.writeUInt32LE(100000,20+wrongBin.readUInt32LE(12));await assert.rejects(validateLocalAvatar(new Blob([wrongBin])),/binary chunk/);
const trailing=Buffer.concat([proper,Buffer.alloc(4)]);trailing.writeUInt32LE(trailing.length,8);await assert.rejects(validateLocalAvatar(new Blob([trailing])),/trailing/);
const misaligned=Buffer.from(proper);misaligned.writeUInt32LE(misaligned.readUInt32LE(12)-1,12);await assert.rejects(validateLocalAvatar(new Blob([misaligned])),/JSON chunk/);
await assert.rejects(validateLocalAvatar({size:MAX_AVATAR_BYTES+1,slice(){assert.fail('oversize read');}}),/100 MiB/);
await assert.rejects(validateLocalAvatar(new Blob(['version https://git-lfs.github.com/spec/v1'])),/GLB/);
// Actual Three.js ownership cleanup for local renderer resources.
const scene=new THREE.Group(),texture=new THREE.Texture(),geometry=new THREE.BoxGeometry(),material=new THREE.MeshStandardMaterial({map:texture});
scene.add(new THREE.Mesh(geometry,material));const disposed={texture:0,geometry:0,material:0};
for(const [key,obj] of Object.entries({texture,geometry,material}))obj.addEventListener('dispose',()=>disposed[key]++);
const adapter=createVRMHumanoidAdapter({scene},'synthetic disposal fixture');adapter.dispose();adapter.dispose();
assert.deepEqual(disposed,{texture:1,geometry:1,material:1});
globalThis.window={};let ready=false;
const unregister=registerExportHook({getDuration:()=>1,getFps:()=>30,setTime(){},loadPlan(){},getState:()=>({ready})});
assert.equal(window.__ISL_EXPORT_API__.ready,false);ready=true;assert.equal(window.__ISL_EXPORT_API__.ready,true);ready=false;assert.equal(window.__ISL_EXPORT_API__.ready,false);unregister();assert.equal(window.__ISL_EXPORT_API__,undefined);
console.log('VRM GLB structure, embedded resource/geometry/texture budgets, '+bad.length+' malformed fixtures, chunk truncation/trailing, decoded resource disposal and avatar policy passed.');

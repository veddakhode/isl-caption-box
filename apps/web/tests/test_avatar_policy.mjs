import assert from 'node:assert/strict';
import { validateLocalAvatar, localAvatarSelected, LOCAL_AVATAR_URL } from '../src/avatarPolicy.ts';
import { registerExportHook } from '../src/exportHook.ts';
function glb(obj) {
  const str=JSON.stringify(obj); const pad=(4-str.length%4)%4;
  const json=Buffer.from(str+' '.repeat(pad)); const head=Buffer.alloc(20);
  head.writeUInt32LE(0x46546c67,0); head.writeUInt32LE(2,4); head.writeUInt32LE(20+json.length,8); head.writeUInt32LE(json.length,12); head.writeUInt32LE(0x4e4f534a,16);
  return new Blob([head,json]);
}
assert.equal(localAvatarSelected('?export=1'),false);
assert.equal(localAvatarSelected('?avatar=local'),true);
assert.equal(localAvatarSelected('?avatar=https://external.example/model.vrm'),false);
assert.equal(LOCAL_AVATAR_URL,'/local-avatar/avatar.vrm');
await validateLocalAvatar(glb({asset:{version:'2.0'},buffers:[{byteLength:0}],images:[{uri:'data:image/png;base64,AA=='}]}));
await assert.rejects(validateLocalAvatar(glb({buffers:[{uri:'https://external.example/buffer.bin'}]})),/external URLs/);
await assert.rejects(validateLocalAvatar(new Blob(['version https://git-lfs.github.com/spec/v1'])),/GLB/);
globalThis.window={}; let ready=false;
const unregister=registerExportHook({getDuration:()=>1,getFps:()=>30,setTime(){},loadPlan(){},getState:()=>({ready})});
assert.equal(window.__ISL_EXPORT_API__.ready,false); ready=true;
assert.equal(window.__ISL_EXPORT_API__.ready,true); ready=false;
assert.equal(window.__ISL_EXPORT_API__.ready,false); unregister(); assert.equal(window.__ISL_EXPORT_API__,undefined);
console.log('Avatar policy and live capture-ready getter assertions passed');

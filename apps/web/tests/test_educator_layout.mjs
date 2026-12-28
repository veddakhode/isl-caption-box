import assert from 'node:assert/strict';
import {defaultEduLayout,sanitizeLayout,readEduLayout,persistEduLayout,portraitMediaBounds,presetVideoShare,EDU_LAYOUT_STORAGE_KEY} from '../src/educatorLayout.ts';
assert.deepEqual(defaultEduLayout(),{wide:{video:60,preset:'balanced'},stacked:{video:40,preset:'balanced'}});
assert.deepEqual(sanitizeLayout({wide:{video:Infinity,preset:'custom'},stacked:{video:500,preset:'signer'},media:'private'}),{wide:{video:60,preset:'balanced'},stacked:{video:70,preset:'signer'}});
assert.deepEqual(sanitizeLayout({wide:{video:42,preset:'invalid'}}),defaultEduLayout());
assert.equal(presetVideoShare('balanced','stacked',60),40);assert.equal(presetVideoShare('balanced','wide',40),60);
for(const width of [260,320,342,390,640,700])for(const hasVideo of [true,false]){
  const {total,min,max}=portraitMediaBounds(width,hasVideo);assert.ok(min<=max);assert.ok(total*min/100 >= (hasVideo?160:206));assert.ok(total*(100-max)/100>=Math.max(250,Math.round(width*.72)));
}
let saved='';globalThis.window={localStorage:{getItem:key=>{assert.equal(key,EDU_LAYOUT_STORAGE_KEY);return saved;},setItem:(key,v)=>{assert.equal(key,EDU_LAYOUT_STORAGE_KEY);saved=v;}}};
assert.deepEqual(readEduLayout(),defaultEduLayout());persistEduLayout({wide:{video:55,preset:'custom'},stacked:{video:45,preset:'custom'}});assert.deepEqual(readEduLayout(),{wide:{video:55,preset:'custom'},stacked:{video:45,preset:'custom'}});
saved='{broken';assert.deepEqual(readEduLayout(),defaultEduLayout());
window.localStorage.getItem=()=>{throw new Error('disabled');};window.localStorage.setItem=()=>{throw new Error('disabled');};assert.deepEqual(readEduLayout(),defaultEduLayout());assert.doesNotThrow(()=>persistEduLayout(defaultEduLayout()));
console.log('Layout geometry, presets and safe local preference storage passed');

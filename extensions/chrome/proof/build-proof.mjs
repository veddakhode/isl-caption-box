/** Reproducible private unpacked extension build; production manifest untouched. */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
const source=path.dirname(fileURLToPath(import.meta.url));
if(process.argv.length!==3)throw Error('Usage: node extensions/chrome/proof/build-proof.mjs <new output directory>');
const output=path.resolve(process.argv[2]);
const production=path.resolve(source,'..');
if(output===production||output.startsWith(production+path.sep))throw Error('Build outside the production extension directory.');
fs.mkdirSync(output); // fail if already exists; never overwrite existing directories
const manifest={
  manifest_version:3,name:'ISL Bridge Trust Proof (private test only)',version:'0.0.1',
  description:'Private fixture-only runtime port and frame correlation proof; no caption or sign transport.',
  permissions:[],host_permissions:[],
  background:{service_worker:'proof-worker.js'},
  content_scripts:[{matches:['https://www.youtube.com/*','https://m.youtube.com/*'],
    js:['proof-protocol.js','proof-top.js'],run_at:'document_idle',all_frames:false}],
  web_accessible_resources:[{resources:['viewer.html'],matches:['https://www.youtube.com/*','https://m.youtube.com/*']}],
  content_security_policy:{extension_pages:"script-src 'self'; object-src 'self'"},
};
fs.writeFileSync(path.join(output,'manifest.json'),JSON.stringify(manifest,null,2)+'\n');
for(const name of ['proof-protocol.js','proof-worker.js','proof-top.js','viewer.html','proof-viewer.js']){
  fs.copyFileSync(path.join(source,name),path.join(output,name));
}
console.log('Private proof build written; no production extension files changed.');

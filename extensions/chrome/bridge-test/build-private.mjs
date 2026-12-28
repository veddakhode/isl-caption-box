import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {build} from '../../../apps/web/node_modules/esbuild/lib/main.js';
const source=path.dirname(fileURLToPath(import.meta.url));
if(process.argv.length!==3)throw Error('Usage: build-private.mjs <new temporary directory>');
const output=path.resolve(process.argv[2]),production=path.resolve(source,'..');
if(output===production||output.startsWith(production+path.sep))throw Error('Build outside production extension directory');
fs.mkdirSync(output);
const manifest={manifest_version:3,name:'ISL B1 Private transport fixture',version:'0.0.1',
 description:'Synthetic trusted viewer transport test only, no production signing.',
 permissions:[],host_permissions:['http://127.0.0.1:8000/*'],
 background:{service_worker:'worker.js'},
 content_scripts:[{matches:['https://www.youtube.com/*','https://m.youtube.com/*'],js:['proof-protocol.js','top.js'],run_at:'document_idle',all_frames:false}],
 web_accessible_resources:[{resources:['viewer.html'],matches:['https://www.youtube.com/*','https://m.youtube.com/*']}],
 content_security_policy:{extension_pages:"script-src 'self'; object-src 'self'"}};
fs.writeFileSync(path.join(output,'manifest.json'),JSON.stringify(manifest,null,2)+'\n');
fs.copyFileSync(path.join(source,'../proof/proof-protocol.js'),path.join(output,'proof-protocol.js'));
for(const name of ['worker.js','top.js','viewer.js','viewer.html'])fs.copyFileSync(path.join(source,name),path.join(output,name));
await build({entryPoints:[path.join(source,'transport.ts')],outfile:path.join(output,'transport.js'),bundle:true,
 format:'iife',globalName:'BridgeTransport',platform:'browser',target:'chrome120',legalComments:'none'});

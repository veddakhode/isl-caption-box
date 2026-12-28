export const LOCAL_AVATAR_URL = '/local-avatar/avatar.vrm';
export const MAX_AVATAR_BYTES = 100 * 1024 * 1024;
const MAX_JSON_BYTES = 8 * 1024 * 1024;
const MAX_ACCESSOR_BYTES = 256 * 1024 * 1024;
const MAX_IMAGE_PIXELS = 64 * 1024 * 1024;
const MAX_IMAGE_DIMENSION = 8192;
const MAX_IMAGE_HEADER = 1024 * 1024;
const LIMITS = {buffers:32,bufferViews:16384,accessors:16384,images:128,textures:256,samplers:128,meshes:2048,nodes:8192,skins:128,materials:512,scenes:64,animations:128} as const;
type RecordValue = Record<string,unknown>;
const object = (v:unknown):v is RecordValue=>typeof v==='object'&&v!==null&&!Array.isArray(v);
const integer = (v:unknown,min:number,max:number):v is number=>typeof v==='number'&&Number.isSafeInteger(v)&&v>=min&&v<=max;
function invalid(message:string):never{throw new Error(message);}
function records(v:unknown,limit:number,label:string):RecordValue[]{
  if(v===undefined)return [];
  if(!Array.isArray(v)||v.length>limit||!v.every(object))invalid(`Invalid or excessive VRM ${label}.`);
  return v as RecordValue[];
}
function index(v:unknown,count:number,label:string):number{
  if(!integer(v,0,count-1))invalid(`Invalid VRM ${label} reference.`);return v;
}
function offset(v:unknown):number{if(v===undefined)return 0;if(!integer(v,0,MAX_AVATAR_BYTES))invalid('Invalid VRM byte offset.');return v;}
function requireRange(start:number,bytes:number,limit:number){if(!Number.isSafeInteger(start+bytes)||start<0||bytes<0||start+bytes>limit)invalid('VRM resource extends beyond declared bytes.');}
function boundedJson(root:unknown){
  const pending:Array<[unknown,number]>=[[root,0]];let visited=0;
  while(pending.length){const [v,depth]=pending.pop()!;
    if(++visited>750000||depth>64)invalid('VRM JSON nesting or item budget exceeded.');
    if(typeof v==='number'&&!Number.isFinite(v))invalid('VRM JSON contains nonfinite values.');
    if(Array.isArray(v))for(const item of v)pending.push([item,depth+1]);
    else if(object(v))for(const item of Object.values(v))pending.push([item,depth+1]);
  }
}
function decodeData(uri:unknown,allowed:ReadonlySet<string>):{blob:Blob;mime:string}{
  if(typeof uri!=='string'||!uri.startsWith('data:'))invalid('VRM must embed buffers and textures; external URLs are not allowed.');
  const comma=uri.indexOf(','),header=uri.slice(5,comma).toLowerCase();
  if(comma<0||!header.endsWith(';base64'))invalid('VRM embedded resources must use supported base64 data URIs.');
  const mime=header.slice(0,-7);
  if(!allowed.has(mime))invalid('Unsupported embedded VRM resource type.');
  let decoded:string;
  try{decoded=atob(uri.slice(comma+1));}catch{invalid('Malformed embedded VRM resource.');}
  const bytes=new Uint8Array(decoded.length);
  for(let i=0;i<decoded.length;i++)bytes[i]=decoded.charCodeAt(i);
  return {blob:new Blob([bytes],{type:mime}),mime};
}
const BUFFER_MIMES=new Set(['application/octet-stream','application/gltf-buffer']);
const IMAGE_MIMES=new Set(['image/png','image/jpeg','image/webp']);
function imageDimensions(bytes:Uint8Array,mime:string):[number,number]{
  const d=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength),n=bytes.length;
  const ascii=(start:number,end:number)=>String.fromCharCode(...bytes.subarray(start,end));
  if(mime==='image/png'&&n>=24&&bytes[0]===137&&ascii(1,4)==='PNG'&&bytes[4]===13&&bytes[5]===10&&bytes[6]===26&&bytes[7]===10&&d.getUint32(8)===13&&ascii(12,16)==='IHDR')return [d.getUint32(16),d.getUint32(20)];
  if(mime==='image/jpeg'&&n>=4&&bytes[0]===255&&bytes[1]===216){
    let pos=2;
    const sof=new Set([0xc0,0xc1,0xc2,0xc3,0xc5,0xc6,0xc7,0xc9,0xca,0xcb,0xcd,0xce,0xcf]);
    while(pos+3<n&&bytes[pos]===255){
      while(pos<n&&bytes[pos]===255)pos++;
      const marker=bytes[pos++];if(marker===0xda||marker===0xd9||pos+2>n)break;
      const len=d.getUint16(pos);if(len<2||pos+len>n)break;
      if(sof.has(marker)&&len>=7)return [d.getUint16(pos+5),d.getUint16(pos+3)];
      pos+=len;
    }
  }
  if(mime==='image/webp'&&n>=30&&ascii(0,4)==='RIFF'&&ascii(8,12)==='WEBP'){
    const chunk=ascii(12,16);
    if(chunk==='VP8X')return [1+bytes[24]+(bytes[25]<<8)+(bytes[26]<<16),1+bytes[27]+(bytes[28]<<8)+(bytes[29]<<16)];
    if(chunk==='VP8L'&&bytes[20]===0x2f){const packed=d.getUint32(21,true);return [1+(packed&0x3fff),1+((packed>>>14)&0x3fff)];}
    if(chunk==='VP8 '&&bytes[23]===0x9d&&bytes[24]===1&&bytes[25]===0x2a)return [d.getUint16(26,true)&0x3fff,d.getUint16(28,true)&0x3fff];
  }
  return invalid('Malformed or unsupported VRM texture header.');
}
const COMPONENT_BYTES:Record<number,number>={5120:1,5121:1,5122:2,5123:2,5125:4,5126:4};
const TYPES:Record<string,number>={SCALAR:1,VEC2:2,VEC3:3,VEC4:4,MAT2:4,MAT3:9,MAT4:16};
function elementBytes(type:string,component:number):number{
  if(type.startsWith('MAT')){const side=Number(type.slice(3));return Math.ceil(side*component/4)*4*side;}
  return TYPES[type]*component;
}
export function localAvatarSelected(search:string):boolean{return new URLSearchParams(search).get('avatar')==='local';}
export function checkAvatarFileSelection(file:Pick<File,'name'|'size'|'type'>):void{
  if(!file.name.toLowerCase().endsWith('.vrm')||/^(text|image|audio|video)\//i.test(file.type))invalid('Choose a local .vrm model file.');
  if(file.size<20||file.size>MAX_AVATAR_BYTES)invalid('VRM must be a non-empty GLB no larger than 100 MiB.');
}

/** Conservative local VRM subset preflight. This bounds bytes, references and
 * allocations before GLTFLoader, not full glTF/VRM semantic certification. */
export async function validateLocalAvatar(blob:Blob):Promise<void>{
  if(blob.size<20||blob.size>MAX_AVATAR_BYTES)invalid('VRM must be a non-empty GLB no larger than 100 MiB.');
  const h=new DataView(await blob.slice(0,20).arrayBuffer());
  if(h.getUint32(0,true)!==0x46546c67||h.getUint32(4,true)!==2||h.getUint32(8,true)!==blob.size||h.getUint32(16,true)!==0x4e4f534a)invalid('VRM is not a valid self-contained GLB 2.0 file.');
  const len=h.getUint32(12,true),jsonEnd=20+len;
  if(!len||len%4||len>MAX_JSON_BYTES||jsonEnd>blob.size)invalid('Invalid VRM JSON chunk.');
  let binary:Blob|null=null;
  if(jsonEnd<blob.size){
    if(blob.size-jsonEnd<8)invalid('Truncated VRM binary chunk.');
    const binh=new DataView(await blob.slice(jsonEnd,jsonEnd+8).arrayBuffer()),binlen=binh.getUint32(0,true);
    if(binh.getUint32(4,true)!==0x004e4942||binlen%4||jsonEnd+8+binlen!==blob.size)invalid('Invalid or trailing VRM binary chunk.');
    binary=blob.slice(jsonEnd+8);
  }
  let raw:unknown;
  try{raw=JSON.parse(new TextDecoder('utf-8',{fatal:true}).decode(await blob.slice(20,jsonEnd).arrayBuffer()));}catch{invalid('Malformed VRM JSON.');}
  if(!object(raw))invalid('Invalid VRM JSON.');
  boundedJson(raw);
  if(!object(raw.asset)||raw.asset.version!=='2.0')invalid('VRM requires glTF 2.0 asset metadata.');
  if(!object(raw.extensions)||(!object(raw.extensions.VRM)&&!object(raw.extensions.VRMC_vrm)))invalid('The GLB does not declare VRM 0.x or 1.0.');
  const forbidden=new Set(['KHR_draco_mesh_compression','EXT_meshopt_compression','KHR_texture_basisu']);
  for(const k of ['extensionsUsed','extensionsRequired']){
    const values=raw[k];
    if(values!==undefined&&(!Array.isArray(values)||values.length>128||!values.every(x=>typeof x==='string')))invalid('Invalid VRM extensions.');
    if(Array.isArray(values)&&values.some(x=>forbidden.has(x)))invalid('Compressed VRM resources require an unsupported local decoder.');
  }
  const lists=Object.fromEntries(Object.entries(LIMITS).map(([k,v])=>[k,records(raw[k],v,k)])) as Record<keyof typeof LIMITS,RecordValue[]>;
  const buffers:Blob[]=[];let sumBufferBytes=0;
  for(const [i,b] of lists.buffers.entries()){
    if(!integer(b.byteLength,0,MAX_AVATAR_BYTES))invalid('Invalid VRM buffer length.');
    let bytes:Blob;
    if(b.uri!==undefined){if(i===0&&binary)invalid('The GLB binary buffer cannot also specify a URI.');bytes=decodeData(b.uri,BUFFER_MIMES).blob;}
    else{if(i!==0||(!binary&&b.byteLength!==0))invalid('Missing VRM binary buffer.');bytes=binary??new Blob();}
    if(bytes.size<b.byteLength||bytes.size-b.byteLength>3)invalid('VRM buffer length does not match embedded data.');
    sumBufferBytes+=b.byteLength;if(sumBufferBytes>MAX_AVATAR_BYTES)invalid('VRM buffer byte budget exceeded.');
    buffers.push(bytes.slice(0,b.byteLength));
  }
  if(binary&&!buffers.length)invalid('Undeclared VRM binary buffer.');
  const views=lists.bufferViews.map(v=>{
    const b=index(v.buffer,buffers.length,'buffer'),start=offset(v.byteOffset);
    if(!integer(v.byteLength,1,MAX_AVATAR_BYTES))invalid('Invalid VRM buffer view length.');
    requireRange(start,v.byteLength,buffers[b].size);
    if(v.byteStride!==undefined&&(!integer(v.byteStride,4,252)||v.byteStride%4))invalid('Invalid VRM buffer stride.');
    if(object(v.extensions)&&Object.keys(v.extensions).some(k=>forbidden.has(k)))invalid('Unsupported compressed VRM buffer view.');
    return {buffer:b,start,length:v.byteLength,stride:v.byteStride as number|undefined};
  });
  let decodedBytes=0;
  for(const a of lists.accessors){
    if(!integer(a.count,1,2_000_000)||typeof a.type!=='string'||!Object.hasOwn(TYPES,a.type)||typeof a.componentType!=='number'||!Object.hasOwn(COMPONENT_BYTES,a.componentType))invalid('Invalid or excessive VRM accessor.');
    const comp=COMPONENT_BYTES[a.componentType],element=elementBytes(a.type,comp),start=offset(a.byteOffset);
    decodedBytes+=a.count*Math.max(element,TYPES[a.type]*4);
    if(decodedBytes>MAX_ACCESSOR_BYTES)invalid('VRM decoded geometry budget exceeded.');
    if(start%comp)invalid('Misaligned VRM accessor.');
    if(a.bufferView!==undefined){const v=views[index(a.bufferView,views.length,'accessor buffer view')];const stride=v.stride??element;
      if(stride<element||stride%comp||(v.start+start)%comp)invalid('Invalid VRM accessor stride.');
      requireRange(start,(a.count-1)*stride+element,v.length);
    }else if(start!==0)invalid('Accessor without buffer view has an offset.');
    if(a.sparse!==undefined){
      const sp=a.sparse;
      if(!object(sp)||!integer(sp.count,1,a.count)||!object(sp.indices)||!object(sp.values)||![5121,5123,5125].includes(sp.indices.componentType as number))invalid('Invalid sparse VRM accessor.');
      const iv=views[index(sp.indices.bufferView,views.length,'sparse index view')],vv=views[index(sp.values.bufferView,views.length,'sparse value view')];
      const ic=COMPONENT_BYTES[sp.indices.componentType as number],io=offset(sp.indices.byteOffset),vo=offset(sp.values.byteOffset);
      if(iv.stride!==undefined||vv.stride!==undefined||(io+iv.start)%ic||(vo+vv.start)%comp)invalid('Invalid sparse VRM accessor alignment.');
      requireRange(io,sp.count*ic,iv.length);requireRange(vo,sp.count*element,vv.length);
    }
  }
  let pixels=0;
  for(const image of lists.images){
    let data:Blob,mime:string;
    if(image.uri!==undefined){if(image.bufferView!==undefined)invalid('VRM image has two sources.');const embedded=decodeData(image.uri,IMAGE_MIMES);data=embedded.blob;mime=embedded.mime;}
    else{const v=views[index(image.bufferView,views.length,'image buffer view')];if(typeof image.mimeType!=='string'||!IMAGE_MIMES.has(image.mimeType))invalid('Unsupported VRM texture type.');mime=image.mimeType;data=buffers[v.buffer].slice(v.start,v.start+v.length);}
    const [w,height]=imageDimensions(new Uint8Array(await data.slice(0,MAX_IMAGE_HEADER).arrayBuffer()),mime);
    if(!integer(w,1,MAX_IMAGE_DIMENSION)||!integer(height,1,MAX_IMAGE_DIMENSION))invalid('VRM texture dimensions exceed local limits.');
    pixels+=w*height;if(pixels>MAX_IMAGE_PIXELS)invalid('VRM decoded texture pixel budget exceeded.');
  }
  for(const t of lists.textures){
    if(t.source!==undefined)index(t.source,lists.images.length,'texture image');
    if(t.sampler!==undefined)index(t.sampler,lists.samplers.length,'texture sampler');
    if(object(t.extensions)&&Object.keys(t.extensions).some(k=>forbidden.has(k)))invalid('Unsupported compressed VRM texture.');
  }
  let primitiveCount=0,attributeRefs=0,totalMeshVertices=0,totalMeshIndices=0;
  const meshBudgets:Array<{vertices:number;indices:number}>=[];
  for(const mesh of lists.meshes){
    const primitives=records(mesh.primitives,1024,'mesh primitives');if(!primitives.length)invalid('VRM mesh has no primitives.');
    primitiveCount+=primitives.length;if(primitiveCount>8192)invalid('VRM primitive budget exceeded.');
    let vertices=0,indices=0;
    for(const p of primitives){
      if(!object(p.attributes)||p.attributes.POSITION===undefined)invalid('VRM primitive is missing positions.');
      const position=lists.accessors[index(p.attributes.POSITION,lists.accessors.length,'position accessor')];
      if(position.type!=='VEC3')invalid('Invalid VRM position accessor.');
      vertices+=position.count as number;
      for(const a of Object.values(p.attributes)){index(a,lists.accessors.length,'mesh attribute');attributeRefs++;}
      if(p.indices!==undefined){const a=lists.accessors[index(p.indices,lists.accessors.length,'mesh indices')];if(a.type!=='SCALAR'||![5121,5123,5125].includes(a.componentType as number))invalid('Invalid VRM index accessor.');indices+=a.count as number;}
      if(p.material!==undefined)index(p.material,lists.materials.length,'mesh material');
      if(object(p.extensions)&&Object.keys(p.extensions).some(k=>forbidden.has(k)))invalid('Unsupported compressed VRM mesh.');
      for(const target of records(p.targets,256,'morph targets'))for(const a of Object.values(target)){index(a,lists.accessors.length,'morph attribute');attributeRefs++;}
      if(attributeRefs>65536)invalid('VRM geometry reference budget exceeded.');
    }
    totalMeshVertices+=vertices;totalMeshIndices+=indices;meshBudgets.push({vertices,indices});
    if(totalMeshVertices>3_000_000||totalMeshIndices>12_000_000)invalid('VRM mesh vertex/index budget exceeded.');
  }
  let instanceVertices=0,instanceIndices=0;
  const parents=new Uint8Array(lists.nodes.length),children:number[][]=[];
  for(const node of lists.nodes){
    if(node.mesh!==undefined){const m=meshBudgets[index(node.mesh,lists.meshes.length,'node mesh')];instanceVertices+=m.vertices;instanceIndices+=m.indices;if(instanceVertices>3_000_000||instanceIndices>12_000_000)invalid('VRM mesh instance budget exceeded.');}
    for(const [key,length] of [['translation',3],['rotation',4],['scale',3],['matrix',16]] as const){const v=node[key];if(v!==undefined&&(!Array.isArray(v)||v.length!==length||!v.every(x=>typeof x==='number'&&Number.isFinite(x)&&Math.abs(x)<=1e6)))invalid('Invalid VRM node transform.');}
    if(node.skin!==undefined)index(node.skin,lists.skins.length,'node skin');
    const ns=node.children??[];
    if(!Array.isArray(ns)||ns.length>lists.nodes.length)invalid('Invalid VRM node children.');
    children.push(ns.map(v=>{const i=index(v,lists.nodes.length,'node child');if(++parents[i]>1)invalid('VRM node hierarchy is not a tree.');return i;}));
  }
  // Iterative tree traversal prevents recursive loader failures on cycles/deep graphs.
  const visit=new Uint8Array(children.length),stack=children.flatMap((_,i)=>parents[i]===0?[[i,1]]:[]);
  let seen=0;
  while(stack.length){const [i,depth]=stack.pop()!;if(visit[i]||depth>128)invalid('Cyclic or excessively deep VRM node hierarchy.');visit[i]=1;seen++;for(const child of children[i])stack.push([child,depth+1]);}
  if(seen!==children.length)invalid('Cyclic VRM node hierarchy.');
  for(const scene of lists.scenes){const ns=scene.nodes??[];if(!Array.isArray(ns)||ns.length>lists.nodes.length)invalid('Invalid VRM scene nodes.');for(const n of ns)index(n,lists.nodes.length,'scene node');}
  if(raw.scene!==undefined)index(raw.scene,lists.scenes.length,'default scene');
  for(const skin of lists.skins){
    if(!Array.isArray(skin.joints)||!skin.joints.length||skin.joints.length>1024)invalid('Invalid VRM skin joints.');
    for(const j of skin.joints)index(j,lists.nodes.length,'skin joint');
    if(skin.inverseBindMatrices!==undefined)index(skin.inverseBindMatrices,lists.accessors.length,'inverse bind matrices');
    if(skin.skeleton!==undefined)index(skin.skeleton,lists.nodes.length,'skin skeleton');
  }
  let channels=0;
  for(const animation of lists.animations){
    const samplers=records(animation.samplers,4096,'animation samplers');
    for(const sampler of samplers){index(sampler.input,lists.accessors.length,'animation input');index(sampler.output,lists.accessors.length,'animation output');}
    for(const channel of records(animation.channels,4096,'animation channels')){index(channel.sampler,samplers.length,'animation sampler');if(object(channel.target)&&channel.target.node!==undefined)index(channel.target.node,lists.nodes.length,'animation target');channels++;}
    if(channels>8192)invalid('VRM animation channel budget exceeded.');
  }
}

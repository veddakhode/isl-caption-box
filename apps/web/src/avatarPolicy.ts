export const LOCAL_AVATAR_URL = '/local-avatar/avatar.vrm';
export const MAX_AVATAR_BYTES = 100 * 1024 * 1024;
export function localAvatarSelected(search: string): boolean {
  return new URLSearchParams(search).get('avatar') === 'local';
}
/** Reject external buffers/textures before Three.js parses the local file. */
export async function validateLocalAvatar(blob: Blob): Promise<void> {
  if (blob.size < 20 || blob.size > MAX_AVATAR_BYTES) throw new Error('VRM must be a non-empty GLB no larger than 100 MiB.');
  const h = new DataView(await blob.slice(0,20).arrayBuffer());
  if (h.getUint32(0,true)!==0x46546c67 || h.getUint32(4,true)!==2 || h.getUint32(8,true)!==blob.size || h.getUint32(16,true)!==0x4e4f534a) throw new Error('VRM is not a valid self-contained GLB 2.0 file.');
  const len=h.getUint32(12,true);
  if (len <= 0 || len > 8*1024*1024 || 20+len > blob.size) throw new Error('Invalid VRM JSON chunk.');
  let raw: unknown;
  try { raw=JSON.parse(await blob.slice(20,20+len).text()); } catch { throw new Error('Malformed VRM JSON.'); }
  if (!raw || typeof raw!=='object' || Array.isArray(raw)) throw new Error('Invalid VRM JSON.');
  const asset=raw as {buffers?: Array<{uri?:unknown}>;images?: Array<{uri?:unknown}>};
  for (const items of [asset.buffers,asset.images]) {
    if (items===undefined) continue;
    if (!Array.isArray(items)) throw new Error('Invalid VRM resources.');
    for (const item of items) {
      if (!item || typeof item!=='object') throw new Error('Invalid VRM resource.');
      if (item.uri!==undefined && (typeof item.uri!=='string' || !item.uri.startsWith('data:'))) throw new Error('VRM must embed buffers and textures; external URLs are not allowed.');
    }
  }
}

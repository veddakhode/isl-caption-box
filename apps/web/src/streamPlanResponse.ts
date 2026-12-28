// Live previews last at most 30s at 60 FPS. Bound decoded bytes before
// parsing even when Content-Length is missing, compressed or misleading.
// Oversized clips are explicit captions-only fallback, not partial pose data.
export const STREAM_PLAN_RESPONSE_LIMIT = 8 * 1024 * 1024;

export async function readBoundedStreamPlanResponse(
  response: Response, maxBytes = STREAM_PLAN_RESPONSE_LIMIT,
): Promise<unknown> {
  const length = response.headers.get('Content-Length');
  if (length !== null && Number(length) > maxBytes) {
    await response.body?.cancel().catch(() => {});
    return null;
  }
  if (!response.body) return null;
  const reader = response.body.getReader();
  const decoder = new TextDecoder('utf-8', { fatal: true });
  const parts: string[] = [];
  let size = 0;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      size += value.byteLength;
      if (size > maxBytes) {
        await reader.cancel().catch(() => {});
        return null;
      }
      parts.push(decoder.decode(value, { stream: true }));
    }
    parts.push(decoder.decode());
    return JSON.parse(parts.join(''));
  } catch {
    await reader.cancel().catch(() => {});
    return null;
  } finally {
    reader.releaseLock();
  }
}

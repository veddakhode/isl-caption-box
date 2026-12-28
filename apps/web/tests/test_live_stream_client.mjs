import assert from 'node:assert/strict';
import { chromium } from 'playwright';
import { createServer } from 'vite';

// Local browser regression of the actual hook, with controlled speech and
// transports. The backend itself is separately exercised by Python tests.
const vite = await createServer({
  configFile: false, root: process.cwd(), cacheDir: '.vite-live-test',
  server: { host: '127.0.0.1', port: 0, strictPort: false },
});
await vite.listen();
const port = vite.httpServer.address().port;
const browser = await chromium.launch({
  ...(process.env.CHROMIUM_PATH ? { executablePath: process.env.CHROMIUM_PATH } : {}),
  args: ['--no-sandbox'],
});
try {
  const page = await browser.newPage();
  const pageErrors = [];
  page.on('pageerror', err => pageErrors.push(String(err)));
  await page.addInitScript(() => {
    window.requests = [];
    window.mode = 'normal';
    window.fakePending = '';
    window.releaseFirstReply = null;
    const token = 't'.repeat(43);
    const finalIds = new Set();
    function response(payload) {
      if (payload.reset) {
        window.fakePending = '';
        finalIds.clear();
      } else if (payload.flush || !payload.text) {
        window.fakePending = '';
      } else if (!payload.chunk_id || !finalIds.has(payload.chunk_id)) {
        if (payload.chunk_id) finalIds.add(payload.chunk_id);
        window.fakePending += (window.fakePending ? ' ' : '') + payload.text;
      }
      return {
        session_id: token, flushed: false, emitted: [], pending_text: window.fakePending,
        pending_word_count: window.fakePending.split(' ').filter(Boolean).length,
        deduplicated_words: 0, buffer_age_sec: 0,
      };
    }
    window.fetch = async (url, options) => {
      if (String(url).endsWith('/api/stream-session')) return new Response(JSON.stringify({ session_id: token }), {status: 201});
      if (!String(url).endsWith('/api/stream-chunk')) throw Error('unexpected request');
      const payload = JSON.parse(options.body);
      window.requests.push({ transport: 'http', payload });
      if (window.mode === 'http-busy') {
        window.mode = 'normal';
        return new Response(JSON.stringify({ detail: 'busy' }), { status: 409 });
      }
      return new Response(JSON.stringify(response(payload)), {status: 200});
    };
    class FakeSocket {
      static CONNECTING = 0; static OPEN = 1; static CLOSING = 2; static CLOSED = 3;
      readyState = FakeSocket.CONNECTING;
      constructor() { setTimeout(() => { this.readyState = FakeSocket.OPEN; this.onopen?.(); }, 5); }
      send(raw) {
        const payload = JSON.parse(raw);
        window.requests.push({ transport: 'ws', payload });
        if (window.mode === 'drop') {
          // Server took the mutation, but the acknowledgment was lost.
          response(payload);
          window.mode = 'normal';
          setTimeout(() => {this.readyState = FakeSocket.CLOSED; this.onclose?.();}, 5);
          return;
        }
        const result = response(payload);
        const reply = () => this.onmessage?.({ data: JSON.stringify(result) });
        if (window.requests.length === 1) window.releaseFirstReply = reply;
        else setTimeout(reply, 60);
      }
      close() { this.readyState = FakeSocket.CLOSED; }
    }
    window.WebSocket = FakeSocket;
    class FakeRecognition {
      constructor() { window.recognition = this; }
      start() {}
      stop() {}
    }
    window.SpeechRecognition = FakeRecognition;
    window.finalEvent = (words, resultIndex = 0) => window.recognition.onresult({
      resultIndex, results: words.map(text => ({ isFinal: true, 0: { transcript: text } })),
    });
  });
  await page.goto(`http://127.0.0.1:${port}/tests/live_stream_harness.html`);
  await page.waitForFunction(() => !!window.live);
  await page.evaluate(() => window.live.connect());
  await page.waitForFunction(() => window.live.status === 'live_ws');
  await page.evaluate(() => {
    window.live.startMic();
    window.finalEvent(['Hello', 'Hello']);
    window.finalEvent(['Hello', 'Hello']); // same recognition indices
  });
  // Only the first request is in flight before its acknowledgment.
  await page.waitForFunction(() => !!window.releaseFirstReply);
  await page.waitForTimeout(75);
  assert.equal(await page.evaluate(() => window.requests.length), 1);
  await page.evaluate(() => window.releaseFirstReply());
  await page.waitForFunction(() => window.requests.length >= 2);
  const finals = await page.evaluate(() => window.requests.slice(0,2).map(x=>x.payload));
  assert.deepEqual(finals.map(p=>p.text), ['Hello','Hello']);
  assert.deepEqual(finals.map(p=>p.chunk_kind), ['final','final']);
  assert.notEqual(finals[0].chunk_id, finals[1].chunk_id);
  await page.waitForFunction(() => window.live.pendingText === 'Hello Hello');
  await page.waitForFunction(() => window.requests.some(x => x.payload.text === '' && !x.payload.flush && !x.payload.reset));
  await page.waitForFunction(() => window.live.pendingText === '');
  assert.equal(await page.evaluate(() => window.requests.filter(x=>x.payload.chunk_kind==='final').length),2);
  // Lost WS acknowledgment triggers at most one HTTP retry with identical ID.
  await page.evaluate(() => {window.mode='drop';window.finalEvent(['Hello','Hello','Retry'],2);});
  await page.waitForFunction(() => window.requests.filter(x=>x.payload.text==='Retry').length===2);
  const retry = await page.evaluate(() => window.requests.filter(x=>x.payload.text==='Retry'));
  assert.deepEqual(retry.map(x=>x.transport),['ws','http']);
  assert.deepEqual(retry[0].payload,retry[1].payload);
  await page.waitForFunction(() => window.live.pendingText === 'Retry');
  assert.match(await page.evaluate(() => window.live.error), /prior emitted cue may have been lost/);
  await page.waitForFunction(() => window.live.pendingText === '');
  // Known HTTP conflict is retried once, with no final ID for rolling input.
  await page.evaluate(async () => {window.mode='http-busy'; await window.live.sendChunk('Manual');});
  const manual = await page.evaluate(() => window.requests.filter(x=>x.payload.text==='Manual'));
  assert.equal(manual.length,2);
  assert.equal(manual[0].payload.chunk_kind,'rolling');
  assert.equal(manual[0].payload.chunk_id,undefined);
  assert.deepEqual(manual[0].payload,manual[1].payload);
  // Reset cancels pending tick and clears state; disconnect cancels mic too.
  await page.evaluate(async () => {await window.live.reset(); window.live.disconnect();});
  const count = await page.evaluate(() => window.requests.length);
  await page.waitForTimeout(450);
  assert.equal(await page.evaluate(() => window.requests.length),count);
  assert.equal(await page.evaluate(() => window.live.pendingText),'');
  assert.equal(await page.evaluate(() => window.live.isListening),false);
  assert.deepEqual(pageErrors,[]);
  console.log('Live stream hook browser regression passed: serialized replies, independent mic finals, silence tick, bounded retry, rolling compatibility, reset/disconnect.');
} finally {
  await browser.close();
  await vite.close();
}

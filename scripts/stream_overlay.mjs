#!/usr/bin/env node
/**
 * Level-4 live transparent overlay streaming pipe for isl-caption-box.
 *
 * Drives a persistent headless Chromium instance via Playwright with
 * `omitBackground: true` and streams in-memory PNG frame buffers straight into
 * FFmpeg's `image2pipe` stdin (`pipe:0`) with ZERO intermediate PNG files on disk.
 *
 * Encodes directly to:
 *   - VP9-with-alpha (`.webm`, `libvpx-vp9` + `yuva420p`, low-latency realtime)
 *   - macOS VideoToolbox HEVC-with-alpha (`.mov`, `hevc_videotoolbox` + `hvc1`)
 *   - Stream URL targets (`rtmp://`, `rtmps://`, `srt://`, `udp://`)
 *
 * Usage:
 *   node scripts/stream_overlay.mjs --check
 *   node scripts/stream_overlay.mjs --dry-run --out exports/live_test.webm
 *   node scripts/stream_overlay.mjs --url "http://localhost:5173/?export=1" --out exports/live.webm --duration-sec 10
 */

import { spawn, spawnSync } from 'node:child_process';
import { once } from 'node:events';
import fs from 'node:fs';
import path from 'node:path';
import { parseArgs } from 'node:util';

const HELP_TEXT = `
Usage: node scripts/stream_overlay.mjs [options]

Options:
  --url <url>            App export/live URL (default: http://localhost:5173/?export=1)
  --out <path|url>       Output file (.webm/.mov) or stream URL (default: exports/isl-stream.webm)
  --fps <number>         Frame rate in fps (default: 30)
  --width <int>          Viewport width in pixels (default: 480)
  --height <int>         Viewport height in pixels (default: 540)
  --duration-sec <sec>   Stream capture duration in seconds (default: 5)
  --codec <codec>        Video codec: vp9 | hevc (default: vp9; hevc is macOS-only)
  --check                Preflight check of Node, Playwright, and FFmpeg (libvpx-vp9)
  --dry-run              Print resolved FFmpeg args without launching Playwright
  -h, --help             Show this help message

Examples:
  node scripts/stream_overlay.mjs --check
  node scripts/stream_overlay.mjs --dry-run --out exports/live_test.webm
  node scripts/stream_overlay.mjs --url "http://localhost:5173/?export=1" --out exports/live.webm --fps 30 --duration-sec 10
  node scripts/stream_overlay.mjs --codec hevc --out exports/live.mov --duration-sec 10   # macOS only
`.trim();

const STREAM_URL_RE = /^(rtmps?|srt|udp):\/\//i;
const RTMP_URL_RE = /^rtmps?:\/\//i;

function ffmpegInstallInstructions() {
  return [
    'FFmpeg was not found on PATH. Install it for your platform:',
    '  Windows: winget install Gyan.FFmpeg',
    '  macOS:   brew install ffmpeg',
    '  Linux:   sudo apt install ffmpeg',
  ].join('\n');
}

function playwrightInstallInstructions() {
  return [
    'Playwright is not installed. Set it up with:',
    '  npm install -D playwright && npx playwright install chromium',
  ].join('\n');
}

function checkFfmpeg() {
  const res = spawnSync('ffmpeg', ['-version'], { encoding: 'utf8', shell: false });
  if (res.error || res.status !== 0) {
    return { ok: false, version: null, encoders: null };
  }
  const firstLine = (res.stdout || '').split(/\r?\n/, 1)[0]?.trim() || 'ffmpeg (version unknown)';
  const encRes = spawnSync('ffmpeg', ['-hide_banner', '-encoders'], { encoding: 'utf8', shell: false });
  const encOut = encRes.status === 0 ? (encRes.stdout || '') : '';
  return {
    ok: true,
    version: firstLine,
    encoders: {
      vp9: /\blibvpx-vp9\b/.test(encOut),
      hevcVideotoolbox: /\bhevc_videotoolbox\b/.test(encOut),
    },
  };
}

async function tryImportPlaywright() {
  try {
    const mod = await import('playwright');
    let version = null;
    try {
      const pkgPath = path.resolve('node_modules/playwright/package.json');
      if (fs.existsSync(pkgPath)) {
        version = JSON.parse(fs.readFileSync(pkgPath, 'utf8')).version ?? null;
      }
    } catch {
      // Ignore optional version lookup errors.
    }
    return { ok: true, mod, version };
  } catch {
    return { ok: false, mod: null, version: null };
  }
}

async function runPreflightCheck() {
  const nodeMajor = Number.parseInt(process.versions.node.split('.')[0], 10);
  const nodeOk = Number.isFinite(nodeMajor) && nodeMajor >= 20;
  console.log(`[${nodeOk ? 'OK' : 'WARN'}] Node.js: ${process.version} (${process.platform}/${process.arch})`);

  const pw = await tryImportPlaywright();
  if (pw.ok) {
    const label = pw.version ? `v${pw.version}` : 'resolved';
    console.log(`[OK] Playwright: ${label} (dynamic import succeeded; browser binary not launched in --check)`);
  } else {
    console.log('[MISSING] Playwright');
    console.log(playwrightInstallInstructions());
  }

  const ff = checkFfmpeg();
  if (ff.ok) {
    console.log(`[OK] FFmpeg: ${ff.version}`);
    console.log(`     libvpx-vp9 (WebM alpha): ${ff.encoders.vp9 ? 'available' : 'missing'}`);
    if (process.platform === 'darwin') {
      console.log(`     hevc_videotoolbox (MOV alpha): ${ff.encoders.hevcVideotoolbox ? 'available' : 'missing'}`);
    } else {
      console.log(`     hevc_videotoolbox (MOV alpha): macOS-only (current platform: ${process.platform})`);
    }
  } else {
    console.log('[MISSING] FFmpeg');
    console.log(ffmpegInstallInstructions());
  }

  const readyForWebm = nodeOk && pw.ok && ff.ok && Boolean(ff.encoders?.vp9);
  console.log('');
  if (readyForWebm) {
    console.log('Preflight passed for live transparent WebM (VP9 alpha) streaming.');
    process.exitCode = 0;
  } else {
    console.log('Preflight incomplete: install the missing dependencies above before streaming.');
    process.exitCode = 1;
  }
}

function parsePositiveNumber(raw, flagName) {
  const value = Number(raw);
  if (!Number.isFinite(value) || value <= 0) {
    throw new Error(`Invalid ${flagName} value "${raw}": expected a positive number.`);
  }
  return value;
}

function parsePositiveInt(raw, flagName) {
  const value = Number(raw);
  if (!Number.isInteger(value) || value <= 0) {
    throw new Error(`Invalid ${flagName} value "${raw}": expected a positive integer.`);
  }
  return value;
}

function resolveOutputTarget(outArg) {
  const isStreamUrl = STREAM_URL_RE.test(outArg);
  return {
    isStreamUrl,
    isRtmpUrl: RTMP_URL_RE.test(outArg),
    target: isStreamUrl ? outArg : path.resolve(outArg),
  };
}

function buildFfmpegArgs({ fps, codec, outTarget, isStreamUrl, isRtmpUrl }) {
  // Playwright's in-memory screenshot buffer is PNG (capturing both WebGL and DOM captions
  // with alpha). Pipe directly via image2pipe -> pipe:0 to avoid intermediate PNG files on disk.
  const inputArgs = [
    '-y',
    '-f', 'image2pipe',
    '-c:v', 'png',
    '-framerate', String(fps),
    '-i', 'pipe:0',
  ];

  if (codec === 'hevc') {
    const outputFormatArgs = isRtmpUrl
      ? ['-f', 'flv']
      : isStreamUrl
        ? ['-f', 'mpegts']
        : ['-movflags', '+faststart', '-f', 'mov'];

    return [
      ...inputArgs,
      '-vf', 'premultiply=inplace=1',
      '-c:v', 'hevc_videotoolbox',
      '-allow_sw', '1',
      '-alpha_quality', '0.85',
      '-tag:v', 'hvc1',
      '-pix_fmt', 'yuva420p',
      '-an',
      ...outputFormatArgs,
      outTarget,
    ];
  }

  const outputFormatArgs = isRtmpUrl
    ? ['-f', 'flv']
    : isStreamUrl
      ? ['-f', 'matroska']
      : ['-f', 'webm'];

  return [
    ...inputArgs,
    '-c:v', 'libvpx-vp9',
    '-pix_fmt', 'yuva420p',
    '-auto-alt-ref', '0',
    '-deadline', 'realtime',
    '-cpu-used', '8',
    '-row-mt', '1',
    '-crf', '30',
    '-b:v', '0',
    '-an',
    ...outputFormatArgs,
    outTarget,
  ];
}

function formatShellArg(arg) {
  if (!/[\s"'$`]/.test(arg)) return arg;
  return `"${arg.replace(/"/g, '\\"')}"`;
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function writeFrameWithBackpressure(ffmpegProc, buffer) {
  if (!ffmpegProc.stdin || ffmpegProc.stdin.destroyed || ffmpegProc.exitCode !== null) {
    throw new Error('FFmpeg stdin closed unexpectedly before all frames were written.');
  }
  if (ffmpegProc.stdin.write(buffer)) {
    return;
  }
  await Promise.race([
    once(ffmpegProc.stdin, 'drain'),
    once(ffmpegProc, 'close').then(([code]) => {
      throw new Error(`FFmpeg exited early while draining pipe (exit code ${code ?? 'unknown'}).`);
    }),
  ]);
}

async function main() {
  const { values } = parseArgs({
    options: {
      url: { type: 'string', default: 'http://localhost:5173/?export=1' },
      out: { type: 'string', default: 'exports/isl-stream.webm' },
      fps: { type: 'string', default: '30' },
      width: { type: 'string', default: '480' },
      height: { type: 'string', default: '540' },
      'duration-sec': { type: 'string', default: '5' },
      codec: { type: 'string', default: 'vp9' },
      check: { type: 'boolean', default: false },
      'dry-run': { type: 'boolean', default: false },
      help: { type: 'boolean', short: 'h', default: false },
    },
    strict: true,
    allowPositionals: false,
  });

  if (values.help) {
    console.log(HELP_TEXT);
    return;
  }

  if (values.check) {
    await runPreflightCheck();
    return;
  }

  const codec = values.codec.toLowerCase();
  if (!['vp9', 'hevc'].includes(codec)) {
    throw new Error(`Invalid --codec "${values.codec}": expected "vp9" or "hevc".`);
  }

  const fps = parsePositiveNumber(values.fps, '--fps');
  const width = parsePositiveInt(values.width, '--width');
  const height = parsePositiveInt(values.height, '--height');
  const durationSec = parsePositiveNumber(values['duration-sec'], '--duration-sec');
  const totalFrames = Math.max(1, Math.ceil(durationSec * fps - 1e-9));

  if (width % 2 !== 0 || height % 2 !== 0) {
    console.warn(`[WARN] Odd dimensions (${width}x${height}): yuva420p encoders work best with even width and height.`);
  }

  const { isStreamUrl, isRtmpUrl, target: outTarget } = resolveOutputTarget(values.out);

  if (codec === 'hevc' && process.platform !== 'darwin') {
    const msg =
      `--codec hevc requires macOS VideoToolbox (hevc_videotoolbox), which is macOS-only (current platform: ${process.platform}).\n` +
      'On Windows or Linux, stream VP9-with-alpha via --codec vp9, then encode HEVC-with-alpha on macOS if Safari/iOS support is required.';
    if (values['dry-run']) {
      console.warn(`[WARN] ${msg}`);
    } else {
      throw new Error(msg);
    }
  }

  if (isRtmpUrl && codec === 'vp9') {
    console.warn(
      '[WARN] Legacy RTMP/FLV muxers reject VP9 or drop alpha; use .webm / srt:// (Matroska), FFmpeg Enhanced RTMP, or --codec hevc on macOS for RTMP alpha workflows.',
    );
  }

  const ffmpegArgs = buildFfmpegArgs({ fps, codec, outTarget, isStreamUrl, isRtmpUrl });

  if (values['dry-run']) {
    console.log('Dry run (Playwright not launched; no files written):');
    console.log(`  URL:       ${values.url}`);
    console.log(`  Output:    ${outTarget}`);
    console.log(`  Viewport:  ${width}x${height} @ ${fps} fps (${durationSec}s, ${totalFrames} frames)`);
    console.log(`  Codec:     ${codec}`);
    console.log('  Pipe:      in-memory PNG buffers -> FFmpeg image2pipe (pipe:0), zero temp files');
    console.log(`  FFmpeg:    ffmpeg ${ffmpegArgs.map(formatShellArg).join(' ')}`);
    console.log(`  Args JSON: ${JSON.stringify(ffmpegArgs)}`);
    return;
  }

  const pw = await tryImportPlaywright();
  if (!pw.ok) {
    throw new Error(playwrightInstallInstructions());
  }

  const ff = checkFfmpeg();
  if (!ff.ok) {
    throw new Error(ffmpegInstallInstructions());
  }

  if (codec === 'vp9' && !ff.encoders.vp9) {
    throw new Error('FFmpeg encoder "libvpx-vp9" is not available in this FFmpeg build.');
  }
  if (codec === 'hevc' && !ff.encoders.hevcVideotoolbox) {
    throw new Error('FFmpeg encoder "hevc_videotoolbox" is not available in this FFmpeg build.');
  }

  if (!isStreamUrl) {
    fs.mkdirSync(path.dirname(outTarget), { recursive: true });
  }

  let browser = null;
  let ffmpegProc = null;
  let stopRequested = false;

  const onSignal = (sig) => {
    console.log(`\nReceived ${sig}; stopping stream cleanly...`);
    stopRequested = true;
  };
  process.once('SIGINT', onSignal);
  process.once('SIGTERM', onSignal);

  try {
    console.log(`Launching persistent headless Chromium (${width}x${height}) -> ${values.url}`);
    browser = await pw.mod.chromium.launch({ headless: true });
    const context = await browser.newContext({
      viewport: { width, height },
      deviceScaleFactor: 1,
    });
    const page = await context.newPage();

    await page.goto(values.url, { waitUntil: 'load', timeout: 30_000 });
    const hasExportApi = await page
      .waitForFunction(
        () => Boolean(window.__ISL_EXPORT_API__ && typeof window.__ISL_EXPORT_API__.setTime === 'function'),
        { timeout: 10_000 },
      )
      .then(() => true)
      .catch(() => false);

    if (hasExportApi) {
      await page.evaluate(async () => {
        const api = window.__ISL_EXPORT_API__;
        if (typeof api.ready === 'function') {
          await api.ready();
        } else if (api.ready && typeof api.ready.then === 'function') {
          await api.ready;
        }
        await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
      });
      console.log('Connected to window.__ISL_EXPORT_API__ (deterministic frame stepping).');
    } else {
      console.log('No window.__ISL_EXPORT_API__ detected; capturing live page frames at wall-clock cadence.');
    }

    console.log(`Spawning persistent FFmpeg pipe (${codec}) -> ${outTarget}`);
    ffmpegProc = spawn('ffmpeg', ffmpegArgs, {
      stdio: ['pipe', 'inherit', 'inherit'],
      shell: false,
    });

    const ffmpegExitPromise = new Promise((resolve, reject) => {
      ffmpegProc.once('error', (err) => reject(new Error(`Failed to execute ffmpeg: ${err.message}`)));
      ffmpegProc.once('close', (code) => resolve(code));
    });

    const frameIntervalMs = 1000 / fps;
    const streamStartMs = performance.now();
    let capturedFrames = 0;

    for (let frame = 0; frame < totalFrames && !stopRequested; frame += 1) {
      const t = frame / fps;
      if (hasExportApi) {
        await page.evaluate(async (timeSec) => {
          await window.__ISL_EXPORT_API__.setTime(timeSec);
          await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
        }, t);
      }

      const frameBuffer = await page.screenshot({ omitBackground: true, type: 'png' });
      await writeFrameWithBackpressure(ffmpegProc, frameBuffer);
      capturedFrames += 1;

      if (capturedFrames % Math.max(1, Math.round(fps)) === 0 || capturedFrames === totalFrames) {
        console.log(`  Streamed frame ${capturedFrames}/${totalFrames} (t=${t.toFixed(2)}s)`);
      }

      const targetNextMs = streamStartMs + (frame + 1) * frameIntervalMs;
      const waitMs = targetNextMs - performance.now();
      if (waitMs > 1 && frame + 1 < totalFrames && !stopRequested) {
        await sleep(waitMs);
      }
    }

    if (ffmpegProc.stdin && !ffmpegProc.stdin.destroyed) {
      ffmpegProc.stdin.end();
    }

    const exitCode = await ffmpegExitPromise;
    if (exitCode !== 0) {
      throw new Error(`FFmpeg failed while streaming ${codec} (exit code ${exitCode}).`);
    }

    console.log(`Finished streaming ${capturedFrames} frames to ${outTarget}`);
  } finally {
    process.removeListener('SIGINT', onSignal);
    process.removeListener('SIGTERM', onSignal);
    if (ffmpegProc && ffmpegProc.exitCode === null) {
      if (ffmpegProc.stdin && !ffmpegProc.stdin.destroyed) {
        ffmpegProc.stdin.end();
      }
      ffmpegProc.kill('SIGTERM');
    }
    if (browser) {
      await browser.close().catch(() => {});
    }
  }
}

main().catch((err) => {
  console.error(`Error: ${err instanceof Error ? err.message : String(err)}`);
  process.exit(1);
});

#!/usr/bin/env node
/**
 * Deterministic transparent video overlay exporter for isl-caption-box.
 *
 * Drives `window.__ISL_EXPORT_API__` in headless Chromium via Playwright with
 * `omitBackground: true`, writes lossless PNG frames, and encodes them via
 * FFmpeg to VP9-with-alpha (`.webm`) and/or macOS VideoToolbox HEVC-with-alpha
 * (`.mov`) for Safari/iOS.
 *
 * Usage:
 *   node scripts/export_overlay.mjs --check
 *   node scripts/export_overlay.mjs --url "http://localhost:5173/?export=1" --out exports/isl-overlay.webm
 */

import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { parseArgs } from 'node:util';

const HELP_TEXT = `
Usage: node scripts/export_overlay.mjs [options]

Options:
  --url <url>          App export URL (default: http://localhost:5173/?export=1)
  --out <path>         Output video path (default: exports/isl-overlay.webm)
  --plan <path>        Optional CaptionPlan JSON loaded via window.__ISL_EXPORT_API__.loadPlan(plan)
  --fps <number>       Frame rate in fps (default: 30)
  --width <int>        Viewport width in pixels (default: 480)
  --height <int>       Viewport height in pixels (default: 540)
  --format <fmt>       Output format: webm | mov | both (default: webm)
  --duration <sec>     Optional duration override in seconds
  --crf <int>          VP9 CRF quality 0..63, lower is higher quality (default: 30)
  --frames-dir <dir>   Keep rendered PNG frames in this directory instead of cleaning up temp dir
  --check              Preflight check of Node, Playwright, and FFmpeg without launching browser
  -h, --help           Show this help message

Examples:
  node scripts/export_overlay.mjs --check
  node scripts/export_overlay.mjs --plan demo.plan.json --out exports/demo.webm --fps 30
  node scripts/export_overlay.mjs --format both --out exports/demo.webm   # macOS only for .mov
`.trim();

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
    console.log('Preflight passed for transparent WebM (VP9 alpha) export.');
    process.exitCode = 0;
  } else {
    console.log('Preflight incomplete: install the missing dependencies above before exporting.');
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

function parseCrf(raw) {
  const value = Number(raw);
  if (!Number.isInteger(value) || value < 0 || value > 63) {
    throw new Error(`Invalid --crf value "${raw}": expected an integer between 0 and 63.`);
  }
  return value;
}

function deriveOutputPaths(outArg, format) {
  const resolved = path.resolve(outArg);
  const base = resolved.replace(/\.(webm|mov)$/i, '');
  const webmPath = format === 'webm' || format === 'both' ? `${base}.webm` : null;
  const movPath = format === 'mov' || format === 'both' ? `${base}.mov` : null;
  return { base, webmPath, movPath };
}

function runFfmpegEncode(label, args) {
  console.log(`Encoding ${label} with FFmpeg...`);
  const res = spawnSync('ffmpeg', args, { stdio: 'inherit', shell: false });
  if (res.error) {
    throw new Error(`Failed to execute ffmpeg: ${res.error.message}`);
  }
  if (res.status !== 0) {
    throw new Error(`FFmpeg failed while encoding ${label} (exit code ${res.status}).`);
  }
}

function printHtmlSnippet({ width, height, webmPath, movPath, base }) {
  const movName = path.basename(movPath ?? `${base}.mov`);
  const webmName = path.basename(webmPath ?? `${base}.webm`);
  console.log('');
  console.log('Dual-codec transparent <video> HTML snippet (Safari/iOS uses HEVC first; Chrome/Firefox/Edge use VP9):');
  console.log(
    [
      `<video autoplay loop muted playsinline width="${width}" height="${height}" aria-label="Indian Sign Language caption overlay">`,
      `  <source src="${movName}" type="video/mp4; codecs=hvc1">`,
      `  <source src="${webmName}" type="video/webm">`,
      '</video>',
    ].join('\n'),
  );
}

async function main() {
  const { values } = parseArgs({
    options: {
      url: { type: 'string', default: 'http://localhost:5173/?export=1' },
      out: { type: 'string', default: 'exports/isl-overlay.webm' },
      plan: { type: 'string' },
      fps: { type: 'string', default: '30' },
      width: { type: 'string', default: '480' },
      height: { type: 'string', default: '540' },
      format: { type: 'string', default: 'webm' },
      duration: { type: 'string' },
      crf: { type: 'string', default: '30' },
      'frames-dir': { type: 'string' },
      check: { type: 'boolean', default: false },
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

  const format = values.format.toLowerCase();
  if (!['webm', 'mov', 'both'].includes(format)) {
    throw new Error(`Invalid --format "${values.format}": expected "webm", "mov", or "both".`);
  }

  if ((format === 'mov' || format === 'both') && process.platform !== 'darwin') {
    throw new Error(
      `--format ${format} requires macOS VideoToolbox (hevc_videotoolbox), which is macOS-only (current platform: ${process.platform}).\n` +
        'On Windows or Linux, export VP9-with-alpha via --format webm, then encode HEVC-with-alpha on macOS if Safari/iOS support is required.',
    );
  }

  const fps = parsePositiveNumber(values.fps, '--fps');
  const width = parsePositiveInt(values.width, '--width');
  const height = parsePositiveInt(values.height, '--height');
  const crf = parseCrf(values.crf);
  const durationOverride = values.duration !== undefined ? parsePositiveNumber(values.duration, '--duration') : null;

  if (width % 2 !== 0 || height % 2 !== 0) {
    console.warn(`[WARN] Odd dimensions (${width}x${height}): yuva420p encoders work best with even width and height.`);
  }

  let planData = null;
  if (values.plan) {
    const planPath = path.resolve(values.plan);
    if (!fs.existsSync(planPath)) {
      throw new Error(`Plan file not found: ${planPath}`);
    }
    planData = JSON.parse(fs.readFileSync(planPath, 'utf8'));
  }

  const pw = await tryImportPlaywright();
  if (!pw.ok) {
    throw new Error(playwrightInstallInstructions());
  }

  const ff = checkFfmpeg();
  if (!ff.ok) {
    throw new Error(ffmpegInstallInstructions());
  }

  const { base, webmPath, movPath } = deriveOutputPaths(values.out, format);
  fs.mkdirSync(path.dirname(base), { recursive: true });

  const keepFrames = Boolean(values['frames-dir']);
  const framesDir = keepFrames
    ? path.resolve(values['frames-dir'])
    : fs.mkdtempSync(path.join(os.tmpdir(), 'isl-overlay-'));
  fs.mkdirSync(framesDir, { recursive: true });

  let browser = null;
  try {
    console.log(`Launching headless Chromium (${width}x${height}) -> ${values.url}`);
    browser = await pw.mod.chromium.launch({ headless: true, executablePath: process.env.ISL_CHROMIUM_PATH || undefined, args: process.env.ISL_CHROMIUM_PATH ? ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] : undefined });
    const context = await browser.newContext({
      viewport: { width, height },
      deviceScaleFactor: 1,
    });
    const page = await context.newPage();

    await page.goto(values.url, { waitUntil: 'load', timeout: 30_000 });
    await page.waitForFunction(
      () => Boolean(window.__ISL_EXPORT_API__ && typeof window.__ISL_EXPORT_API__.setTime === 'function'),
      undefined, { timeout: 30_000 },
    );

    if (planData !== null) {
      await page.evaluate(async (plan) => {
        const api = window.__ISL_EXPORT_API__;
        if (typeof api.loadPlan !== 'function') {
          throw new Error('window.__ISL_EXPORT_API__.loadPlan is not a function.');
        }
        await api.loadPlan(plan);
      }, planData);
    }

    await page.waitForFunction(() => {
      const api = window.__ISL_EXPORT_API__;
      const state = api?.getState?.();
      return Boolean(state && (state.avatarError || state.renderError || (api.ready === true && state.ready)));
    }, undefined, { timeout: 45_000 });
    const initialState = await page.evaluate(() => window.__ISL_EXPORT_API__.getState());
    if (!initialState.ready || initialState.avatarError || initialState.renderError) {
      throw new Error(`Cannot capture selected avatar: ${initialState.avatarError || initialState.renderError || 'not ready'}`);
    }
    await page.evaluate(() => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve))));

    const detectedDuration = await page.evaluate(() => {
      const api = window.__ISL_EXPORT_API__;
      if (typeof api.getDuration === 'function') return api.getDuration();
      if (typeof api.duration === 'number') return api.duration;
      return null;
    });

    const duration =
      durationOverride ??
      (Number.isFinite(detectedDuration) && detectedDuration > 0 ? detectedDuration : null) ??
      (Number.isFinite(planData?.duration_sec) && planData.duration_sec > 0 ? planData.duration_sec : null);

    if (duration === null) {
      throw new Error(
        'Could not determine export duration from window.__ISL_EXPORT_API__.getDuration() or --plan duration_sec. Pass --duration <seconds>.',
      );
    }

    const totalFrames = Math.max(1, Math.ceil(duration * fps - 1e-9));
    console.log(`Rendering ${totalFrames} transparent PNG frames (${duration.toFixed(2)}s @ ${fps} fps) to ${framesDir}`);

    for (let frame = 0; frame < totalFrames; frame += 1) {
      const t = frame / fps;
      await page.evaluate(async (timeSec) => {
        const api = window.__ISL_EXPORT_API__;
        await api.setTime(timeSec);
        await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
        const state = api.getState();
        if (!api.ready || !state.ready || state.avatarError || state.renderError) throw new Error('Capture stopped: selected avatar is no longer ready.');
      }, t);

      const framePath = path.join(framesDir, `frame_${String(frame).padStart(5, '0')}.png`);
      await page.screenshot({ path: framePath, omitBackground: true, type: 'png' });

      if ((frame + 1) % Math.max(1, Math.round(fps)) === 0 || frame + 1 === totalFrames) {
        console.log(`  Frame ${frame + 1}/${totalFrames} (t=${t.toFixed(2)}s)`);
      }
    }

    await browser.close();
    browser = null;

    const framePattern = path.join(framesDir, 'frame_%05d.png');

    if (webmPath) {
      runFfmpegEncode('WebM (VP9 alpha)', [
        '-y',
        '-framerate',
        String(fps),
        '-i',
        framePattern,
        '-c:v',
        'libvpx-vp9',
        '-pix_fmt',
        'yuva420p',
        '-auto-alt-ref',
        '0',
        '-crf',
        String(crf),
        '-b:v',
        '0',
        '-row-mt',
        '1',
        webmPath,
      ]);
      console.log(`Saved WebM overlay: ${webmPath}`);
    }

    if (movPath) {
      runFfmpegEncode('MOV (HEVC VideoToolbox alpha)', [
        '-y',
        '-framerate',
        String(fps),
        '-i',
        framePattern,
        '-vf',
        'premultiply=inplace=1',
        '-c:v',
        'hevc_videotoolbox',
        '-allow_sw',
        '1',
        '-alpha_quality',
        '0.85',
        '-tag:v',
        'hvc1',
        '-pix_fmt',
        'yuva420p',
        '-an',
        '-movflags',
        '+faststart',
        movPath,
      ]);
      console.log(`Saved MOV overlay: ${movPath}`);
    }

    printHtmlSnippet({ width, height, webmPath, movPath, base });
  } finally {
    if (browser) {
      await browser.close().catch(() => {});
    }
    if (!keepFrames) {
      fs.rmSync(framesDir, { recursive: true, force: true });
    } else {
      console.log(`Kept rendered PNG frames in: ${framesDir}`);
    }
  }
}

main().catch((err) => {
  console.error(`Error: ${err instanceof Error ? err.message : String(err)}`);
  process.exit(1);
});

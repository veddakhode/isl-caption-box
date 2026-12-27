#!/usr/bin/env node
/**
 * Zero-dependency repository verifier for isl-caption-box (Node 24+).
 *
 * Checks core documentation/license boundaries, data/lexicon/*.json schema and
 * commercial-safety guards, scripts/*.mjs syntax, deploy/ & CI config presence,
 * and optional modules (extensions/chrome/, ml/, tools/blender_vrm/) when present.
 *
 * Exits 0 if no checks failed, or 1 if any check failed.
 */

import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..');

const FORBIDDEN_LICENSE_RE =
  /(?:non[\s_-]*commercial|cc[\s_-]*by[\s_-]*nc|\bby[\s_-]*nc\b|\bnc[\s_-]*(?:nd|sa)\b|\bgpl(?:[\s_-]*v?[0-9.]*)?\b|\bagpl\b|\blgpl\b|research[\s_-]*only|academic[\s_-]*only)/i;
const HF_SECRET_RE = /\bhf_[A-Za-z0-9]{20,}\b/;

const results = [];

function record(status, name, detail = '') {
  results.push({ status, name, detail });
  const suffix = detail ? ` — ${detail}` : '';
  console.log(`[${status}] ${name}${suffix}`);
}

const pass = (name, detail = '') => record('PASS', name, detail);
const skip = (name, detail = '') => record('SKIP', name, detail);
const fail = (name, detail = '') => record('FAIL', name, detail);

function rel(filePath) {
  return path.relative(REPO_ROOT, filePath).split(path.sep).join('/');
}

function isPlainObject(value) {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function listFilesRecursive(dirPath) {
  const out = [];
  const stack = [dirPath];
  while (stack.length > 0) {
    const current = stack.pop();
    for (const entry of fs.readdirSync(current, { withFileTypes: true })) {
      if (entry.name === 'node_modules' || entry.name === '__pycache__' || entry.name === '.git') {
        continue;
      }
      const fullPath = path.join(current, entry.name);
      if (entry.isDirectory()) {
        stack.push(fullPath);
      } else if (entry.isFile()) {
        out.push(fullPath);
      }
    }
  }
  return out.sort();
}

function findPython3() {
  const candidates =
    process.platform === 'win32'
      ? [
          ['py', ['-3']],
          ['python3', []],
          ['python', []],
        ]
      : [
          ['python3', []],
          ['python', []],
        ];
  for (const [cmd, baseArgs] of candidates) {
    const res = spawnSync(cmd, [...baseArgs, '--version'], {
      encoding: 'utf8',
      shell: false,
      windowsHide: true,
    });
    const combined = `${res.stdout || ''}${res.stderr || ''}`;
    if (!res.error && res.status === 0 && /Python\s+3\.\d+/i.test(combined)) {
      return { cmd, baseArgs, version: combined.trim() };
    }
  }
  return null;
}

function checkNodeSyntax(filePath, label = rel(filePath)) {
  const res = spawnSync(process.execPath, ['--check', filePath], {
    encoding: 'utf8',
    shell: false,
    windowsHide: true,
  });
  if (res.error || res.status !== 0) {
    const errText = (res.stderr || res.stdout || res.error?.message || 'syntax error').trim();
    fail(label, errText.split(/\r?\n/, 1)[0]);
    return false;
  }
  pass(label, 'node --check ok');
  return true;
}

function checkPythonSyntax(pythonInfo, filePath, label = rel(filePath)) {
  if (!pythonInfo) {
    skip(label, 'Python 3 not available on PATH for py_compile');
    return true;
  }
  const res = spawnSync(pythonInfo.cmd, [...pythonInfo.baseArgs, '-m', 'py_compile', filePath], {
    encoding: 'utf8',
    shell: false,
    windowsHide: true,
  });
  if (res.error || res.status !== 0) {
    const errText = (res.stderr || res.stdout || res.error?.message || 'py_compile failed').trim();
    fail(label, errText.split(/\r?\n/, 1)[0]);
    return false;
  }
  pass(label, 'py_compile ok');
  return true;
}

function readJsonObject(filePath) {
  const raw = fs.readFileSync(filePath, 'utf8');
  const parsed = JSON.parse(raw);
  if (!isPlainObject(parsed)) {
    throw new Error('root JSON value must be an object');
  }
  return parsed;
}

function checkLicenseEntry(errors, label, item, fallbackLicense = '') {
  const license = String(item.license ?? fallbackLicense ?? '').trim();
  const commercialFlag =
    Object.prototype.hasOwnProperty.call(item, 'commercial_safe')
      ? item.commercial_safe
      : item.commercial_ok;
  if (commercialFlag === true && FORBIDDEN_LICENSE_RE.test(license)) {
    errors.push(`${label}: restricted license "${license}" cannot be marked commercial_safe: true`);
  }
}

function verifyCoreDocs() {
  const licensePath = path.join(REPO_ROOT, 'LICENSE');
  if (!fs.existsSync(licensePath)) {
    fail('LICENSE', 'missing root LICENSE');
  } else {
    const text = fs.readFileSync(licensePath, 'utf8');
    if (text.includes('MIT License') && text.includes('Permission is hereby granted, free of charge')) {
      pass('LICENSE', 'MIT license verified');
    } else {
      fail('LICENSE', 'does not match expected MIT License text');
    }
  }

  const designPath = path.join(REPO_ROOT, 'docs', 'DESIGN.md');
  if (!fs.existsSync(designPath)) {
    fail('docs/DESIGN.md', 'missing design specification');
  } else {
    const text = fs.readFileSync(designPath, 'utf8').trim();
    if (text.length === 0) {
      fail('docs/DESIGN.md', 'file is empty');
    } else if (!text.includes('CaptionPlan')) {
      fail('docs/DESIGN.md', 'missing CaptionPlan schema reference');
    } else {
      pass('docs/DESIGN.md', `${text.length} chars`);
    }
  }

  const licensesDocPath = path.join(REPO_ROOT, 'docs', 'LICENSES_AND_DATA.md');
  if (!fs.existsSync(licensesDocPath)) {
    fail('docs/LICENSES_AND_DATA.md', 'missing licenses/data doc');
  } else {
    const text = fs.readFileSync(licensesDocPath, 'utf8').trim();
    if (text.length === 0) {
      fail('docs/LICENSES_AND_DATA.md', 'file is empty');
    } else if (!text.includes('CC BY 4.0') || !text.includes('MIT')) {
      fail('docs/LICENSES_AND_DATA.md', 'missing MIT / CC BY 4.0 policy content');
    } else {
      pass('docs/LICENSES_AND_DATA.md', `${text.length} chars`);
    }
  }
}

function verifyLexiconJson() {
  const lexDir = path.join(REPO_ROOT, 'data', 'lexicon');
  if (!fs.existsSync(lexDir)) {
    skip('data/lexicon/', 'directory not present');
    return;
  }
  const files = fs
    .readdirSync(lexDir)
    .filter((name) => name.endsWith('.json'))
    .sort()
    .map((name) => path.join(lexDir, name));

  if (files.length === 0) {
    fail('data/lexicon/*.json', 'no JSON files found in data/lexicon/');
    return;
  }

  for (const filePath of files) {
    const label = rel(filePath);
    try {
      const data = readJsonObject(filePath);
      const errors = [];

      if (
        Object.prototype.hasOwnProperty.call(data, 'schema_version') &&
        !/^\d+\.\d+\.\d+/.test(String(data.schema_version))
      ) {
        errors.push(`invalid schema_version "${data.schema_version}"`);
      }

      const topLicense = typeof data.license === 'string' ? data.license : '';
      checkLicenseEntry(errors, 'top-level', data);

      if (data.datasets !== undefined) {
        if (!isPlainObject(data.datasets)) {
          errors.push('datasets must be an object');
        } else {
          for (const [name, ds] of Object.entries(data.datasets)) {
            if (!isPlainObject(ds)) {
              errors.push(`datasets.${name} must be an object`);
              continue;
            }
            checkLicenseEntry(errors, `datasets.${name}`, ds, topLicense);
          }
        }
      }

      let entryCount = 0;
      if (data.entries !== undefined) {
        if (Array.isArray(data.entries)) {
          entryCount = data.entries.length;
          data.entries.forEach((entry, idx) => {
            if (!isPlainObject(entry)) {
              errors.push(`entries[${idx}] must be an object`);
              return;
            }
            if (!String(entry.gloss ?? '').trim()) {
              errors.push(`entries[${idx}] missing non-empty gloss`);
            }
            checkLicenseEntry(errors, `entries[${idx}]:${entry.gloss ?? ''}`, entry, topLicense);
          });
        } else if (isPlainObject(data.entries)) {
          const kv = Object.entries(data.entries);
          entryCount = kv.length;
          for (const [gloss, entry] of kv) {
            if (!String(gloss).trim()) {
              errors.push('entries contains empty gloss key');
            }
            if (!isPlainObject(entry)) {
              errors.push(`entries.${gloss} must be an object`);
              continue;
            }
            checkLicenseEntry(errors, `entries.${gloss}`, entry, topLicense);
          }
        } else {
          errors.push('entries must be an array or object');
        }
      }

      if (errors.length > 0) {
        fail(label, errors.join('; '));
      } else {
        pass(label, `valid schema & license guard (${entryCount} entries)`);
      }
    } catch (err) {
      fail(label, err instanceof Error ? err.message : String(err));
    }
  }
}

function verifySamplePlans() {
  const dataDir = path.join(REPO_ROOT, 'data');
  if (!fs.existsSync(dataDir)) {
    skip('data/*.json', 'directory not present');
    return;
  }
  const files = fs
    .readdirSync(dataDir, { withFileTypes: true })
    .filter((entry) => entry.isFile() && entry.name.endsWith('.json'))
    .map((entry) => path.join(dataDir, entry.name))
    .sort();

  if (files.length === 0) {
    skip('data/*.json', 'no top-level sample plan JSON files');
    return;
  }

  for (const filePath of files) {
    const label = rel(filePath);
    try {
      const data = readJsonObject(filePath);
      const version = String(data.version ?? data.schema_version ?? '');
      if (version && !/^\d+\.\d+\.\d+/.test(version)) {
        fail(label, `invalid plan version "${version}"`);
      } else {
        pass(label, `valid JSON${version ? ` (v${version})` : ''}`);
      }
    } catch (err) {
      fail(label, err instanceof Error ? err.message : String(err));
    }
  }
}

function verifyScripts(pythonInfo) {
  const scriptsDir = path.join(REPO_ROOT, 'scripts');
  if (!fs.existsSync(scriptsDir)) {
    skip('scripts/', 'directory not present');
    return;
  }
  const files = fs
    .readdirSync(scriptsDir, { withFileTypes: true })
    .filter((entry) => entry.isFile())
    .map((entry) => path.join(scriptsDir, entry.name))
    .sort();

  const mjsFiles = files.filter((f) => f.endsWith('.mjs'));
  if (mjsFiles.length === 0) {
    skip('scripts/*.mjs', 'none present');
  } else {
    for (const filePath of mjsFiles) {
      checkNodeSyntax(filePath);
    }
  }

  const pyFiles = files.filter((f) => f.endsWith('.py'));
  if (pyFiles.length === 0) {
    skip('scripts/*.py', 'none present');
  } else {
    for (const filePath of pyFiles) {
      checkPythonSyntax(pythonInfo, filePath);
    }
  }
}

function verifyChromeExtension() {
  const extDir = path.join(REPO_ROOT, 'extensions', 'chrome');
  if (!fs.existsSync(extDir)) {
    skip('extensions/chrome/', 'optional module not present');
    return;
  }

  const manifestPath = path.join(extDir, 'manifest.json');
  if (!fs.existsSync(manifestPath)) {
    fail('extensions/chrome/manifest.json', 'missing manifest.json');
  } else {
    try {
      const manifest = readJsonObject(manifestPath);
      const missing = ['manifest_version', 'name', 'version'].filter(
        (key) => manifest[key] === undefined || manifest[key] === ''
      );
      if (missing.length > 0) {
        fail('extensions/chrome/manifest.json', `missing keys: ${missing.join(', ')}`);
      } else {
        pass('extensions/chrome/manifest.json', `MV${manifest.manifest_version} (${manifest.version})`);
      }
    } catch (err) {
      fail('extensions/chrome/manifest.json', err instanceof Error ? err.message : String(err));
    }
  }

  const jsFiles = listFilesRecursive(extDir).filter((f) => f.endsWith('.js') || f.endsWith('.mjs'));
  if (jsFiles.length === 0) {
    skip('extensions/chrome/*.js', 'no JS/MJS files found');
  } else {
    for (const filePath of jsFiles) {
      checkNodeSyntax(filePath);
    }
  }
}

function verifyOptionalCodeDir(relativeDir, pythonInfo) {
  const dirPath = path.join(REPO_ROOT, ...relativeDir.split('/'));
  if (!fs.existsSync(dirPath)) {
    skip(`${relativeDir}/`, 'optional module not present');
    return;
  }

  const files = listFilesRecursive(dirPath);
  const relevant = files.filter((f) => /\.(py|js|mjs|json)$/.test(f));
  if (relevant.length === 0) {
    skip(`${relativeDir}/`, 'no verifiable .py/.js/.mjs/.json files found');
    return;
  }

  for (const filePath of relevant) {
    if (filePath.endsWith('.py')) {
      checkPythonSyntax(pythonInfo, filePath);
    } else if (filePath.endsWith('.js') || filePath.endsWith('.mjs')) {
      checkNodeSyntax(filePath);
    } else if (filePath.endsWith('.json')) {
      try {
        JSON.parse(fs.readFileSync(filePath, 'utf8'));
        pass(rel(filePath), 'valid JSON');
      } catch (err) {
        fail(rel(filePath), err instanceof Error ? err.message : String(err));
      }
    }
  }
}

function verifyCiAndDeploy() {
  const requiredFiles = [
    '.github/workflows/ci.yml',
    'deploy/Dockerfile.pipeline',
    'deploy/Dockerfile.web',
    'deploy/nginx.conf',
    'deploy/docker-compose.yml',
    'deploy/README.md',
  ];

  for (const item of requiredFiles) {
    const filePath = path.join(REPO_ROOT, ...item.split('/'));
    if (!fs.existsSync(filePath)) {
      fail(item, 'missing file');
      continue;
    }
    const content = fs.readFileSync(filePath, 'utf8');
    if (content.trim().length === 0) {
      fail(item, 'file is empty');
    } else if (HF_SECRET_RE.test(content)) {
      fail(item, 'potential hardcoded Hugging Face token detected');
    } else {
      pass(item, 'present & no hardcoded HF token');
    }
  }
}

console.log(`Verifying repository: ${REPO_ROOT}`);
const pythonInfo = findPython3();
if (pythonInfo) {
  console.log(`Python syntax check tool: ${pythonInfo.version}`);
} else {
  console.log('Python syntax check tool: unavailable (py_compile checks will be skipped)');
}
console.log('');

verifyCoreDocs();
verifyLexiconJson();
verifySamplePlans();
verifyScripts(pythonInfo);
verifyChromeExtension();
verifyOptionalCodeDir('ml', pythonInfo);
verifyOptionalCodeDir('tools/blender_vrm', pythonInfo);
verifyCiAndDeploy();

const passed = results.filter((r) => r.status === 'PASS').length;
const skipped = results.filter((r) => r.status === 'SKIP').length;
const failed = results.filter((r) => r.status === 'FAIL').length;

console.log('');
console.log(`Summary: ${passed} passed, ${skipped} skipped, ${failed} failed`);
process.exit(failed > 0 ? 1 : 0);

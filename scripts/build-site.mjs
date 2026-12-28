// Assemble the deployable site in dist/: static files, vendored ONNX runtime, model files and manifest.
import { cpSync, existsSync, mkdirSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = resolve(fileURLToPath(new URL('..', import.meta.url)));
const dist = join(root, 'dist');
const modelsSrc = join(root, 'build', 'models');
const ortSrc = join(root, 'node_modules', 'onnxruntime-web', 'dist');
const ortFiles = ['ort.wasm.min.mjs', 'ort-wasm-simd-threaded.mjs', 'ort-wasm-simd-threaded.wasm'];
const requireModels = process.argv.includes('--require-models');

rmSync(dist, { recursive: true, force: true });
cpSync(join(root, 'site'), dist, { recursive: true });

mkdirSync(join(dist, 'vendor', 'ort'), { recursive: true });
for (const f of ortFiles) {
  if (!existsSync(join(ortSrc, f))) throw new Error(`Missing ${f}: run "npm install" first`);
  cpSync(join(ortSrc, f), join(dist, 'vendor', 'ort', f));
}

if (existsSync(join(modelsSrc, 'manifest.json'))) {
  mkdirSync(join(dist, 'models'), { recursive: true });
  const manifest = JSON.parse(readFileSync(join(modelsSrc, 'manifest.json'), 'utf8'));
  cpSync(join(modelsSrc, 'manifest.json'), join(dist, 'models', 'manifest.json'));
  for (const m of Object.values(manifest.models)) cpSync(join(modelsSrc, m.file), join(dist, 'models', m.file));
} else if (requireModels) {
  throw new Error('build/models/manifest.json is missing: run "npm run models" first');
} else {
  console.warn('Warning: no models found in build/models; the site will show a "models unavailable" message.');
}

// GitHub Pages: serve files as-is.
writeFileSync(join(dist, '.nojekyll'), '');

const size = (p) => (existsSync(p) ? (statSync(p).size / 1048576).toFixed(1) : '0');
console.log(`dist ready. ort wasm ${size(join(dist, 'vendor', 'ort', 'ort-wasm-simd-threaded.wasm'))} MB`);

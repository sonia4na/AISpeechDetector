// Tiny static dev server: serves site/ and mounts the vendored ONNX runtime and the generated models,
// i.e. the same URL layout that scripts/build-site.mjs produces in dist/.
//   node scripts/dev-server.mjs                      develop against site/
//   node scripts/dev-server.mjs --dist [--base=/AISpeechDetector/]   preview the built dist/ under a sub-path like GitHub Pages
import { createServer } from 'node:http';
import { createReadStream, existsSync, statSync } from 'node:fs';
import { extname, join, normalize, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = resolve(fileURLToPath(new URL('..', import.meta.url)));
const useDist = process.argv.includes('--dist');
const base = (process.argv.find((a) => a.startsWith('--base='))?.slice(7) ?? '/').replace(/\/?$/, '/');
const mounts = useDist
  ? [['/', join(root, 'dist')]]
  : [
      ['/vendor/ort/', join(root, 'node_modules', 'onnxruntime-web', 'dist')],
      ['/models/', join(root, 'build', 'models')],
      ['/', join(root, 'site')],
    ];
const types = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.wasm': 'application/wasm',
  '.onnx': 'application/octet-stream',
  '.flac': 'audio/flac',
  '.wav': 'audio/wav',
  '.mp3': 'audio/mpeg',
};

function resolvePath(urlPath) {
  for (const [prefix, dir] of mounts) {
    if (!urlPath.startsWith(prefix)) continue;
    const file = normalize(join(dir, urlPath.slice(prefix.length) || 'index.html'));
    if (!file.startsWith(dir + sep) && file !== dir) return null;
    if (existsSync(file) && statSync(file).isFile()) return file;
    if (prefix !== '/') continue;
  }
  return null;
}

const port = Number(process.env.PORT) || 5173;
createServer((req, res) => {
  const url = new URL(req.url, 'http://localhost');
  let pathname = decodeURIComponent(url.pathname);
  if (base !== '/') {
    if (!pathname.startsWith(base)) {
      res.writeHead(404, { 'Content-Type': 'text/plain' }).end(`Not found (this server is mounted at ${base})`);
      return;
    }
    pathname = '/' + pathname.slice(base.length);
  }
  if (pathname.endsWith('/')) pathname += 'index.html';
  const file = resolvePath(pathname);
  if (!file) {
    res.writeHead(404, { 'Content-Type': 'text/plain' }).end('Not found');
    return;
  }
  res.writeHead(200, {
    'Content-Type': types[extname(file)] || 'application/octet-stream',
    'Content-Length': statSync(file).size,
    'Cache-Control': 'no-store',
  });
  createReadStream(file).pipe(res);
}).listen(port, () => console.log(`Dev server: http://localhost:${port}${base}`));

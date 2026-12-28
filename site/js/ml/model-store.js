const CACHE_NAME = 'asd-models-v1';

const hex = (buf) => Array.from(new Uint8Array(buf), (b) => b.toString(16).padStart(2, '0')).join('');

export function modelUrl(entry, baseUrl) {
  return `${new URL(entry.file, baseUrl).href}?v=${entry.sha256.slice(0, 12)}`;
}

async function openCache() {
  try {
    return typeof caches !== 'undefined' ? await caches.open(CACHE_NAME) : null;
  } catch {
    return null;
  }
}

export async function isCached(entry, baseUrl) {
  const cache = await openCache();
  return !!cache && !!(await cache.match(modelUrl(entry, baseUrl)));
}

/**
 * Fetch a model (Cache Storage first), verify its SHA-256 and return the bytes.
 * onProgress(loadedBytes, totalBytes, fromCache)
 */
export async function loadModel(entry, baseUrl, onProgress = () => {}) {
  const url = modelUrl(entry, baseUrl);
  const cache = await openCache();
  const hit = cache && (await cache.match(url));
  if (hit) {
    const bytes = new Uint8Array(await hit.arrayBuffer());
    if (bytes.length === entry.bytes) {
      onProgress(bytes.length, bytes.length, true);
      return bytes;
    }
    await cache.delete(url);
  }

  const total = entry.bytes;
  const bytes = new Uint8Array(total);
  let loaded = 0;
  // Large models are published as several parts (each well under 100 MB) and reassembled here.
  const parts = entry.parts ?? [{ file: entry.file, bytes: entry.bytes }];
  for (const part of parts) {
    const partUrl = `${new URL(part.file, baseUrl).href}?v=${entry.sha256.slice(0, 12)}`;
    const res = await fetch(partUrl);
    if (!res.ok) throw new Error(`Could not download ${part.file} (HTTP ${res.status})`);
    const reader = res.body.getReader();
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (loaded + value.length > total) throw new Error(`${entry.file} is larger than expected`);
      bytes.set(value, loaded);
      loaded += value.length;
      onProgress(loaded, total, false);
    }
  }
  if (loaded !== total) throw new Error(`${entry.file} download was incomplete (${loaded} of ${total} bytes)`);
  const digest = hex(await crypto.subtle.digest('SHA-256', bytes));
  if (digest !== entry.sha256) throw new Error(`${entry.file} failed its integrity check`);

  if (cache) {
    try {
      await cache.put(url, new Response(bytes.slice(), { headers: { 'Content-Type': 'application/octet-stream' } }));
      for (const req of await cache.keys()) {
        if (req.url.startsWith(url.split('?')[0]) && req.url !== url) await cache.delete(req);
      }
    } catch {
      // Storage quota exceeded: continue without persisting.
    }
  }
  return bytes;
}

export async function clearModelCache() {
  return typeof caches !== 'undefined' ? caches.delete(CACHE_NAME) : false;
}

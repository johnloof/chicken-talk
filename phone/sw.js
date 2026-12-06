// Service worker: keeps every file of the app on the phone so it works offline.
// Paths are relative to this file, so the app works under a GitHub Pages subpath
// (e.g. https://user.github.io/chicken-talk/). Bump VERSION whenever files change.

const VERSION = 'chicken-3';
const CACHE = `chicken-talk-${VERSION}`;

const CORE = [
  './',
  'index.html',
  'style.css',
  'manifest.webmanifest',
  'icons/apple-touch-icon.png',
  'icons/icon-192.png',
  'icons/icon-512.png',
  'icons/icon-maskable-512.png',
  'js/app.js',
  'js/engine.js',
  'js/synth.js',
  'js/interpret.js',
  'js/conversation.js',
  'js/capture-worklet.js',
  'js/dsp.js',
  'js/detector.js',
  'js/features.js',
  'js/model.js',
  'js/calltype.js',
  'assets/params.json',
  'assets/model.json',
  'assets/phrases.json',
  'assets/clips.json',
  'assets/ATTRIBUTION.txt',
];

const url = (path) => new URL(path, self.registration.scope).href;

async function fetchFresh(path) {
  const res = await fetch(new Request(url(path), { cache: 'reload' }));
  if (!res.ok) throw new Error(`${path}: ${res.status}`);
  return res;
}

self.addEventListener('install', (event) => {
  event.waitUntil((async () => {
    const cache = await caches.open(CACHE);
    // Every clip listed in clips.json, plus the core files.
    const clipsRes = await fetchFresh('assets/clips.json');
    const clips = await clipsRes.clone().json();
    const files = [...CORE, ...(clips.clips || []).map((c) => `assets/${c.file}`)];
    await cache.put(url('assets/clips.json'), clipsRes);
    let i = 0;
    const worker = async () => {
      while (i < files.length) {
        const path = files[i++];
        if (path === 'assets/clips.json') continue;
        await cache.put(url(path), await fetchFresh(path));
      }
    };
    await Promise.all(Array.from({ length: 6 }, worker)); // any failure aborts the install
    await self.skipWaiting();
  })());
});

self.addEventListener('activate', (event) => {
  event.waitUntil((async () => {
    for (const key of await caches.keys()) {
      if (key.startsWith('chicken-talk-') && key !== CACHE) await caches.delete(key);
    }
    await self.clients.claim();
  })());
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET' || new URL(req.url).origin !== self.location.origin) return;
  event.respondWith((async () => {
    const cache = await caches.open(CACHE);
    // Cache first. Pages are matched without their query (?demo=... test links).
    const hit = await cache.match(req, { ignoreSearch: req.mode === 'navigate' });
    if (hit) return hit;
    try {
      const res = await fetch(req);
      if (res.ok && new URL(req.url).href.startsWith(self.registration.scope)) cache.put(req, res.clone());
      return res;
    } catch (e) {
      if (req.mode === 'navigate') {
        const page = await cache.match(url('index.html'));
        if (page) return page;
      }
      throw e;
    }
  })());
});

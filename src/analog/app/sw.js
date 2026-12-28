// 차트 전망 앱: 항상 새 내용을 먼저 받고, 인터넷이 안 될 때만 저장해 둔 것을 보여 준다.
const C = 'chart-outlook-v1';
self.addEventListener('install', e => self.skipWaiting());
self.addEventListener('activate', e => e.waitUntil(self.clients.claim()));
self.addEventListener('fetch', e => {
  const q = e.request;
  if (q.method !== 'GET' || new URL(q.url).origin !== location.origin) return;
  e.respondWith(fetch(q, {cache: 'no-cache'}).then(r => {
    if (r.ok) { const k = r.clone(); caches.open(C).then(c => c.put(q, k)); }
    return r;
  }).catch(() => caches.match(q, {ignoreSearch: true}).then(r => r || Response.error())));
});

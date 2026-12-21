/* Sends this page's /api, /outputs and /review requests to the render server (a different host) and adds the login token.
   Registered as /sw.js?base=https://your-gpu-server . Only active when the page is hosted apart from the backend. */
const BASE = (new URL(self.location.href).searchParams.get('base') || '').replace(/\/$/, '');
let TOKEN = null;
async function token() {
  if (TOKEN !== null) return TOKEN;
  try { const r = await (await caches.open('facade-cfg')).match('token'); TOKEN = r ? await r.text() : ''; } catch (e) { TOKEN = ''; }
  return TOKEN;
}
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', e => e.waitUntil(self.clients.claim()));
self.addEventListener('message', e => {
  if (e.data && e.data.type === 'token') {
    TOKEN = e.data.token || '';
    e.waitUntil((async () => {
      await (await caches.open('facade-cfg')).put('token', new Response(TOKEN));
      if (e.source) e.source.postMessage({ type: 'token-saved' });
    })());
  }
});
self.addEventListener('fetch', e => {
  const req = e.request, u = new URL(req.url);
  if (!BASE || u.origin !== self.location.origin) return;
  if (!(u.pathname.startsWith('/api/') || u.pathname.startsWith('/outputs/') || u.pathname.startsWith('/review/'))) return;
  e.respondWith((async () => {
    const headers = new Headers(req.headers);
    const t = await token();
    if (t) headers.set('Authorization', 'Bearer ' + t);
    const init = { method: req.method, headers, mode: 'cors', credentials: 'omit', redirect: 'follow' };
    if (req.method !== 'GET' && req.method !== 'HEAD') init.body = await req.blob();
    try { return await fetch(BASE + u.pathname + u.search, init); }
    catch (err) { return new Response(JSON.stringify({ detail: 'Cannot reach the render server. Is it running?' }), { status: 503, headers: { 'Content-Type': 'application/json' } }); }
  })());
});

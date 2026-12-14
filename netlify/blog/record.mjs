// Only counts are persisted. The public endpoint has no read operation.
const actions = new Set(['view', 'depth75', 'email', 'rss', 'topic', 'outbound']);
const channels = new Set(['direct', 'internal', 'search', 'social', 'newsletter', 'other']);

export async function record(request, pages, openStore) {
  const fail = status => new Response(null, { status });
  if (request.method !== 'POST') return fail(405);
  const headers = request.headers;
  if (headers.get('origin') !== new URL(request.url).origin ||
      headers.get('dnt') === '1' || headers.get('sec-gpc') === '1') return fail(403);
  if (headers.get('content-type') !== 'application/json') return fail(415);
  if (Number(headers.get('content-length')) > 512) return fail(413);
  const input = await request.text();
  if (input.length > 512) return fail(413);
  let payload;
  try { payload = JSON.parse(input); } catch { return fail(400); }
  const { page, event, channel } = payload || {};
  if (!pages.has(page) || !actions.has(event)) return fail(400);
  const store = openStore();
  const day = new Date().toISOString().slice(0, 10);
  // Shard each day's rollup so simultaneous requests for popular posts rarely collide.
  const key = day + '/' + Math.floor(Math.random() * 8) + '.json';
  for (let attempt = 0; attempt < 6; attempt++) {
    const current = await store.getWithMetadata(key, { type: 'json' });
    const data = current?.data ?? {};
    const counts = data[page] ??= {};
    counts[event] = (counts[event] || 0) + 1;
    if (event === 'view' && channels.has(channel)) counts[channel] = (counts[channel] || 0) + 1;
    const condition = current ? { onlyIfMatch: current.etag } : { onlyIfNew: true };
    const { modified } = await store.setJSON(key, data, condition);
    if (modified) return fail(204);
  }
  return fail(503);
}

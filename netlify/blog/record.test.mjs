import test from 'node:test';
import assert from 'node:assert/strict';
import { record } from './record.mjs';

const origin = 'https://blog.example.org';
const pages = new Set(['/one/']);
const view = { page: '/one/', event: 'view', channel: 'search' };
function req(body = view, headers = {}) {
  return new Request(origin + '/.netlify/functions/blog-metrics', {
    method: 'POST', headers: { origin, 'content-type': 'application/json', ...headers },
    body: JSON.stringify(body)
  });
}

test('retries concurrent writes without persisting user-supplied strings', async () => {
  let tries = 0;
  const store = {
    getWithMetadata: async () => tries ? { data: { '/one/': { view: 7 } }, etag: 'current' } : null,
    setJSON: async (key, data, options) => {
      assert.match(key, /^\d{4}-\d\d-\d\d\/[0-7]\.json$/);
      if (!tries++) {
        assert.deepEqual(options, { onlyIfNew: true });
        return { modified: false };
      }
      assert.deepEqual(options, { onlyIfMatch: 'current' });
      assert.deepEqual(data, { '/one/': { view: 8, search: 1 } });
      return { modified: true };
    }
  };
  const response = await record(req({ ...view, query: 'private' }), pages, () => store);
  assert.equal(response.status, 204);
  assert.equal(tries, 2);
});

test('rejects reads, unknown values, privacy opt-outs, and cross-site writes', async () => {
  for (const request of [
    new Request(origin), req({ ...view, page: '/one/?q=test' }), req({ ...view, event: 'unexpected' }),
    req(null), req(view, { origin: 'https://other.example' }), req(view, { dnt: '1' }),
    req(view, { 'sec-gpc': '1' }), req('x'.repeat(513)), req(view, { 'content-type': 'text/plain' })
  ]) {
    const response = await record(request, pages, () => assert.fail('storage should be untouched'));
    assert.ok(response.status >= 400 && response.status < 500);
  }
});

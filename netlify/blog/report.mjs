// Local, authenticated reporting. Never send a Netlify token to a browser.
import { getStore } from '@netlify/blobs';
const { NETLIFY_AUTH_TOKEN: token, NETLIFY_SITE_ID: siteID } = process.env;
const days = Number(process.argv[2] || 30);
if (!token || !siteID || !Number.isInteger(days) || days < 1 || days > 366) {
  console.error('Set NETLIFY_AUTH_TOKEN and NETLIFY_SITE_ID, then run node report.mjs [days] (1–366).');
  process.exit(1);
}
const store = getStore({ name: 'blog-metrics', siteID, token });
const from = new Date(Date.now() - (days - 1) * 86400000).toISOString().slice(0, 10);
const { blobs } = await store.list();
const files = blobs.filter(({ key }) => key >= from && /^\d{4}-\d\d-\d\d\/\d\.json$/.test(key));
const totals = new Map();
for (let i = 0; i < files.length; i += 8) {
  const batch = await Promise.all(files.slice(i, i + 8).map(({ key }) => store.get(key, { type: 'json' })));
  for (const data of batch) {
    for (const [page, stats] of Object.entries(data)) {
      const row = totals.get(page) || {};
      for (const [name, n] of Object.entries(stats)) row[name] = (row[name] || 0) + n;
      totals.set(page, row);
    }
  }
}
const cols = ['view', 'depth75', 'email', 'rss', 'topic', 'outbound', 'direct', 'internal', 'search', 'social', 'newsletter', 'other'];
console.error('Since ' + from + ' UTC. Email and RSS count clicks, not completed subscriptions.');
console.log(['page', ...cols].join(','));
for (const [page, row] of [...totals].sort((a, b) => (b[1].view || 0) - (a[1].view || 0))) {
  console.log(['"' + page.replaceAll('"', '""') + '"', ...cols.map(c => row[c] || 0)].join(','));
}

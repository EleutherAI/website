import { getStore } from '@netlify/blobs';
import paths from '../pages.generated.mjs';
import { record } from '../record.mjs';

const pages = new Set(paths);
export default async function (request) {
  return record(request, pages, () => getStore({ name: 'blog-metrics', consistency: 'strong' }));
}

export const config = {
  rateLimit: { windowLimit: 80, windowSize: 60, aggregateBy: ['ip', 'domain'], action: 'rate_limit' }
};

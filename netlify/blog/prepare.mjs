// Bundle a finite allowlist from the built site. Never use client input as a storage key.
import { readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { join, relative, resolve, sep } from 'node:path';

const root = resolve(process.argv[2]);
const pages = [];
function visit(dir) {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const file = join(dir, entry.name);
    if (entry.isDirectory()) visit(file);
    if (entry.isFile() && entry.name === 'index.html' &&
        readFileSync(file, 'utf8').includes('blog-metrics.js')) {
      pages.push('/' + relative(root, file).split(sep).join('/').slice(0, -'index.html'.length));
    }
  }
}
visit(root);
if (!pages.length) throw new Error('No blog pages found');
writeFileSync(new URL('./pages.generated.mjs', import.meta.url),
  'export default ' + JSON.stringify(pages.sort()) + ';\n');

/**
 * Post-build HTML pass.
 *
 * Astro's markdown pipeline normalizes every <img> after user rehype plugins
 * run, so the eager/fetchpriority attributes we set for the first in-content
 * image get replaced with `loading="lazy"`. This pass restores them after
 * `astro build`, on the final HTML, where nothing overwrites them.
 *
 * Rule: the first <img> that points at /images/ in each page loads eagerly with
 * high priority, because it is usually above the fold and drives LCP. All other
 * content images stay lazy.
 */
import { readdirSync, readFileSync, writeFileSync, statSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const projectRoot = join(fileURLToPath(new URL('.', import.meta.url)), '..');
const distDir = join(projectRoot, 'dist');

function walkHtml(dir) {
  const out = [];
  for (const name of readdirSync(dir)) {
    const full = join(dir, name);
    const st = statSync(full);
    if (st.isDirectory()) out.push(...walkHtml(full));
    else if (name.endsWith('.html')) out.push(full);
  }
  return out;
}

const IMG_RE = /<img\b[^>]*\bsrc="\/images\/[^"]*"[^>]*>/g;
let pagesTouched = 0;

for (const file of walkHtml(distDir)) {
  const html = readFileSync(file, 'utf8');
  let first = true;
  const next = html.replace(IMG_RE, (tag) => {
    if (!first) return tag;
    first = false;
    let out = tag;
    // Drop any existing loading attr, then set eager.
    if (/\bloading="[^"]*"/.test(out)) out = out.replace(/\bloading="[^"]*"/, 'loading="eager"');
    else out = out.replace('<img', '<img loading="eager"');
    if (!/\bfetchpriority=/.test(out)) out = out.replace('<img', '<img fetchpriority="high"');
    return out;
  });
  if (next !== html) {
    writeFileSync(file, next);
    pagesTouched++;
  }
}

console.log(`lcp-priority: updated ${pagesTouched} page(s).`);

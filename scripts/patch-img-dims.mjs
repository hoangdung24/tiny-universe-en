// One-off: add intrinsic width/height to every <img> in content markdown,
// plus the markdown-syntax images (![alt](src)) that Astro's image pipeline
// would otherwise render without reserved space.
// Run from repo root. Reads dimensions from public/<src> with sips (macOS).
import { readFileSync, writeFileSync, readdirSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { join } from 'node:path';

const dir = 'src/content/docs';
const files = readdirSync(dir).filter((f) => f.endsWith('.md') || f.endsWith('.mdx'));

const dims = new Map();
function getDims(src) {
  if (dims.has(src)) return dims.get(src);
  const path = 'public' + src;
  try {
    const out = execFileSync('sips', ['-g', 'pixelWidth', '-g', 'pixelHeight', path]).toString();
    const w = /pixelWidth:\s*(\d+)/.exec(out)?.[1];
    const h = /pixelHeight:\s*(\d+)/.exec(out)?.[1];
    const v = w && h ? { w, h } : null;
    dims.set(src, v);
    return v;
  } catch {
    dims.set(src, null);
    return null;
  }
}

// Markdown image: ![alt](src "title") -> <img src="src" alt="alt" width height>
function patchMarkdownImages(text) {
  return text.replace(/!\[([^\]]*)\]\(([^)\s]+)(\s+"[^"]*")?\)/g, (whole, alt, src, title) => {
    if (!src.startsWith('/images/') || !/\.(png|jpe?g|gif)$/i.test(src)) return whole;
    const d = getDims(src);
    if (!d) return whole;
    const t = title ? ` title=${title.trim()}` : '';
    return `<img src="${src}" alt="${alt}"${t} width="${d.w}" height="${d.h}" />`;
  });
}

let changed = 0;
for (const file of files) {
  const full = join(dir, file);
  const text = readFileSync(full, 'utf8');
  let next = text.replace(/<img\b[^>]*>/g, (tag) => {
    if (/\bwidth\s*=/.test(tag) && /\bheight\s*=/.test(tag)) return tag;
    const m = /src\s*=\s*['"]([^'"]+)['"]/.exec(tag);
    if (!m) return tag;
    const d = getDims(m[1]);
    if (!d) return tag;
    const attrs = ` width="${d.w}" height="${d.h}"`;
    return tag.replace(/\s*\/?>$/, (end) => attrs + (end.endsWith('/>') ? ' />' : '>'));
  });
  next = patchMarkdownImages(next);
  if (next !== text) {
    writeFileSync(full, next);
    changed++;
    console.log('updated', file);
  }
}
console.log('done, files changed:', changed);

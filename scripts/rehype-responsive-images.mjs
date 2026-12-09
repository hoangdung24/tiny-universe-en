// Rehype plugin: rewrite content <img> tags into <picture> with AVIF + WebP
// sources and the original as fallback. Adds lazy loading and async decoding.
//
// The variant files are produced by scripts/optimize-images.mjs, which runs
// before `astro build`. In `astro dev` the variants may not exist yet, so the
// plugin only emits a <picture> when the variant files are present on disk.
import { existsSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, resolve } from 'node:path';
import { visit } from 'unist-util-visit';

// Resolve public/ from the module location, not process.cwd(), so the plugin
// works regardless of the directory Astro's build runner starts in.
const PROJECT_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');

const dimCache = new Map();

function intrinsicSize(src) {
  if (dimCache.has(src)) return dimCache.get(src);
  const path = resolve(PROJECT_ROOT, 'public', '.' + src);
  let size = null;
  if (existsSync(path)) {
    try {
      size = readImageSize(readFileSync(path));
    } catch {
      size = null;
    }
  }
  dimCache.set(src, size);
  return size;
}

// Minimal PNG / JPEG / GIF header readers. Enough for content images.
function readImageSize(buf) {
  // PNG: width/height at bytes 16..24
  if (buf.length > 24 && buf[0] === 0x89 && buf[1] === 0x50) {
    return { w: buf.readUInt32BE(16), h: buf.readUInt32BE(20) };
  }
  // JPEG: scan segments for SOF markers
  if (buf.length > 4 && buf[0] === 0xff && buf[1] === 0xd8) {
    let off = 2;
    while (off + 9 < buf.length) {
      if (buf[off] !== 0xff) {
        off++;
        continue;
      }
      const marker = buf[off + 1];
      const len = buf.readUInt16BE(off + 2);
      if (marker >= 0xc0 && marker <= 0xcf && marker !== 0xc4 && marker !== 0xc8 && marker !== 0xcc) {
        return { h: buf.readUInt16BE(off + 5), w: buf.readUInt16BE(off + 7) };
      }
      off += 2 + len;
    }
  }
  // GIF: width/height little-endian at bytes 6..10
  if (buf.length > 10 && buf[0] === 0x47 && buf[1] === 0x49 && buf[2] === 0x46) {
    return { w: buf.readUInt16LE(6), h: buf.readUInt16LE(8) };
  }
  return null;
}

function isLocalImage(src) {
  return typeof src === 'string' && src.startsWith('/images/') && /\.(png|jpe?g|gif)$/i.test(src);
}

function toPublicPath(src, ext) {
  return 'public' + src.replace(/\.(png|jpe?g)$/i, '') + ext;
}

export default function rehypeResponsiveImages() {
  return (tree) => {
    visit(tree, 'element', (node, index, parent) => {
      if (node.tagName !== 'img' || index == null || !parent) return;
      const { src, width, height } = node.properties || {};
      if (!isLocalImage(src)) return;

      // Fill in intrinsic dimensions when the source markdown did not set them.
      // Reserving the space keeps CLS at zero while the image loads.
      let w = width;
      let h = height;
      if (w == null || h == null) {
        const size = intrinsicSize(src);
        if (size) {
          w = w ?? size.w;
          h = h ?? size.h;
        }
      }

      const hasWebp = existsSync(toPublicPath(src, '.webp'));
      const hasAvif = existsSync(toPublicPath(src, '.avif'));

      const sources = [];
      const stem = src.replace(/\.(png|jpe?g)$/i, '');
      if (hasAvif) {
        sources.push({
          type: 'element',
          tagName: 'source',
          properties: { srcset: stem + '.avif', type: 'image/avif' },
          children: [],
        });
      }
      if (hasWebp) {
        sources.push({
          type: 'element',
          tagName: 'source',
          properties: { srcset: stem + '.webp', type: 'image/webp' },
          children: [],
        });
      }

      const imgProps = {
        ...node.properties,
        ...(w != null ? { width: w } : {}),
        ...(h != null ? { height: h } : {}),
        // Astro normalizes these later. scripts/fix-lcp-priority.mjs makes the
        // first in-content image eager with high priority on the final HTML.
        loading: 'lazy',
        decoding: 'async',
      };

      // No modern variant yet: keep a plain <img>, but with dimensions.
      if (!sources.length) {
        node.properties = imgProps;
        return;
      }

      parent.children[index] = {
        type: 'element',
        tagName: 'picture',
        properties: {},
        children: [...sources, { type: 'element', tagName: 'img', properties: imgProps, children: [] }],
      };
    });
  };
}

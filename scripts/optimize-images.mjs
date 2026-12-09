// Generate WebP and AVIF variants next to every content image under public/.
// Idempotent: skips a variant when it already exists and is newer than the source.
// Run before `astro build` (see package.json "build").
import { readdirSync, statSync, existsSync } from 'node:fs';
import { join, extname } from 'node:path';
import sharp from 'sharp';

const ROOT = 'public/images';
const SOURCE_EXT = new Set(['.png', '.jpg', '.jpeg']);
const WEBP_Q = 78;
const AVIF_Q = 50;
const MAX_WIDTH = 1200; // cap big screenshots; keeps text sharp on retina, cuts bytes

function walk(dir) {
  const out = [];
  for (const name of readdirSync(dir)) {
    const full = join(dir, name);
    const st = statSync(full);
    if (st.isDirectory()) out.push(...walk(full));
    else if (SOURCE_EXT.has(extname(name).toLowerCase())) out.push(full);
  }
  return out;
}

const files = walk(ROOT);
let made = 0;
let skipped = 0;
let bytesBefore = 0;
let bytesAfter = 0;

for (const src of files) {
  const base = src.slice(0, -extname(src).length);
  const webp = base + '.webp';
  const avif = base + '.avif';
  const srcTime = statSync(src).mtimeMs;
  bytesBefore += statSync(src).size;

  const need = (variant) => !existsSync(variant) || statSync(variant).mtimeMs < srcTime;

  if (need(webp) || need(avif)) {
    const input = sharp(src).rotate();
    const meta = await input.metadata();
    const resize = meta.width && meta.width > MAX_WIDTH ? { width: MAX_WIDTH } : null;
    const pipeline = resize ? input.resize(resize) : input;

    if (need(webp)) {
      await pipeline.clone().webp({ quality: WEBP_Q, effort: 5 }).toFile(webp);
      made++;
    }
    if (need(avif)) {
      await pipeline.clone().avif({ quality: AVIF_Q, effort: 6 }).toFile(avif);
      made++;
    }
  } else {
    skipped++;
  }

  if (existsSync(webp)) bytesAfter += statSync(webp).size;
}

console.log(
  `images: ${files.length} sources, ${made} variants written, ${skipped} up to date`,
);
console.log(
  `source bytes: ${(bytesBefore / 1024).toFixed(0)}KB, webp bytes: ${(bytesAfter / 1024).toFixed(0)}KB`,
);

// Generates the static Open Graph / Twitter card image.
// Run once after changing the title or description: `node scripts/make-og.mjs`.
import sharp from 'sharp';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const out = join(root, 'public', 'og-image.png');

const W = 1200;
const H = 630;

const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#0b1020"/>
      <stop offset="100%" stop-color="#1b2a5b"/>
    </linearGradient>
  </defs>
  <rect width="${W}" height="${H}" fill="url(#bg)"/>
  <text x="80" y="200" font-family="Helvetica, Arial, sans-serif" font-size="40" fill="#8ab4ff" font-weight="600">Tiny-Universe</text>
  <text x="80" y="300" font-family="Helvetica, Arial, sans-serif" font-size="72" fill="#ffffff" font-weight="700">Build LLM Systems</text>
  <text x="80" y="384" font-family="Helvetica, Arial, sans-serif" font-size="72" fill="#ffffff" font-weight="700">from Scratch</text>
  <text x="80" y="470" font-family="Helvetica, Arial, sans-serif" font-size="34" fill="#c7d2fe">Transformer · LLM · RAG · GraphRAG · Agent · Eval</text>
  <text x="80" y="560" font-family="Helvetica, Arial, sans-serif" font-size="28" fill="#94a3b8">An English translation of datawhalechina/tiny-universe</text>
</svg>`;

await sharp(Buffer.from(svg)).png().toFile(out);
console.log('wrote', out);

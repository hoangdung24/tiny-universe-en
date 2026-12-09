# Tiny-Universe (English Translation)

An English translation of [Tiny-Universe](https://github.com/datawhalechina/tiny-universe), a hands-on tutorial on building large language model systems from scratch, originally written in Chinese by [Datawhale](https://github.com/datawhalechina).

## Contents

| Module | File | Topic |
|---|---|---|
| Tiny Transformer | [`src/content/docs/tinytransformer.md`](src/content/docs/tinytransformer.md) | Build a Transformer from scratch |
| Tiny LLM | [`src/content/docs/tinyllm.md`](src/content/docs/tinyllm.md) | Train a small LLaMA2-style language model |
| Qwen Blog | [`src/content/docs/qwen-blog.md`](src/content/docs/qwen-blog.md) | Walk through the Qwen2 model internals |
| Tiny RAG | [`src/content/docs/tinyrag.md`](src/content/docs/tinyrag.md) | Build a retrieval-augmented generation system |
| Tiny GraphRAG | [`src/content/docs/tinygraphrag.md`](src/content/docs/tinygraphrag.md) | Build a graph-based RAG system |
| Tiny Agent | [`src/content/docs/tinyagent.md`](src/content/docs/tinyagent.md) | Build a minimal ReAct agent |
| Tiny Eval | [`src/content/docs/tinyeval.md`](src/content/docs/tinyeval.md) | Build an LLM evaluation framework |
| Tiny Diffusion | [`src/content/docs/tinydiffusion.md`](src/content/docs/tinydiffusion.md) | Build a DDPM image generator |

## Website

The project contains an [Astro](https://astro.build) + [Starlight](https://starlight.astro.build) documentation site that publishes these chapters online, deployed to Cloudflare Workers (static assets).

```bash
npm install
npm run dev     # local dev server
npm run build   # build to dist/
npx wrangler deploy
```

## Notes on the translation

- All prose was translated from Chinese to English.
- Code blocks are unchanged from the original; Chinese comments inside code were translated to English.
- Chinese example strings inside code blocks are kept verbatim with English glosses in parentheses where they illustrate language behavior.
- LaTeX math is unchanged from the original.
- Reference citations are kept verbatim, including Chinese-language sources.
- Translation was produced with AI assistance.

## License

The original Tiny-Universe tutorial is licensed under CC BY-NC-SA 4.0 by Datawhale. This translation follows the same license.

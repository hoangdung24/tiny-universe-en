## Development

When starting the dev server, use background mode:

```
astro dev --background
```

Manage the background server with `astro dev stop`, `astro dev status`, and `astro dev logs`.

## Documentation

Full documentation: https://docs.astro.build

Consult these guides before working on related tasks:

- [Adding pages, dynamic routes, or middleware](https://docs.astro.build/en/guides/routing/)
- [Working with Astro components](https://docs.astro.build/en/basics/astro-components/)
- [Using React, Vue, Svelte, or other framework components](https://docs.astro.build/en/guides/framework-components/)
- [Adding or managing content](https://docs.astro.build/en/guides/content-collections/)
- [Adding styles or using Tailwind](https://docs.astro.build/en/guides/styling/)
- [Supporting multiple languages](https://docs.astro.build/en/guides/internationalization/)

## Translation

This project is an English translation of [datawhalechina/tiny-universe](https://github.com/datawhalechina/tiny-universe). The original Chinese sources live in `repo/` (a shallow clone). Each module's `readme.md` becomes a page in `src/content/docs/`.

When translating:

- Follow the `simple-english` skill for prose: short sentences, active voice, one idea per sentence.
- Translate Chinese comments inside code blocks. Keep code logic and structure unchanged.
- Keep LaTeX math unchanged.
- Rewrite image paths to `/images/<module>/...`.
- Keep reference citations verbatim.

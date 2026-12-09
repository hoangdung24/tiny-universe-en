// @ts-check
import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';
import sitemap from '@astrojs/sitemap';
import { unified } from '@astrojs/markdown-remark';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import rehypeRaw from 'rehype-raw';
import rehypeResponsiveImages from './scripts/rehype-responsive-images.mjs';

// https://astro.build/config
export default defineConfig({
	site: 'https://tiny-universe-en.hoangdung24.workers.dev',
	markdown: {
		// Sätteri, Astro 7's default processor, has no remark/rehype hooks, so switch
		// to unified to get remark-math + rehype-katex for KaTeX math blocks.
		processor: unified({
			remarkPlugins: [remarkMath],
			rehypePlugins: [
				rehypeKatex,
				// Turn raw HTML in markdown (e.g. <div align="center">) into real
				// nodes so the responsive-image pass can see every <img>.
				rehypeRaw,
				// Adds <picture> with AVIF/WebP sources for content images.
				rehypeResponsiveImages,
			],
		}),
	},
	build: {
		// Inline all page CSS into the HTML. The stylesheet is ~18KB of
		// render-blocking CSS on every page, so a request costs more than the bytes.
		inlineStylesheets: 'always',
	},
	integrations: [
		starlight({
			title: 'Tiny-Universe',
			description: 'English translation of the Tiny-Universe tutorial (datawhalechina/tiny-universe)',
			customCss: ['./src/styles/custom.css'],
			// favicon.ico is the fallback for browsers and crawlers that ignore the
			// PNG <link> tags added in Head.astro.
			favicon: '/favicon.ico',
			components: {
				// Injects the font preload <link> into every page's <head>.
				Head: './src/components/Head.astro',
			},
			social: [{ icon: 'github', label: 'GitHub', href: 'https://github.com/datawhalechina/tiny-universe' }],
			sidebar: [
				{
					label: 'Tiny-Universe (English)',
					items: [
						{ label: 'Tiny Transformer', slug: 'tinytransformer' },
						{ label: 'Tiny LLM', slug: 'tinyllm' },
						{ label: 'Qwen Architecture', slug: 'qwen-blog' },
						{ label: 'Tiny RAG', slug: 'tinyrag' },
						{ label: 'Tiny GraphRAG', slug: 'tinygraphrag' },
						{ label: 'Tiny Agent', slug: 'tinyagent' },
						{ label: 'Tiny Eval', slug: 'tinyeval' },
						{ label: 'Tiny Diffusion', slug: 'tinydiffusion' },
					],
				},
			],
		}),
		sitemap(),
	],
});

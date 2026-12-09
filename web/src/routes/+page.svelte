<script lang="ts">
	import { onMount } from 'svelte';
	import ArchitectureFlow from '#lib/components/ArchitectureFlow.svelte';
	import Article from '#lib/components/Article.svelte';
	import DeepDiveSection from '#lib/components/DeepDiveSection.svelte';
	import PopoverModal from '#lib/components/PopoverModal.svelte';
	import Textbook from '#lib/components/Textbook.svelte';
	import Topbar from '#lib/components/Topbar.svelte';
	import { app } from '#lib/state.svelte';

	onMount(() => {
		app.init();
	});
</script>

<div class="min-h-screen bg-slate-50 text-slate-900">
	<Topbar />

	{#if app.error}
		<div class="mx-auto mt-6 max-w-2xl rounded-2xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-900">
			<strong>数据加载异常：</strong>
			{app.error}
		</div>
	{:else if app.loading && !app.manifest}
		<div class="mx-auto flex max-w-md flex-col items-center justify-center py-24 text-center">
			<div
				class="h-9 w-9 animate-spin rounded-full border-3 border-indigo-200 border-t-indigo-600"
			></div>
			<p class="mt-3 text-sm font-semibold text-slate-700">正在初始化 Qwen3 架构与张量数据…</p>
			<p class="mt-1 text-xs text-slate-500">按层懒加载 fp16 中间激活与词表分布</p>
		</div>
	{:else}
		<main>
			<Textbook />
			<ArchitectureFlow />
			<DeepDiveSection />
			<Article />
		</main>
	{/if}

	<PopoverModal />

	<footer class="border-t border-slate-200 bg-white py-6 text-center text-xs text-slate-500">
		<div class="mx-auto max-w-5xl px-4">
			Qwen3 Explainer · Qwen3-0.6B &amp; Qwen3-1.7B 交互式架构与真实数据流图解 · 灵感致敬
			<a
				href="https://poloclub.github.io/transformer-explainer/"
				target="_blank"
				rel="noreferrer"
				class="font-semibold text-indigo-600 hover:underline"
			>
				Polo Club Transformer Explainer
			</a>
		</div>
	</footer>
</div>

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

<div class="min-h-screen bg-white text-gray-800">
	<!-- Above the Fold: Exact 100vh Pure-White Interactive Sankey Diagram + Floating Textbook Card -->
	<div id="landing" class="flex h-screen min-h-[660px] w-full flex-col overflow-x-auto bg-white">
		<Topbar />

		{#if app.error}
			<div class="mx-auto mt-12 max-w-xl rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-900">
				<strong>数据加载异常：</strong>
				{app.error}
			</div>
		{:else if app.loading && !app.manifest}
			<div class="flex flex-1 flex-col items-center justify-center">
				<div
					class="h-8 w-8 animate-spin rounded-full border-2 border-purple-200 border-t-purple-600"
				></div>
				<p class="mt-3 text-xs text-gray-400">Loading Qwen3 tensors…</p>
			</div>
		{:else}
			<main class="relative flex-1 overflow-y-hidden">
				<ArchitectureFlow />
			</main>
		{/if}
	</div>

	<!-- Floating Draggable Guided Textbook Card (Bottom-Right, minimizable to Book Icon) -->
	<Textbook />

	<!-- Below the Fold (visible only on scroll down, just like original Transformer Explainer!) -->
	{#if app.manifest}
		<div class="border-t border-gray-100 bg-slate-50/60 pt-8">
			<DeepDiveSection />
			<Article />
		</div>
	{/if}

	<PopoverModal />

	<footer class="border-t border-gray-100 bg-white py-5 text-center text-xs text-gray-400">
		Qwen3 Explainer · Qwen3-0.6B &amp; Qwen3-1.7B 真实权重交互式图解 · 交互设计致敬
		<a
			href="https://poloclub.github.io/transformer-explainer/"
			target="_blank"
			rel="noreferrer"
			class="font-medium text-purple-600 hover:underline"
		>
			Polo Club Transformer Explainer
		</a>
	</footer>
</div>

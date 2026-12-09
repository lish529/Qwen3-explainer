<script lang="ts">
	import AttentionPanel from '#lib/components/AttentionPanel.svelte';
	import EmbeddingPanel from '#lib/components/EmbeddingPanel.svelte';
	import OutputSamplingPanel from '#lib/components/OutputSamplingPanel.svelte';
	import QkvStep from '#lib/components/QkvStep.svelte';
	import SankeyOverlay from '#lib/components/SankeyOverlay.svelte';
	import SwiGLUPanel from '#lib/components/SwiGLUPanel.svelte';
	import VerticalVector from '#lib/components/common/VerticalVector.svelte';
	import { row2D } from '#lib/math/fp16';
	import { app } from '#lib/state.svelte';

	let hostEl = $state<HTMLElement | null>(null);
	let vizHeight = $state<number>(720);
	let layerMenuOpen = $state<boolean>(false);

	const TITLE_H = 82;
	const GAP = 7;

	let T = $derived(Math.max(1, app.seqLen));
	let totalLayers = $derived(app.cfg.num_hidden_layers);
	let remainingBlocks = $derived(totalLayers - app.layer - 1);
	let finalNormTv = $derived(app.globalTensors?.final_norm);

	// Dynamically scale vector height just like original `+page.svelte` so all T tokens fit in 100vh!
	let vectorHeight = $derived.by(() => {
		const avail = Math.max(300, vizHeight - TITLE_H - 60);
		const totalGaps = GAP * Math.max(0, T - 1);
		const raw = (avail - totalGaps) / T / 3.25;
		return Math.round(Math.max(13, Math.min(26, raw)));
	});

	let headVectorHeight = $derived(Math.max(9, Math.min(14, Math.round(vectorHeight * 0.56))));
	let headCardHeight = $derived(
		Math.max(290, T * (headVectorHeight + 4) * 3 + 108)
	);

	let blockBoxActive = $derived(
		app.isBlockBoundingActive ||
			app.tourHighlightId === 'tour-blocks' ||
			app.tourHighlightId === 'tour-arch-overview'
	);
</script>

<svelte:window onclick={() => (layerMenuOpen = false)} />

<!-- svelte-ignore a11y_click_events_have_key_events -->
<!-- svelte-ignore a11y_no_static_element_interactions -->
<div
	bind:this={hostEl}
	bind:clientHeight={vizHeight}
	onclick={() => {
		if (app.expandedBlock !== null) app.setExpanded(null);
	}}
	style="--vector-height: {vectorHeight}px; --vector-gap: {GAP}px; --head-vector-height: {headVectorHeight}px; --head-card-height: {headCardHeight}px; --title-height: {TITLE_H}px;"
	class="main-section relative h-full min-h-[580px] w-full min-w-[1260px] overflow-x-auto bg-white pb-6"
>
	<!-- Partial White Gradient Dimming Overlays when Embedding, Attention, or Probabilities is Expanded! -->
	{#if app.expandedBlock === 'embedding'}
		<div
			class="pointer-events-none absolute inset-y-0 right-0 z-30 w-[58%] bg-gradient-to-r from-white/0 via-white/80 to-white"
		></div>
	{:else if app.expandedBlock === 'attention'}
		<div
			class="pointer-events-none absolute inset-y-0 left-0 z-30 w-[18%] bg-gradient-to-l from-white/0 to-white/90"
		></div>
		<div
			class="pointer-events-none absolute inset-y-0 right-0 z-30 w-[26%] bg-gradient-to-r from-white/0 to-white/90"
		></div>
	{:else if app.expandedBlock === 'softmax'}
		<div
			class="pointer-events-none absolute inset-y-0 left-0 z-30 w-[62%] bg-gradient-to-l from-white/0 via-white/80 to-white"
		></div>
	{/if}

	<!-- Continuous SVG Bezier Sankey Ribbons Layer -->
	<SankeyOverlay {hostEl} />

	<!-- 4-Part Horizontal Transformer Grid: Embedding | [Transformer Block: QKV + Attention + MLP] | Subsequent Blocks | Probabilities -->
	<div
		class="steps relative grid h-full w-full items-start"
		style="grid-template-columns: auto 3.5fr 0.45fr auto;"
	>
		<!-- 1. Embedding -->
		<EmbeddingPanel />

		<!-- 2. Active Transformer Block (Block L+1 of 28) -->
		<div
			onmouseenter={() => (app.isBlockBoundingActive = true)}
			onmouseleave={() => (app.isBlockBoundingActive = false)}
			class="blocks relative h-full px-2"
		>
			<!-- Transformer Block Dashed Bounding Box + Block Pager (exact BlockTransition.svelte style!) -->
			<div
				class="pointer-events-none absolute top-[32px] right-2 bottom-4 left-3 rounded-xl border-2 border-dashed transition-all duration-300 {blockBoxActive &&
				app.expandedBlock === null
					? app.tourHighlightId === 'tour-blocks' || app.tourHighlightId === 'tour-arch-overview'
						? 'te-box-highlight opacity-100'
						: 'border-blue-300/90 opacity-90'
					: 'border-gray-200 opacity-0'}"
			></div>

			<!-- Block Title & < > Switcher sitting cleanly above the step titles -->
			<div
				id="tour-block-pager"
				class="absolute top-1.5 left-4 z-30 flex items-center gap-1.5 rounded bg-white/90 px-1.5 py-0.5 text-xs select-none {app.tourHighlightId ===
				'tour-blocks'
					? 'te-highlight te-pointer-left'
					: ''}"
			>
				<button
					type="button"
					onclick={(e) => {
						e.stopPropagation();
						layerMenuOpen = !layerMenuOpen;
					}}
					class="font-medium transition {blockBoxActive
						? 'text-blue-600'
						: 'text-gray-400 hover:text-gray-700'}"
					title="点击快速跳转到 1..28 任意层"
				>
					Transformer Block {app.layer + 1} of {totalLayers}
				</button>
				<button
					type="button"
					onclick={(e) => {
						e.stopPropagation();
						app.setLayer(app.layer - 1);
					}}
					aria-label="Previous block"
					class="rounded border border-gray-300 bg-white px-1.5 py-0.5 text-gray-500 shadow-2xs hover:border-blue-400 hover:text-blue-600"
				>
					‹
				</button>
				<button
					type="button"
					onclick={(e) => {
						e.stopPropagation();
						app.setLayer(app.layer + 1);
					}}
					aria-label="Next block"
					class="rounded border border-gray-300 bg-white px-1.5 py-0.5 text-gray-500 shadow-2xs hover:border-blue-400 hover:text-blue-600"
				>
					›
				</button>
				{#if app.layerLoading}
					<span class="font-mono text-[10px] text-blue-500">loading…</span>
				{/if}

				<!-- Quick 28-Layer Popover Menu when clicking "Transformer Block X of 28" -->
				{#if layerMenuOpen}
					<div
						onclick={(e) => e.stopPropagation()}
						class="absolute top-full left-0 z-50 mt-1.5 w-64 rounded-xl border border-gray-200 bg-white p-2.5 shadow-xl"
					>
						<div class="mb-1.5 text-[11px] font-semibold text-gray-600">
							快速切换至第 1–{totalLayers} 层（底部绿条为 Logit Lens 概率）
						</div>
						<div class="grid grid-cols-7 gap-1">
							{#each Array.from({ length: totalLayers }, (_, l) => l) as l (l)}
								{@const lp = app.manifest?.logit_lens_track?.layers[l]?.p ?? 0}
								<button
									type="button"
									onclick={() => {
										layerMenuOpen = false;
										app.setLayer(l);
									}}
									class="relative overflow-hidden rounded border py-1 font-mono text-[10px] font-semibold {l ===
									app.layer
										? 'border-blue-600 bg-blue-600 text-white'
										: 'border-gray-200 bg-gray-50 text-gray-700 hover:border-blue-400'}"
								>
									{#if l !== app.layer}
										<span
											style="height: {Math.round(lp * 100)}%;"
											class="pointer-events-none absolute inset-x-0 bottom-0 bg-emerald-400/30"
										></span>
									{/if}
									<span class="relative z-10">{l + 1}</span>
								</button>
							{/each}
						</div>
					</div>
				{/if}
			</div>

			<!-- 3 Internal Columns of the Transformer Block: QKV (0.55fr) | Attention (1.85fr) | MLP (1.05fr) -->
			<div
				class="grid h-full w-full items-start gap-2"
				style="grid-template-columns: 0.55fr 1.85fr 1.05fr;"
			>
				<QkvStep />
				<AttentionPanel />
				<SwiGLUPanel />
			</div>
		</div>

		<!-- 3. Subsequent Blocks ("27 more identical Transformer Blocks ↓" + Final Residual Vector Column) -->
		<div
			onmouseenter={() => (app.isBlockBoundingActive = true)}
			onmouseleave={() => (app.isBlockBoundingActive = false)}
			class="step relative grid h-full grid-rows-[var(--title-height)_1fr] justify-center px-3 select-none"
		>
			<div class="pb-7"></div>
			<div class="relative flex h-fit flex-col items-center">
				{#if remainingBlocks > 0}
					<div
						class="pointer-events-none absolute -top-3 left-1/2 -translate-x-1/2 -translate-y-full text-left text-xs leading-tight whitespace-nowrap transition {blockBoxActive
							? 'text-blue-500'
							: 'text-gray-400'} {app.expandedBlock !== null ? 'opacity-20' : 'opacity-100'}"
					>
						<div>
							<strong class="font-semibold">{remainingBlocks}</strong> more identical
						</div>
						<div class="font-semibold">Transformer Blocks</div>
						<div class="mt-0.5 text-gray-300">↓</div>
					</div>
				{/if}

				<div class="flex flex-col gap-[var(--vector-gap)]">
					{#each app.promptTokens as _, idx (idx)}
						<VerticalVector
							sankeyId="blocks-final"
							vec={row2D(finalNormTv, idx)}
							scheme="blue"
							bgClass="bg-blue-200"
							dimLabel="final_norm[{idx}] · vector({app.cfg.hidden_size})"
						/>
					{/each}
				</div>
			</div>
		</div>

		<!-- 4. Output Probabilities & Expandable Logit/Temperature/Top-k/Top-p Table -->
		<OutputSamplingPanel />
	</div>
</div>

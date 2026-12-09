<script lang="ts">
	import Katex from '#lib/components/common/Katex.svelte';
	import { displayTokenText, fmtFloat, fmtPct } from '#lib/format';
	import { app } from '#lib/state.svelte';

	let isHovered = $state(false);
	let isExpanded = $derived(app.expandedBlock === 'softmax');

	// Show top 10 candidate next tokens so the column aligns cleanly inside 100vh!
	let items = $derived(app.sampling.items.slice(0, 10));
	let maxProb = $derived(Math.max(0.05, ...items.map((d) => d.finalProb)));
	let hovItem = $derived(
		app.hoveredProbIdx !== null ? (items[app.hoveredProbIdx] ?? items[0]) : items[0]
	);

	let cutoffIdx = $derived.by(() => {
		let lastKept = 0;
		items.forEach((it, idx) => {
			if (it.kept) lastKept = idx;
		});
		return lastKept;
	});
</script>

<!-- svelte-ignore a11y_click_events_have_key_events -->
<!-- svelte-ignore a11y_no_static_element_interactions -->
<div
	id="tour-probabilities"
	onclick={(e) => {
		e.stopPropagation();
		if (!isExpanded) app.setExpanded('softmax');
	}}
	class="step relative grid h-full grid-rows-[var(--title-height)_1fr] pr-6 select-none {isExpanded
		? 'z-40'
		: 'z-20'}"
>
	<!-- Step Title: Probabilities [Zoom Icon] -->
	<div class="flex flex-col justify-end pb-3.5">
		<button
			id="tour-prob-title"
			type="button"
			onmouseenter={() => (isHovered = true)}
			onmouseleave={() => (isHovered = false)}
			onclick={(e) => {
				e.stopPropagation();
				app.toggleExpand('softmax');
			}}
			class="relative inline-flex w-max items-center gap-1.5 text-sm font-medium whitespace-nowrap transition {isExpanded
				? 'text-gray-800'
				: 'text-gray-400 hover:text-gray-600'} {app.tourHighlightId === 'tour-prob-title'
				? 'te-highlight te-pointer-left px-1'
				: ''}"
		>
			<span>Probabilities</span>
			<svg class="h-4 w-4" fill="none" stroke="currentColor" stroke-width="1.8" viewBox="0 0 24 24">
				{#if isExpanded}
					<path stroke-linecap="round" stroke-linejoin="round" d="M21 21l-4.35-4.35M8 11h6M19 11a8 8 0 11-16 0 8 8 0 0116 0z" />
				{:else}
					<path stroke-linecap="round" stroke-linejoin="round" d="M21 21l-4.35-4.35M11 8v6m-3-3h6m5 0a8 8 0 11-16 0 8 8 0 0116 0z" />
				{/if}
			</svg>
		</button>
	</div>

	<!-- Content Row -->
	<div class="relative flex h-fit items-start">
		<!-- Hover / Tour Dashed Bounding Box -->
		<div
			class="pointer-events-none absolute -top-2 -left-3 h-[calc(100%+16px)] w-[calc(100%+16px)] rounded-lg border-2 border-dashed transition-opacity {isHovered &&
			!isExpanded
				? 'border-gray-300 opacity-85'
				: app.tourHighlightId === 'tour-arch-overview'
					? 'te-box-highlight opacity-100'
					: 'border-gray-300 opacity-0'}"
		></div>

		<!-- Floating Interactive Softmax Equation Card when Expanded (exact original SoftmaxPopover!) -->
		{#if isExpanded && hovItem}
			<div
				onclick={(e) => e.stopPropagation()}
				class="absolute top-0 right-[calc(100%+28px)] z-50 w-72 rounded-xl border border-gray-200 bg-white p-3.5 shadow-xl"
			>
				<div class="mb-1.5 flex items-center justify-between text-xs font-semibold text-gray-800">
					<span>Softmax &amp; 核采样归一化</span>
					<span class="font-mono text-[11px] text-purple-600">
						「{displayTokenText(hovItem.text)}」
					</span>
				</div>
				<div class="rounded-lg bg-gray-50 p-2 text-center">
					<Katex
						math={`P(\\text{id}=${hovItem.id}) = \\frac{e^{${fmtFloat(hovItem.rawLogit, 2)} / ${fmtFloat(app.temperature, 1)}}}{\\sum_{j \\in S} e^{z_j / T}} = ${(hovItem.finalProb * 100).toFixed(2)}\\%`}
						class="text-xs"
					/>
				</div>
				<p class="mt-2 text-[11px] leading-relaxed text-gray-500">
					Qwen3 启用 <code class="font-mono">tie_word_embeddings</code>：输出 Logits 直接由最终层向量乘以词嵌入转置
					<code class="font-mono">W_embedᵀ</code> 得到（151,936 词表精确归一化）。
				</p>
			</div>
		{/if}

		<!-- Sankey Target Anchor Line (invisible 0-width full-height anchor for the blue-gray cone) -->
		<div data-sankey="prob-vocab-anchor" class="w-0 self-stretch"></div>

		<!-- Token Labels Column -->
		<div class="relative flex w-16 shrink-0 flex-col gap-2 pr-2">
			{#if isExpanded}
				<div
					class="absolute -top-2 right-2 -translate-y-full text-xs text-gray-400"
				>
					Tokens
				</div>
			{/if}
			{#each items as it, idx (it.id)}
				{@const isPred = idx === 0}
				{@const isHov = app.hoveredProbIdx === idx}
				<div
					onmouseenter={() => (app.hoveredProbIdx = idx)}
					onmouseleave={() => (app.hoveredProbIdx = null)}
					title="Token ID: {it.id}"
					class="flex h-[22px] items-center justify-end truncate text-[13px] transition {isHov
						? 'font-semibold text-purple-600'
						: isPred
							? 'font-semibold text-purple-700'
							: it.kept
								? 'text-gray-600'
								: 'text-gray-300'}"
				>
					{displayTokenText(it.text)}
				</div>
			{/each}
		</div>

		<!-- Expanded Numerical Funnel Columns: Logits -> Scaled Logits -> Top-k / Top-p -->
		{#if isExpanded}
			<div onclick={(e) => e.stopPropagation()} class="mr-2 flex items-start gap-2">
				<!-- 1. Raw Logits Column -->
				<div class="relative flex w-16 flex-col gap-2 border-x border-gray-200 bg-gray-50 px-1">
					<button
						type="button"
						onclick={() => (app.popover = { type: 'weight', matrix: 'embed' })}
						class="absolute -top-2 left-1/2 flex -translate-x-1/2 -translate-y-full items-center gap-0.5 rounded border border-gray-300 bg-white px-1.5 py-0.5 text-[11px] text-gray-600 shadow-2xs hover:border-purple-400 hover:text-purple-700"
						title="点击查看共享权重 LM Head (W_embedᵀ)"
					>
						<span>Logits</span>
						<span class="text-[10px]">👁</span>
					</button>
					{#each items as it, idx (it.id)}
						<div
							onmouseenter={() => (app.hoveredProbIdx = idx)}
							onmouseleave={() => (app.hoveredProbIdx = null)}
							class="flex h-[22px] items-center justify-center font-mono text-xs {idx === 0
								? 'font-semibold text-purple-700'
								: 'text-gray-500'}"
						>
							{it.rawLogit.toFixed(2)}
						</div>
					{/each}
				</div>

				<!-- 2. Scaled Logits (z / T) Column -->
				<div
					class="relative flex w-16 flex-col gap-2 border-x border-gray-200 bg-gray-50 px-1 {app.tourHighlightId ===
					'tour-temp-control'
						? 'te-highlight'
						: ''}"
				>
					<div
						class="absolute -top-2 left-1/2 -translate-x-1/2 -translate-y-full text-[11px] whitespace-nowrap text-gray-400"
					>
						Scaled
					</div>
					{#each items as it, idx (it.id)}
						<div
							onmouseenter={() => (app.hoveredProbIdx = idx)}
							onmouseleave={() => (app.hoveredProbIdx = null)}
							title="{it.rawLogit.toFixed(2)} / {app.temperature.toFixed(1)}"
							class="flex h-[22px] items-center justify-center font-mono text-xs {idx === 0
								? 'font-semibold text-purple-700'
								: 'text-gray-500'}"
						>
							{it.scaledLogit.toFixed(2)}
						</div>
					{/each}
				</div>

				<!-- 3. Top-k or Top-p Filter Column -->
				<div
					class="relative flex w-20 flex-col gap-2 border-x border-gray-200 bg-gray-50 px-1 {app.tourHighlightId ===
					'tour-sampling-control'
						? 'te-highlight'
						: ''}"
				>
					<div
						class="absolute -top-2 left-1/2 -translate-x-1/2 -translate-y-full text-[11px] whitespace-nowrap text-gray-400"
					>
						{app.samplingMode === 'top-k' ? 'Top-k' : 'Top-p'}
					</div>
					{#each items as it, idx (it.id)}
						<div
							onmouseenter={() => (app.hoveredProbIdx = idx)}
							onmouseleave={() => (app.hoveredProbIdx = null)}
							class="relative flex h-[22px] items-center justify-center rounded-xs font-mono text-xs {it.kept
								? 'bg-purple-100/80 font-medium text-purple-900'
								: 'text-gray-300 line-through'}"
						>
							{#if app.samplingMode === 'top-k'}
								{#if it.kept}
									{it.scaledLogit.toFixed(2)}
								{:else}
									<span>−∞</span>
								{/if}
							{:else}
								{it.tempProb.toFixed(2)}
							{/if}
							{#if idx === cutoffIdx}
								<div
									class="pointer-events-none absolute right-0 -bottom-1 left-0 h-[1.5px] bg-purple-500"
								></div>
							{/if}
						</div>
					{/each}
				</div>
			</div>
		{/if}

		<!-- Horizontal Slim D3-Style Probability Bars (exact original look!) -->
		<div class="relative flex w-36 flex-col gap-2">
			{#if isExpanded}
				<div class="absolute -top-2 left-0 -translate-y-full text-[11px] text-gray-400">
					Softmax
				</div>
			{/if}
			{#each items as it, idx (it.id)}
				{@const isPred = idx === 0}
				{@const isHov = app.hoveredProbIdx === idx}
				{@const barPct = it.kept ? (it.finalProb / maxProb) * 68 : 0}
				<div
					onmouseenter={() => (app.hoveredProbIdx = idx)}
					onmouseleave={() => (app.hoveredProbIdx = null)}
					class="flex h-[22px] items-center gap-1.5"
				>
					<div
						style="width: {Math.max(it.kept ? 2 : 0, barPct)}%;"
						class="h-[5px] shrink-0 rounded-xs transition-all duration-300 {isHov
							? 'bg-purple-400'
							: isPred
								? 'bg-purple-600'
								: 'bg-gray-300'}"
					></div>
					<span
						class="text-xs tracking-tight tabular-nums transition {isHov
							? 'font-medium text-purple-500'
							: isPred
								? 'font-semibold text-purple-700'
								: it.kept
									? 'text-gray-400'
									: 'text-gray-300'}"
					>
						{it.finalProb === 0 ? '0%' : fmtPct(it.finalProb, 1)}
					</span>
				</div>
			{/each}
		</div>
	</div>
</div>

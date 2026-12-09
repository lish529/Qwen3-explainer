<script lang="ts">
	import CircleMatrix from '#lib/components/common/CircleMatrix.svelte';
	import VerticalVector from '#lib/components/common/VerticalVector.svelte';
	import { displayTokenText } from '#lib/format';
	import { sliceHeadMatrix, sliceTHd } from '#lib/math/fp16';
	import { app } from '#lib/state.svelte';

	let isHovered = $state(false);
	let isExpanded = $derived(app.expandedBlock === 'attention');
	let lt = $derived(app.layerTensors);
	let T = $derived(app.seqLen);
	let hd = $derived(app.cfg.head_dim);
	let nH = $derived(app.cfg.num_attention_heads);
	let nKV = $derived(app.cfg.num_key_value_heads);

	let scoresMat = $derived(sliceHeadMatrix(lt?.scores, app.head).mat);
	let probsMat = $derived(sliceHeadMatrix(lt?.probs, app.head).mat);

	// Unscaled Q_rope · K_rope^T = scores * sqrt(128)
	let rawQkMat = $derived.by(() => {
		const out = new Float32Array(scoresMat.length);
		const s = Math.sqrt(hd);
		for (let i = 0; i < scoresMat.length; i++) out[i] = scoresMat[i] * s;
		return out;
	});

	let qkRange = $derived.by((): [number, number] => {
		if (!rawQkMat.length) return [-10, 10];
		let mn = Infinity;
		let mx = -Infinity;
		for (let i = 0; i < rawQkMat.length; i++) {
			if (rawQkMat[i] < mn) mn = rawQkMat[i];
			if (rawQkMat[i] > mx) mx = rawQkMat[i];
		}
		return [mn, mx];
	});

	// Circle cell size adapts smoothly so T=4..14 always fits inside the Head Card
	let cellSize = $derived(Math.max(11, Math.min(20, Math.floor(118 / Math.max(4, T)))));

	// Visual deck of stacked background cards (10 trailing cards give the 3D stack effect cleanly)
	const STACK_DEPTH = 9;
	const stackCards = Array.from({ length: STACK_DEPTH }, (_, i) => ({
		idx: i + 1,
		dx: (i + 1) * 3.5,
		dy: (i + 1) * 4.5,
		opacity: Math.max(0.18, 0.88 - i * 0.08)
	}));
</script>

<!-- svelte-ignore a11y_click_events_have_key_events -->
<!-- svelte-ignore a11y_no_static_element_interactions -->
<div
	id="tour-attention"
	class="step relative grid h-full grid-rows-[var(--title-height)_1fr] select-none {isExpanded
		? 'z-40'
		: ''}"
>
	<!-- Step Title -->
	<div
		onmouseenter={() => (isHovered = true)}
		onmouseleave={() => (isHovered = false)}
		class="flex flex-col justify-end pb-3.5 pl-2"
	>
		<div
			class="w-max text-sm font-medium whitespace-nowrap transition {isHovered || isExpanded
				? 'text-gray-700'
				: 'text-gray-400'} {app.tourHighlightId === 'tour-attention-title' ? 'te-highlight px-1' : ''}"
		>
			GQA Self-Attention
		</div>
	</div>

	<!-- 3D Stacked Head Cards Container -->
	<div class="relative h-fit pr-9 pb-11">
		<!-- Hover Bounding Box -->
		<div
			class="pointer-events-none absolute -top-2 -left-1 h-[calc(100%-4px)] w-[calc(100%+4px)] rounded-lg border-2 border-dashed border-gray-300 transition-opacity {isHovered &&
			!isExpanded
				? 'opacity-80'
				: 'opacity-0'}"
		></div>

		<div class="relative w-full">
			<!-- Background Stacked Shadow Cards (z=4..12, below SankeyOverlay front z=15!) -->
			{#each stackCards as sc (sc.idx)}
				<div
					style="transform: translate({sc.dx}px, {sc.dy}px); opacity: {sc.opacity}; z-index: {13 -
						sc.idx};"
					class="pointer-events-none absolute inset-0 rounded-md border border-gray-100 bg-white shadow-sm"
				></div>
			{/each}

			<!-- Active Top Head Card White Surface (z=13, so SankeyOverlay front z=15 strokes render ON TOP of the white card!) -->
			<div
				style="z-index: 13;"
				class="pointer-events-none absolute inset-0 rounded-md border border-gray-100 bg-white shadow-md"
			></div>

			<!-- Active Top Head Card Interactive Content (z=22, above SankeyOverlay front z=15!) -->
			<div
				style="min-height: var(--head-card-height, 330px); z-index: 22;"
				class="relative flex w-full items-center justify-between px-4 py-4"
			>
				<!-- Top-Left Subtle Qwen3 QK-Norm & RoPE Badges -->
				<div class="absolute top-2 left-3 z-30 flex items-center gap-1.5">
					<button
						id="tour-qknorm-badge"
						type="button"
						onclick={(e) => {
							e.stopPropagation();
							app.popover = { type: 'qknorm' };
						}}
						class="rounded border border-violet-200/90 bg-violet-50/80 px-1.5 py-0.5 font-mono text-[10px] font-medium text-violet-700 transition hover:bg-violet-100 {app.tourHighlightId ===
						'tour-qknorm-badge'
							? 'te-highlight te-pointer-up'
							: ''}"
						title="点击查看 QK-Norm 逐头 128 维 RMSNorm 前后范数对比"
					>
						QK-Norm
					</button>
					<button
						id="tour-rope-badge"
						type="button"
						onclick={(e) => {
							e.stopPropagation();
							app.popover = { type: 'rope' };
						}}
						class="rounded border border-amber-200/90 bg-amber-50/80 px-1.5 py-0.5 font-mono text-[10px] font-medium text-amber-800 transition hover:bg-amber-100 {app.tourHighlightId ===
						'tour-rope-badge'
							? 'te-highlight te-pointer-up'
							: ''}"
						title="点击查看 RoPE 旋转位置编码 (θ=10⁶) 二维旋转圆盘"
					>
						RoPE(θ=10⁶)
					</button>
				</div>

				<!-- Left Inside Head Card: Key, Query, Value mini-vector columns -->
				<div class="flex flex-col justify-center gap-6 pt-4 pl-14">
					<!-- Key Column (Shared KV Head!) -->
					<div class="relative flex flex-col gap-1">
						<div
							class="absolute -top-4 right-0 text-[11px] font-medium whitespace-nowrap text-red-400"
						>
							Key
						</div>
						{#each app.promptTokens as tok, idx (idx)}
							{@const isColHov = app.hoveredMatrixCell.col === idx}
							<div class="relative flex h-[var(--head-vector-height)] items-center">
								<span
									class="pointer-events-none absolute right-full mr-2 max-w-[54px] truncate text-right text-[10.5px] transition {isColHov
										? 'font-semibold text-red-600'
										: 'text-gray-500'}"
								>
									{displayTokenText(tok.text)}
								</span>
								<VerticalVector
									sankeyId="head-key"
									vec={sliceTHd(lt?.k_rope, idx, app.kvHead)}
									scheme="red"
									bgClass={isColHov ? 'bg-red-600 ring-1 ring-red-400' : 'bg-red-400'}
									sizeClass="x-head"
									dimLabel="k_rope[{idx}] · KV Head {app.kvHead + 1}/{nKV} · vector({hd})"
								/>
							</div>
						{/each}
					</div>

					<!-- Query Column (Query Head!) -->
					<div class="relative flex flex-col gap-1">
						<div
							class="absolute -top-4 right-0 text-[11px] font-medium whitespace-nowrap text-blue-400"
						>
							Query
						</div>
						{#each app.promptTokens as tok, idx (idx)}
							{@const isRowHov = app.hoveredMatrixCell.row === idx}
							<div class="relative flex h-[var(--head-vector-height)] items-center">
								<span
									class="pointer-events-none absolute right-full mr-2 max-w-[54px] truncate text-right text-[10.5px] transition {isRowHov
										? 'font-semibold text-blue-600'
										: 'text-gray-500'}"
								>
									{displayTokenText(tok.text)}
								</span>
								<VerticalVector
									sankeyId="head-query"
									vec={sliceTHd(lt?.q_rope, idx, app.head)}
									scheme="blue"
									bgClass={isRowHov ? 'bg-blue-600 ring-1 ring-blue-400' : 'bg-blue-400'}
									sizeClass="x-head"
									dimLabel="q_rope[{idx}] · Q Head {app.head + 1}/{nH} · vector({hd})"
								/>
							</div>
						{/each}
					</div>

					<!-- Value Column (Shared KV Head!) -->
					<div data-sankey="head-val-box" class="relative flex flex-col gap-1">
						<div
							class="absolute -top-4 right-0 text-[11px] font-medium whitespace-nowrap text-green-500"
						>
							Value
						</div>
						{#each app.promptTokens as tok, idx (idx)}
							<div class="relative flex h-[var(--head-vector-height)] items-center">
								<span
									class="pointer-events-none absolute right-full mr-2 max-w-[54px] truncate text-right text-[10.5px] text-gray-500"
								>
									{displayTokenText(tok.text)}
								</span>
								<VerticalVector
									sankeyId="head-val"
									vec={sliceTHd(lt?.v, idx, app.kvHead)}
									scheme="green"
									bgClass="bg-green-400"
									sizeClass="x-head"
									dimLabel="v[{idx}] · KV Head {app.kvHead + 1}/{nKV} · vector({hd})"
								/>
							</div>
						{/each}
					</div>
				</div>

				<!-- Center Inside Head Card: Circle Attention Matrix (Collapsed = 1 matrix; Expanded = 3 matrices!) -->
				<div class="relative z-30 mx-3 flex items-center">
					{#if !isExpanded}
						<!-- Collapsed: Single Clean Softmax Circle Matrix + "Attention 🔍" -->
						<div
							id="tour-attn-circle"
							onclick={(e) => {
								e.stopPropagation();
								app.setExpanded('attention');
							}}
							class="relative flex cursor-pointer flex-col items-center rounded-lg p-2.5 transition hover:bg-gray-50/80 {app.tourHighlightId ===
							'tour-attn-circle'
								? 'te-pointer-up'
								: ''}"
						>
							<CircleMatrix
								{T}
								mat={probsMat}
								mode="probs"
								{cellSize}
								sankeyRole="both"
								oncellclick={() => app.setExpanded('attention')}
							/>
							<div
								class="mt-2 flex items-center gap-1 text-xs font-medium text-gray-400 transition hover:text-gray-700 {app.tourHighlightId ===
								'tour-attn-circle'
									? 'te-highlight px-1'
									: ''}"
							>
								<span>Attention</span>
								<svg
									class="h-3.5 w-3.5"
									fill="none"
									stroke="currentColor"
									stroke-width="1.8"
									viewBox="0 0 24 24"
								>
									<path
										stroke-linecap="round"
										stroke-linejoin="round"
										d="M21 21l-4.35-4.35M11 8v6m-3-3h6m5 0a8 8 0 11-16 0 8 8 0 0116 0z"
									/>
								</svg>
							</div>
						</div>
					{:else}
						<!-- Expanded In-Place: Dot Product -> Scaling · Mask -> Softmax (with click-cell detail!) -->
						<div
							onclick={(e) => e.stopPropagation()}
							class="flex items-center gap-3 px-2 py-2"
						>
							<!-- 1. Dot Product -->
							<div class="flex flex-col items-center">
								<CircleMatrix
									{T}
									mat={rawQkMat}
									mode="qk"
									{cellSize}
									sankeyRole="initial"
									oncellclick={(r, c) => {
										app.tokenIdx = r;
										app.popover = { type: 'attn-cell', qIdx: r, kIdx: c };
									}}
								/>
								<div class="mt-1.5 text-xs text-gray-500">Dot product</div>
								<div class="mt-1 flex w-full items-center gap-1 px-1 font-mono text-[10px] text-gray-500">
									<span>{qkRange[0].toFixed(0)}</span>
									<div
										class="h-1.5 flex-1 border border-gray-200 bg-gradient-to-r from-white to-purple-700"
									></div>
									<span>{qkRange[1].toFixed(0)}</span>
								</div>
							</div>

							<span class="text-gray-300">→</span>

							<!-- 2. Scaling · Mask -->
							<div class="flex flex-col items-center">
								<CircleMatrix
									{T}
									mat={scoresMat}
									mode="masked"
									{cellSize}
									oncellclick={(r, c) => {
										app.tokenIdx = r;
										app.popover = { type: 'attn-cell', qIdx: r, kIdx: c };
									}}
								/>
								<div class="mt-1.5 text-xs text-gray-500">Scaling · Mask</div>
								<div class="mt-1 flex w-full items-center gap-1 px-1 font-mono text-[10px] text-gray-500">
									<span>-3.0</span>
									<div
										class="h-1.5 flex-1 border border-gray-200 bg-gradient-to-r from-white to-purple-700"
									></div>
									<span>3.0</span>
								</div>
							</div>

							<span class="text-gray-300">→</span>

							<!-- 3. Softmax -->
							<div class="flex flex-col items-center">
								<CircleMatrix
									{T}
									mat={probsMat}
									mode="probs"
									{cellSize}
									sankeyRole="out"
									oncellclick={(r, c) => {
										app.tokenIdx = r;
										app.popover = { type: 'attn-cell', qIdx: r, kIdx: c };
									}}
								/>
								<button
									type="button"
									onclick={() => app.setExpanded(null)}
									class="mt-1.5 flex items-center gap-1 text-xs font-medium text-purple-700 hover:underline"
								>
									<span>Softmax</span>
									<span class="text-[10px] text-gray-400">(收起)</span>
								</button>
								<div class="mt-1 flex w-full items-center gap-1 px-1 font-mono text-[10px] text-gray-500">
									<span>0.0</span>
									<div
										class="h-1.5 flex-1 border border-gray-200 bg-gradient-to-r from-white to-purple-700"
									></div>
									<span>1.0</span>
								</div>
							</div>
						</div>
					{/if}
				</div>

				<!-- Right Inside Head Card: Attention Head Out mini-vector column -->
				<div data-sankey="head-out-box" class="mr-3 flex flex-col gap-1">
					<div class="relative flex flex-col gap-1">
						<div
							class="absolute -top-4 left-1/2 -translate-x-1/2 text-[11px] font-medium text-purple-400"
						>
							Out
						</div>
						{#each app.promptTokens as _, idx (idx)}
							<div class="flex h-[var(--head-vector-height)] items-center">
								<VerticalVector
									sankeyId="head-out"
									vec={sliceTHd(lt?.attn_heads, idx, app.head)}
									scheme="purple"
									bgClass="bg-purple-500"
									sizeClass="x-head"
									dimLabel="attn_out[{idx}] · Head {app.head + 1}/{nH} · vector({hd})"
								/>
							</div>
						{/each}
					</div>
				</div>

				<!-- Bottom-Right Head Stack Pager (exact original "Head 1 of 16 < >" + GQA Shared KV tag!) -->
				<div
					id="tour-head-pager"
					class="absolute right-3 bottom-2 z-30 flex items-center gap-1.5 text-xs text-gray-400 {app.tourHighlightId ===
					'tour-head-pager'
						? 'te-highlight te-pointer-left px-1.5 py-0.5'
						: ''}"
				>
					<span class="font-medium text-gray-500">
						Head {app.head + 1} of {nH}
						<span class="font-mono text-[10.5px] text-teal-600">(共享 KV {app.kvHead + 1}/{nKV})</span>
					</span>
					<button
						type="button"
						onclick={(e) => {
							e.stopPropagation();
							app.setHead(app.head - 1);
						}}
						aria-label="Previous head"
						class="rounded border border-gray-300 bg-white px-1.5 py-0.5 text-gray-500 shadow-2xs hover:border-gray-400 hover:text-gray-800"
					>
						‹
					</button>
					<button
						type="button"
						onclick={(e) => {
							e.stopPropagation();
							app.setHead(app.head + 1);
						}}
						aria-label="Next head"
						class="rounded border border-gray-300 bg-white px-1.5 py-0.5 text-gray-500 shadow-2xs hover:border-gray-400 hover:text-gray-800"
					>
						›
					</button>
				</div>
			</div>
		</div>
	</div>
</div>

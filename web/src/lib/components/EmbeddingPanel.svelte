<script lang="ts">
	import VerticalVector from '#lib/components/common/VerticalVector.svelte';
	import { displayTokenText } from '#lib/format';
	import { row2D } from '#lib/math/fp16';
	import { app } from '#lib/state.svelte';

	let isHovered = $state(false);
	let isExpanded = $derived(app.expandedBlock === 'embedding');
	let embedTv = $derived(app.globalTensors?.embed);
	let d = $derived(app.cfg.hidden_size);
</script>

<!-- svelte-ignore a11y_click_events_have_key_events -->
<!-- svelte-ignore a11y_no_static_element_interactions -->
<div
	id="tour-embedding"
	onclick={(e) => {
		e.stopPropagation();
		if (!isExpanded) app.setExpanded('embedding');
	}}
	class="step relative grid h-full grid-rows-[var(--title-height)_1fr] select-none {isExpanded
		? 'z-40'
		: 'z-20'}"
>
	<!-- Step Title: Embedding [Zoom Icon] -->
	<div class="flex flex-col justify-end pb-3.5 pl-8">
		<button
			id="tour-embedding-title"
			type="button"
			onmouseenter={() => (isHovered = true)}
			onmouseleave={() => (isHovered = false)}
			onclick={(e) => {
				e.stopPropagation();
				app.toggleExpand('embedding');
			}}
			class="relative inline-flex w-max items-center gap-1.5 text-sm font-medium whitespace-nowrap transition {isExpanded
				? 'text-gray-800'
				: 'text-gray-400 hover:text-gray-600'} {app.tourHighlightId === 'tour-embedding-title'
				? 'te-highlight te-pointer-left px-1'
				: ''}"
		>
			<span>Embedding</span>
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
	<div class="relative flex h-fit items-start pl-5">
		<!-- Hover / Tour Dashed Bounding Box -->
		<div
			class="pointer-events-none absolute -top-2 left-6 h-[calc(100%+16px)] w-[calc(100%-20px)] rounded-lg border-2 border-dashed transition-opacity {isHovered &&
			!isExpanded
				? 'border-gray-300 opacity-85'
				: app.tourHighlightId === 'tour-arch-overview'
					? 'te-box-highlight opacity-100'
					: 'border-gray-300 opacity-0'}"
		></div>

		<!-- Token Strings (+ Expanded Details when clicked!) -->
		<div class="flex items-start">
			<!-- Column 1: Token Strings -->
			<div
				class="relative flex w-24 shrink-0 flex-col gap-[var(--vector-gap)] pr-2.5 {app.tourHighlightId ===
				'tour-token-embed'
					? 'te-highlight'
					: ''}"
			>
				{#if isExpanded}
					<div
						class="absolute -top-3 left-0 w-full -translate-y-full text-right text-xs text-gray-400"
					>
						Tokenization
					</div>
				{/if}
				{#each app.promptTokens as tok, idx (idx)}
					<div
						onclick={(e) => {
							e.stopPropagation();
							app.tokenIdx = idx;
						}}
						title="Token #{idx} · id={tok.id} · UTF-8: {tok.bytes}"
						class="flex h-[var(--vector-height)] cursor-pointer items-center justify-end"
					>
						<span
							class="truncate text-[13px] transition {tok.special
								? 'rounded bg-amber-50 px-1 font-mono text-[11px] text-amber-800'
								: idx === app.tokenIdx
									? 'font-medium text-gray-900'
									: 'text-gray-600 hover:text-gray-900'}"
						>
							{displayTokenText(tok.text)}
						</span>
					</div>
				{/each}
			</div>

			<!-- Expanded Detail Columns: Arrow + Token Embedding (Vector + Vocab ID) + No-Positional-Add Callout -->
			{#if isExpanded}
				<div
					class="relative flex flex-col gap-[var(--vector-gap)] px-3 {app.tourHighlightId ===
					'tour-token-embed'
						? 'te-highlight'
						: ''}"
				>
					<div
						class="absolute -top-3 left-0 w-full -translate-y-full text-center text-xs leading-tight text-gray-400"
					>
						Token<br />Embedding
					</div>
					{#each app.promptTokens as tok, idx (idx)}
						<div class="flex h-[var(--vector-height)] items-center gap-2">
							<svg viewBox="0 0 31 9" fill="none" class="w-8 shrink-0 text-gray-300">
								<path
									fill="currentColor"
									d="M30.3886 4.74352C30.5839 4.54826 30.5839 4.23168 30.3886 4.03642L27.2067 0.854435C27.0114 0.659173 26.6948 0.659173 26.4996 0.854435C26.3043 1.0497 26.3043 1.36628 26.4996 1.56154L29.328 4.38997L26.4996 7.2184C26.3043 7.41366 26.3043 7.73024 26.4996 7.9255C26.6948 8.12076 27.0114 8.12076 27.2067 7.9255L30.3886 4.74352ZM0.31958 4.88997H30.0351V3.88997H0.31958V3.88997Z"
								/>
							</svg>
							<VerticalVector
								vec={row2D(embedTv, idx)}
								scheme="gray"
								bgClass="bg-gray-300"
								active={true}
								dimLabel="W_embed[{tok.id}] · vector({d})"
								onclick={(e) => {
									e.stopPropagation();
									app.popover = { type: 'weight', matrix: 'embed' };
								}}
							/>
							<span class="w-14 font-mono text-[11px] text-gray-500 tabular-nums">
								{#if idx === 0}<span class="mr-0.5 text-[10px] text-gray-400">id</span>{/if}{tok.id}
							</span>
						</div>
					{/each}
				</div>

				<!-- Contrast with GPT-2 Positional Encoding: No Pos Add here, moved to RoPE! -->
				<div
					class="relative flex flex-col gap-[var(--vector-gap)] px-3 {app.tourHighlightId ===
					'tour-pos-rope'
						? 'te-highlight'
						: ''}"
				>
					<div
						class="absolute -top-3 left-0 w-full -translate-y-full text-center text-xs leading-tight text-gray-400"
					>
						Positional<br />(RoPE in Attn)
					</div>
					{#each app.promptTokens as _, idx (idx)}
						<div class="flex h-[var(--vector-height)] items-center gap-2 text-xs text-gray-400">
							<span>+</span>
							<button
								type="button"
								onclick={(e) => {
									e.stopPropagation();
									app.popover = { type: 'rope' };
								}}
								title="Qwen3 不在此处加绝对位置向量，而是在每层 Attention 内通过 RoPE 旋转注入位置（点击查看 RoPE）"
								class="flex h-[var(--vector-height)] items-center rounded border border-dashed border-amber-300 bg-amber-50/70 px-1.5 font-mono text-[10px] text-amber-800 hover:bg-amber-100"
							>
								0 (RoPE@{idx})
							</button>
							<span>=</span>
						</div>
					{/each}
				</div>
			{/if}
		</div>

		<!-- Output Embedding Vertical Vector Column (Sankey Anchor: emb-out) -->
		<div class="flex flex-col gap-[var(--vector-gap)] pl-1">
			{#each app.promptTokens as _, idx (idx)}
				<VerticalVector
					sankeyId="emb-out"
					vec={row2D(embedTv, idx)}
					scheme="gray"
					bgClass="bg-gray-300"
					active={app.layer === 0 && (isHovered || isExpanded)}
					dimLabel="embed[{idx}] · vector({d})"
				/>
			{/each}
		</div>
	</div>
</div>

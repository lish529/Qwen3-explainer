<script lang="ts">
	import OperationCol from '#lib/components/common/OperationCol.svelte';
	import VerticalVector from '#lib/components/common/VerticalVector.svelte';
	import { displayTokenText } from '#lib/format';
	import { row2D } from '#lib/math/fp16';
	import { app } from '#lib/state.svelte';

	let isHovered = $state(false);
	let hoverIdx = $state<number | null>(null);

	let lt = $derived(app.layerTensors);
	let d = $derived(app.cfg.hidden_size);
	let f = $derived(app.cfg.intermediate_size);
	let nH = $derived(app.cfg.num_attention_heads);
	let isLastLayer = $derived(app.layer === app.cfg.num_hidden_layers - 1);

	let headSliceTopPct = $derived((app.head / nH) * 100);
	let headSliceHeightPct = $derived(100 / nH);
</script>

<div
	id="tour-mlp"
	class="step relative grid h-full grid-rows-[var(--title-height)_1fr] select-none"
>
	<!-- Step Title -->
	<div
		role="group"
		onmouseenter={() => (isHovered = true)}
		onmouseleave={() => (isHovered = false)}
		class="flex flex-col justify-end pb-3.5 pl-14"
	>
		<div
			class="w-max text-sm font-medium whitespace-nowrap transition {isHovered
				? 'text-gray-700'
				: 'text-gray-400'} {app.tourHighlightId === 'tour-mlp-title' ? 'te-highlight px-1' : ''}"
		>
			MLP <span class="text-xs font-normal text-gray-400">(SwiGLU)</span>
		</div>
	</div>

	<!-- Content Grid: Initial (o_proj + Res + RMSNorm) -> 3x SwiGLU Mid (Gate / Up) -> SiLU⊙ + Down + Res -> Out -->
	<div class="relative flex h-fit items-start justify-between pr-3 pl-14">
		<div
			class="pointer-events-none absolute -top-2 left-11 h-[calc(100%+16px)] w-[calc(100%-44px)] rounded-lg border-2 border-dashed border-gray-300 transition-opacity {isHovered
				? 'opacity-80'
				: 'opacity-0'}"
		></div>

		<!-- Column 1: Projected Attention Output + Residual End + MLP Residual Start + Post-Attn RMSNorm -->
		<div class="flex items-start">
			<div class="flex flex-col gap-[var(--vector-gap)]">
				{#each app.promptTokens as tok, idx (idx)}
					<div
						onmouseenter={() => (hoverIdx = idx)}
						onmouseleave={() => (hoverIdx = null)}
						role="group"
						class="relative flex h-[var(--vector-height)] items-center"
					>
						<span
							class="pointer-events-none absolute right-full mr-2 max-w-[54px] truncate text-right text-xs text-gray-500"
						>
							{displayTokenText(tok.text)}
						</span>
						<VerticalVector
							sankeyId="mlp-in"
							vec={row2D(lt?.o_proj, idx)}
							scheme="purple"
							bgClass="bg-purple-200"
							active={hoverIdx === idx}
							dimLabel="o_proj[{idx}] · vector({d})"
						>
							<div
								data-sankey="mlp-in-slice"
								style="top: {headSliceTopPct}%; height: {headSliceHeightPct}%;"
								class="pointer-events-none absolute inset-x-0 bg-purple-400"
							></div>
						</VerticalVector>
					</div>
				{/each}
			</div>

			<div class="ml-1 flex items-start">
				<OperationCol
					type="residual-end"
					residualGroup="attn"
					highlightId="op-attn-res-end"
				/>
				<OperationCol
					type="residual-start"
					residualGroup="mlp"
					highlightId="op-mlp-res-start"
				/>
				<OperationCol
					type="rmsnorm"
					label="RMSNorm"
					onclick={() => (app.popover = { type: 'rmsnorm', target: 'post_attn' })}
				/>
			</div>
		</div>

		<!-- Column 2: 3x Expanded SwiGLU Hidden State (3072 in 0.6B / 6144 in 1.7B) + SiLU ⊙ Gate -->
		<div class="mx-6 flex items-start">
			<div class="flex flex-col gap-[var(--vector-gap)]">
				{#each app.promptTokens as _, idx (idx)}
					<VerticalVector
						sankeyId="mlp-mid"
						vec={row2D(lt?.act, idx)}
						scheme="indigo"
						bgClass="bg-indigo-200/85"
						sizeClass="x3"
						dimLabel="SwiGLU SiLU(gate)⊙up[{idx}] · vector({f})"
						onclick={(e) => {
							e.stopPropagation();
							app.tokenIdx = idx;
							app.popover = { type: 'swiglu' };
						}}
					/>
				{/each}
			</div>

			<div class="ml-1">
				<OperationCol
					type="swiglu-act"
					tall={true}
					label="SiLU ⊙"
					onclick={() => (app.popover = { type: 'swiglu' })}
				/>
			</div>
		</div>

		<!-- Column 3: Residual End + MLP Output Vector (resid_out) -->
		<div class="flex items-start">
			<OperationCol type="residual-end" residualGroup="mlp" highlightId="op-mlp-res-end" />
			{#if isLastLayer}
				<OperationCol
					type="rmsnorm"
					label="Final RMSNorm"
					onclick={() => (app.popover = { type: 'rmsnorm', target: 'final' })}
				/>
			{/if}

			<div class="ml-0.5 flex flex-col gap-[var(--vector-gap)]">
				{#each app.promptTokens as tok, idx (idx)}
					<div class="relative flex h-[var(--vector-height)] items-center">
						{#if idx === app.seqLen - 1}
							<span
								class="pointer-events-none absolute right-full mr-5 max-w-[54px] truncate text-right text-xs text-gray-500"
							>
								{displayTokenText(tok.text)}
							</span>
						{/if}
						<VerticalVector
							sankeyId="mlp-out"
							vec={row2D(lt?.resid_out, idx)}
							scheme="blue"
							bgClass="bg-blue-200"
							dimLabel="resid_out[{idx}] (L{app.layer + 1}) · vector({d})"
						/>
					</div>
				{/each}
			</div>
		</div>
	</div>
</div>

<script lang="ts">
	import OperationCol from '#lib/components/common/OperationCol.svelte';
	import VerticalVector from '#lib/components/common/VerticalVector.svelte';
	import { row2D } from '#lib/math/fp16';
	import { app } from '#lib/state.svelte';

	let hoverIdx = $state<number | null>(null);
	let lt = $derived(app.layerTensors);
	let embedTv = $derived(app.globalTensors?.embed);
	let d = $derived(app.cfg.hidden_size);
	let hd = $derived(app.cfg.head_dim);
	let nH = $derived(app.cfg.num_attention_heads);
	let nKV = $derived(app.cfg.num_key_value_heads);

	// Position of active Q head slice (out of 16) and shared KV head slice (out of 8)
	let qSliceTopPct = $derived((app.head / nH) * 100);
	let qSliceHeightPct = $derived(100 / nH);
	let qSibTopPct = $derived((app.siblingHead / nH) * 100);

	let kvSliceTopPct = $derived((app.kvHead / nKV) * 100);
	let kvSliceHeightPct = $derived(100 / nKV);

	function tokenQAll(t: number): Float32Array {
		const tv = lt?.q;
		if (!tv) return new Float32Array(0);
		const stride = nH * hd;
		return tv.data.subarray(t * stride, (t + 1) * stride);
	}
	function tokenKAll(t: number): Float32Array {
		const tv = lt?.k;
		if (!tv) return new Float32Array(0);
		const stride = nKV * hd;
		return tv.data.subarray(t * stride, (t + 1) * stride);
	}
	function tokenVAll(t: number): Float32Array {
		const tv = lt?.v;
		if (!tv) return new Float32Array(0);
		const stride = nKV * hd;
		return tv.data.subarray(t * stride, (t + 1) * stride);
	}
</script>

<div class="step relative grid h-full grid-rows-[var(--title-height)_1fr] select-none">
	<div class="pb-3.5"></div>

	<div class="relative grid h-fit grid-cols-[1fr_1fr] items-start">
		<!-- Left: Block Start Vector Column + Residual Start + RMSNorm -->
		<div
			id="tour-block-start"
			class="relative flex items-start {app.layer === 0 ? 'pl-1' : 'pl-6'}"
		>
			<div class="flex flex-col gap-[var(--vector-gap)]">
				{#each app.promptTokens as _, idx (idx)}
					<VerticalVector
						sankeyId="qkv-in"
						vec={app.layer === 0 ? row2D(embedTv, idx) : row2D(lt?.attn_norm, idx)}
						scheme={app.layer === 0 ? 'gray' : 'blue'}
						bgClass={app.layer === 0 ? 'bg-gray-300' : 'bg-blue-200'}
						dimLabel="x_in[{idx}] · vector({d})"
					/>
				{/each}
			</div>

			<div class="ml-1 flex items-start">
				<OperationCol
					type="residual-start"
					residualGroup="attn"
					highlightId="op-attn-res-start"
				/>
				<OperationCol
					type="rmsnorm"
					label="RMSNorm"
					highlightId="op-attn-rmsnorm"
					onclick={() => (app.popover = { type: 'rmsnorm', target: 'input' })}
				/>
			</div>
		</div>

		<!-- Right: Asymmetric GQA Q (16 heads) / K (8 heads) / V (8 heads) Stacked x3 Vectors -->
		<div
			id="tour-qkv-col"
			class="relative flex flex-col items-end gap-[var(--vector-gap)] pr-2 {app.tourHighlightId ===
			'tour-qkv-col'
				? 'te-pointer-up'
				: ''}"
		>
			{#each app.promptTokens as _, idx (idx)}
				<!-- svelte-ignore a11y_no_static_element_interactions -->
				<!-- svelte-ignore a11y_click_events_have_key_events -->
				<div
					data-sankey="qkv-stack"
					onmouseenter={() => (hoverIdx = idx)}
					onmouseleave={() => (hoverIdx = null)}
					onclick={(e) => {
						e.stopPropagation();
						app.tokenIdx = idx;
						app.popover = { type: 'weight', matrix: 'q_proj' };
					}}
					title="GQA 投影: Q({nH * hd}d, 16头) + K({nKV * hd}d, 8头) + V({nKV * hd}d, 8头)（点击查看矩阵乘法）"
					class="te-vector x3 flex cursor-pointer flex-col"
				>
					<!-- Q Sub-vector (50% height in 2:1:1 GQA ratio!) -->
					<div
						data-sankey="qkv-q-full"
						class="relative flex basis-1/2 flex-col overflow-hidden bg-blue-300/85"
					>
						<VerticalVector
							vec={tokenQAll(idx)}
							scheme="blue"
							bgClass="bg-blue-300"
							sizeClass="!w-full !h-full"
							active={hoverIdx === idx}
						/>
						<!-- Twin GQA sibling Q head subtle marker -->
						<div
							style="top: {qSibTopPct}%; height: {qSliceHeightPct}%;"
							class="pointer-events-none absolute inset-x-0 bg-blue-400/55"
						></div>
						<!-- Active Q head cursor slice -->
						<div
							data-sankey="qkv-q-slice"
							style="top: {qSliceTopPct}%; height: {qSliceHeightPct}%;"
							class="pointer-events-none absolute inset-x-0 bg-blue-600"
						></div>
						{#if hoverIdx !== idx}
							<span
								class="pointer-events-none absolute inset-0 flex items-center justify-center text-[10px] font-bold text-blue-700/55"
							>
								Q
							</span>
						{/if}
					</div>

					<!-- K Sub-vector (25% height: 8 KV heads = half of Q!) -->
					<div
						data-sankey="qkv-k-full"
						class="relative flex basis-1/4 flex-col overflow-hidden border-t border-white/40 bg-red-300/85"
					>
						<VerticalVector
							vec={tokenKAll(idx)}
							scheme="red"
							bgClass="bg-red-300"
							sizeClass="!w-full !h-full"
							active={hoverIdx === idx}
						/>
						<div
							data-sankey="qkv-k-slice"
							style="top: {kvSliceTopPct}%; height: {kvSliceHeightPct}%;"
							class="pointer-events-none absolute inset-x-0 bg-red-600"
						></div>
						{#if hoverIdx !== idx}
							<span
								class="pointer-events-none absolute inset-0 flex items-center justify-center text-[9px] font-bold text-red-700/55"
							>
								K
							</span>
						{/if}
					</div>

					<!-- V Sub-vector (25% height: 8 KV heads) -->
					<div
						data-sankey="qkv-v-full"
						class="relative flex basis-1/4 flex-col overflow-hidden border-t border-white/40 bg-green-300/85"
					>
						<VerticalVector
							vec={tokenVAll(idx)}
							scheme="green"
							bgClass="bg-green-300"
							sizeClass="!w-full !h-full"
							active={hoverIdx === idx}
						/>
						<div
							data-sankey="qkv-v-slice"
							style="top: {kvSliceTopPct}%; height: {kvSliceHeightPct}%;"
							class="pointer-events-none absolute inset-x-0 bg-green-600"
						></div>
						{#if hoverIdx !== idx}
							<span
								class="pointer-events-none absolute inset-0 flex items-center justify-center text-[9px] font-bold text-green-700/55"
							>
								V
							</span>
						{/if}
					</div>
				</div>
			{/each}
		</div>
	</div>
</div>

<script lang="ts">
	import { app } from '#lib/state.svelte';

	let {
		T,
		mat,
		mode = 'probs',
		cellSize = 18,
		gap = 3,
		sankeyRole = '',
		oncellclick
	}: {
		T: number;
		mat: Float32Array;
		mode?: 'qk' | 'masked' | 'probs';
		cellSize?: number;
		gap?: number;
		sankeyRole?: '' | 'initial' | 'out' | 'both';
		oncellclick?: (r: number, c: number, e: MouseEvent) => void;
	} = $props();

	let hoverInfo = $state<{ r: number; c: number; val: number; x: number; y: number } | null>(null);

	let svgDim = $derived(Math.max(16, T * cellSize + Math.max(0, T - 1) * gap));

	let domain = $derived.by((): [number, number] => {
		if (mode === 'probs') return [0, 1];
		if (mode === 'masked') return [-3, 3];
		let mn = Infinity;
		let mx = -Infinity;
		for (let i = 0; i < T * T; i++) {
			const v = mat[i];
			if (Number.isFinite(v)) {
				if (v < mn) mn = v;
				if (v > mx) mx = v;
			}
		}
		if (!Number.isFinite(mn)) return [-5, 5];
		return [mn, Math.max(mn + 1e-3, mx)];
	});

	function circleFill(val: number, maskedOut: boolean): string {
		if (maskedOut || !Number.isFinite(val)) return '#f9fafb';
		const [d0, d1] = domain;
		const t = Math.max(0, Math.min(1, (val - d0) / Math.max(1e-5, d1 - d0)));
		// Smooth white -> purple-700 (#6d28d9) just like original Transformer Explainer!
		const r = Math.round(255 + (109 - 255) * t);
		const g = Math.round(255 + (40 - 255) * t);
		const b = Math.round(255 + (217 - 255) * t);
		return `rgb(${r}, ${g}, ${b})`;
	}
</script>

<svg
	role="img"
	aria-label="Attention matrix"
	width={svgDim}
	height={svgDim}
	data-sankey={sankeyRole === 'out' || sankeyRole === 'both' ? 'attn-matrix-out' : undefined}
	class="overflow-visible select-none"
	onmouseleave={() => {
		hoverInfo = null;
		app.hoveredMatrixCell = { row: null, col: null };
	}}
>
	{#each Array.from({ length: T }, (_, r) => r) as r (r)}
		<g
			data-sankey={sankeyRole === 'initial' || sankeyRole === 'both'
				? `attn-row-${r}`
				: undefined}
			transform="translate(0, {r * (cellSize + gap)})"
		>
			{#each Array.from({ length: T }, (_, c) => c) as c (c)}
				{@const maskedOut = mode !== 'qk' && c > r}
				{@const rawVal = mat[r * T + c] ?? 0}
				{@const isHov = app.hoveredMatrixCell.row === r && app.hoveredMatrixCell.col === c}
				<!-- svelte-ignore a11y_click_events_have_key_events -->
				<!-- svelte-ignore a11y_no_static_element_interactions -->
				<circle
					data-sankey={r === T - 1 && (sankeyRole === 'initial' || sankeyRole === 'both')
						? `attn-col-${c}`
						: undefined}
					cx={c * (cellSize + gap) + cellSize / 2}
					cy={cellSize / 2}
					r={cellSize / 2}
					fill={circleFill(rawVal, maskedOut)}
					stroke={maskedOut ? '#f3f4f6' : isHov ? '#6b7280' : '#e5e7eb'}
					stroke-width={isHov ? 1.6 : 0.9}
					stroke-dasharray={maskedOut ? '2 2' : undefined}
					class={maskedOut ? 'cursor-default' : 'cursor-pointer'}
					onmouseenter={(e) => {
						app.hoveredMatrixCell = { row: r, col: c };
						if (!maskedOut) {
							hoverInfo = { r, c, val: rawVal, x: e.clientX, y: e.clientY };
						} else {
							hoverInfo = null;
						}
					}}
					onmousemove={(e) => {
						if (hoverInfo) hoverInfo = { ...hoverInfo, x: e.clientX, y: e.clientY };
					}}
					onclick={(e) => {
						if (oncellclick) {
							e.stopPropagation();
							oncellclick(r, c, e);
						}
					}}
				/>
			{/each}
		</g>
	{/each}
</svg>

{#if hoverInfo}
	<div
		style="left: {hoverInfo.x + 12}px; top: {hoverInfo.y - 14}px;"
		class="pointer-events-none fixed z-[130] rounded border border-gray-200 bg-white px-2 py-0.5 font-mono text-xs text-gray-700 shadow-md"
	>
		{hoverInfo.val.toFixed(2)}
	</div>
{/if}

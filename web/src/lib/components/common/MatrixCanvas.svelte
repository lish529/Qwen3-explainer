<script lang="ts">
	import { divergingRgb, fmtFloat } from '#lib/format';

	let {
		data,
		rows,
		cols,
		width = 160,
		height = 160,
		absmax = 0,
		fullShape = null
	}: {
		data: Float32Array;
		rows: number;
		cols: number;
		width?: number;
		height?: number;
		absmax?: number;
		fullShape?: number[] | null;
	} = $props();

	let canvas = $state<HTMLCanvasElement | null>(null);
	let hoverInfo = $state<{ r: number; c: number; val: number } | null>(null);

	$effect(() => {
		if (!canvas || !data || !rows || !cols) return;
		const ctx = canvas.getContext('2d');
		if (!ctx) return;

		const img = ctx.createImageData(cols, rows);
		const px = img.data;
		let peak = absmax;
		if (!peak || peak <= 0) {
			for (let i = 0; i < data.length; i++) {
				const a = Math.abs(data[i]);
				if (a > peak) peak = a;
			}
			peak = Math.max(peak * 0.75, 1e-5);
		}
		for (let i = 0; i < rows * cols; i++) {
			const [r, g, b] = divergingRgb(data[i] / peak);
			const p = i * 4;
			px[p] = r;
			px[p + 1] = g;
			px[p + 2] = b;
			px[p + 3] = 255;
		}
		ctx.imageSmoothingEnabled = false;
		ctx.putImageData(img, 0, 0);
	});

	function onMove(e: MouseEvent) {
		if (!canvas || !rows || !cols) return;
		const rect = canvas.getBoundingClientRect();
		const c = Math.max(0, Math.min(cols - 1, Math.floor(((e.clientX - rect.left) / rect.width) * cols)));
		const r = Math.max(0, Math.min(rows - 1, Math.floor(((e.clientY - rect.top) / rect.height) * rows)));
		const realR = fullShape ? Math.round((r / Math.max(1, rows - 1)) * (fullShape[0] - 1)) : r;
		const realC = fullShape ? Math.round((c / Math.max(1, cols - 1)) * (fullShape[1] - 1)) : c;
		hoverInfo = { r: realR, c: realC, val: data[r * cols + c] };
	}
</script>

<div class="relative inline-block">
	<canvas
		bind:this={canvas}
		width={cols}
		height={rows}
		onmousemove={onMove}
		onmouseleave={() => (hoverInfo = null)}
		style="width: {width}px; height: {height}px; image-rendering: pixelated;"
		class="rounded-md border border-slate-300 shadow-inner"
	></canvas>
	{#if hoverInfo}
		<div
			class="pointer-events-none absolute -top-8 left-1/2 z-30 -translate-x-1/2 rounded bg-slate-900 px-2 py-0.5 font-mono text-[10px] whitespace-nowrap text-white shadow"
		>
			W[{hoverInfo.r}, {hoverInfo.c}] = {fmtFloat(hoverInfo.val, 5)}
		</div>
	{/if}
</div>

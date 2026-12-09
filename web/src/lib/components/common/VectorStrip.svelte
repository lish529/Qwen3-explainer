<script lang="ts">
	import { divergingRgb, fmtFloat } from '#lib/format';
	import { vecStats } from '#lib/math/fp16';

	let {
		vec,
		width = 96,
		height = 18,
		absmax = 0,
		label = '',
		selected = false,
		showNorm = false,
		onclick
	}: {
		vec: Float32Array;
		width?: number;
		height?: number;
		absmax?: number;
		label?: string;
		selected?: boolean;
		showNorm?: boolean;
		onclick?: () => void;
	} = $props();

	let canvas = $state<HTMLCanvasElement | null>(null);
	let hoverDim = $state<number | null>(null);
	let hoverVal = $state<number>(0);

	let stats = $derived(vecStats(vec));

	$effect(() => {
		if (!canvas || !vec || vec.length === 0) return;
		const ctx = canvas.getContext('2d');
		if (!ctx) return;

		const W = width;
		const H = height;
		const img = ctx.createImageData(W, H);
		const data = img.data;
		const n = vec.length;

		let scale = absmax;
		if (!scale || scale <= 0) {
			scale = Math.max(Math.abs(stats.min), Math.abs(stats.max), 1e-5) * 0.85;
		}

		for (let x = 0; x < W; x++) {
			const i0 = Math.floor((x * n) / W);
			const i1 = Math.max(i0 + 1, Math.floor(((x + 1) * n) / W));
			// Preserve extrema in each pixel bucket so sparse activation spikes stay visible!
			let peak = 0;
			for (let i = i0; i < i1 && i < n; i++) {
				if (Math.abs(vec[i]) > Math.abs(peak)) peak = vec[i];
			}
			const [r, g, b] = divergingRgb(peak / scale);
			for (let y = 0; y < H; y++) {
				const p = (y * W + x) * 4;
				data[p] = r;
				data[p + 1] = g;
				data[p + 2] = b;
				data[p + 3] = 255;
			}
		}
		ctx.putImageData(img, 0, 0);
	});

	function handleMove(e: MouseEvent) {
		if (!canvas || !vec.length) return;
		const rect = canvas.getBoundingClientRect();
		const ratio = Math.max(0, Math.min(0.9999, (e.clientX - rect.left) / rect.width));
		const idx = Math.floor(ratio * vec.length);
		hoverDim = idx;
		hoverVal = vec[idx];
	}
</script>

<div class="group relative inline-flex items-center gap-1.5">
	<button
		type="button"
		onclick={() => onclick?.()}
		onmousemove={handleMove}
		onmouseleave={() => (hoverDim = null)}
		class="relative overflow-hidden rounded border transition-all {selected
			? 'border-indigo-600 ring-2 ring-indigo-500/25'
			: 'border-slate-300/90 hover:border-indigo-400'} {onclick ? 'cursor-pointer' : 'cursor-crosshair'}"
		style="width: {width}px; height: {height}px;"
		aria-label={label || `Vector (${vec.length} dims)`}
	>
		<canvas bind:this={canvas} {width} {height} class="block h-full w-full"></canvas>
	</button>

	{#if showNorm}
		<span class="font-mono text-[10px] text-slate-500 tabular-nums" title="L2 范数 / RMS">
			‖{fmtFloat(stats.l2, 1)}‖
		</span>
	{/if}

	{#if hoverDim !== null}
		<div
			class="pointer-events-none absolute -top-9 left-1/2 z-40 -translate-x-1/2 rounded bg-slate-900/95 px-2 py-1 font-mono text-[10px] whitespace-nowrap text-white shadow-lg"
		>
			{#if label}<span class="text-indigo-300">{label}</span> · {/if}dim[{hoverDim}/{vec.length}] =
			<span class={hoverVal >= 0 ? 'text-rose-300' : 'text-sky-300'}>{fmtFloat(hoverVal, 4)}</span>
			· RMS {fmtFloat(stats.rms, 3)}
		</div>
	{/if}
</div>

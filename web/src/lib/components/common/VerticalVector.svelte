<script lang="ts">
	import { fmtFloat } from '#lib/format';
	import { vecStats } from '#lib/math/fp16';

	type ColorScheme = 'gray' | 'blue' | 'red' | 'green' | 'purple' | 'indigo' | 'diverging';

	let {
		vec = null,
		scheme = 'gray',
		bgClass = 'bg-gray-300',
		sizeClass = '',
		active = false,
		dimLabel = '',
		sankeyId = '',
		children,
		onclick
	}: {
		vec?: Float32Array | null;
		scheme?: ColorScheme;
		bgClass?: string;
		sizeClass?: string;
		active?: boolean;
		dimLabel?: string;
		sankeyId?: string;
		children?: import('svelte').Snippet;
		onclick?: (e: MouseEvent) => void;
	} = $props();

	let canvas = $state<HTMLCanvasElement | null>(null);
	let hovered = $state(false);
	let tipPos = $state({ x: 0, y: 0 });

	const PALETTES: Record<Exclude<ColorScheme, 'diverging'>, [[number, number, number], [number, number, number]]> = {
		gray: [
			[243, 244, 246],
			[107, 114, 128]
		],
		blue: [
			[219, 234, 254],
			[37, 99, 235]
		],
		red: [
			[254, 226, 226],
			[220, 38, 38]
		],
		green: [
			[220, 252, 231],
			[22, 163, 74]
		],
		purple: [
			[243, 232, 255],
			[147, 51, 234]
		],
		indigo: [
			[224, 231, 255],
			[79, 70, 229]
		]
	};

	$effect(() => {
		if (!canvas || !vec || vec.length === 0) return;
		const parent = canvas.parentElement;
		const h = Math.max(12, parent?.clientHeight || 24);
		const w = Math.max(8, parent?.clientWidth || 12);
		const dpr = 2;
		canvas.width = w * dpr;
		canvas.height = h * dpr;

		const ctx = canvas.getContext('2d');
		if (!ctx) return;

		let peak = 1e-5;
		for (let i = 0; i < vec.length; i++) {
			const a = Math.abs(vec[i]);
			if (a > peak) peak = a;
		}
		peak *= 0.8;

		const rows = h * dpr;
		for (let r = 0; r < rows; r++) {
			const idx = Math.min(vec.length - 1, Math.floor((r / rows) * vec.length));
			const v = vec[idx];
			let cr: number, cg: number, cb: number;
			if (scheme === 'diverging') {
				const u = Math.max(-1, Math.min(1, v / peak));
				if (u >= 0) {
					cr = Math.round(255 + (239 - 255) * u);
					cg = Math.round(255 + (68 - 255) * u);
					cb = Math.round(255 + (68 - 255) * u);
				} else {
					const t = -u;
					cr = Math.round(255 + (59 - 255) * t);
					cg = Math.round(255 + (130 - 255) * t);
					cb = Math.round(255 + (246 - 255) * t);
				}
			} else {
				const [c0, c1] = PALETTES[scheme];
				const t = Math.max(0, Math.min(1, (v / peak + 1) * 0.5));
				cr = Math.round(c0[0] + (c1[0] - c0[0]) * t);
				cg = Math.round(c0[1] + (c1[1] - c0[1]) * t);
				cb = Math.round(c0[2] + (c1[2] - c0[2]) * t);
			}
			ctx.fillStyle = `rgb(${cr},${cg},${cb})`;
			ctx.fillRect(0, r, w * dpr, 1);
		}
	});

	let st = $derived(hovered && vec && vec.length ? vecStats(vec) : null);
</script>

<!-- svelte-ignore a11y_click_events_have_key_events -->
<!-- svelte-ignore a11y_no_static_element_interactions -->
<div
	data-sankey={sankeyId || undefined}
	onmouseenter={(e) => {
		hovered = true;
		tipPos = { x: e.clientX, y: e.clientY };
	}}
	onmousemove={(e) => {
		tipPos = { x: e.clientX, y: e.clientY };
	}}
	onmouseleave={() => {
		hovered = false;
	}}
	onclick={(e) => onclick?.(e)}
	class="te-vector {bgClass} {sizeClass} {onclick ? 'cursor-pointer' : ''}"
>
	{#if vec && vec.length}
		<canvas
			bind:this={canvas}
			class="pointer-events-none absolute inset-0 block h-full w-full transition-opacity duration-150 {active ||
			hovered
				? 'opacity-100'
				: 'opacity-0'}"
		></canvas>
	{/if}
	{#if children}
		{@render children()}
	{/if}
</div>

{#if hovered && dimLabel}
	<div
		style="left: {tipPos.x + 12}px; top: {tipPos.y - 10}px;"
		class="pointer-events-none fixed z-[120] rounded border border-gray-200 bg-white px-2 py-1 font-mono text-[11px] font-light whitespace-nowrap text-gray-600 shadow-md"
	>
		{dimLabel}{#if st}
			<span class="ml-1 text-gray-400">· RMS {fmtFloat(st.rms, 2)}</span>
		{/if}
	</div>
{/if}

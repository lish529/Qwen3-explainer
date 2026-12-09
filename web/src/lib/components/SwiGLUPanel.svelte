<script lang="ts">
	import Katex from '#lib/components/common/Katex.svelte';
	import VectorStrip from '#lib/components/common/VectorStrip.svelte';
	import { displayTokenText, fmtFloat, fmtParams } from '#lib/format';
	import { row2D } from '#lib/math/fp16';
	import { SiLU } from '#lib/math/sampling';
	import { app } from '#lib/state.svelte';

	let lt = $derived(app.layerTensors);
	let T = $derived(app.seqLen);
	let d = $derived(app.cfg.hidden_size);
	let f = $derived(app.cfg.intermediate_size);

	let gateVec = $derived(row2D(lt?.gate, app.tokenIdx));
	let upVec = $derived(row2D(lt?.up, app.tokenIdx));
	let actVec = $derived(row2D(lt?.act, app.tokenIdx));

	// Top-4 activated SwiGLU intermediate channels for selected token
	let topNeurons = $derived.by(() => {
		if (!actVec.length) return [];
		const best: { idx: number; g: number; u: number; a: number }[] = [];
		for (let i = 0; i < actVec.length; i++) {
			const a = actVec[i];
			if (best.length < 4 || Math.abs(a) > Math.abs(best[best.length - 1].a)) {
				best.push({ idx: i, g: gateVec[i] ?? 0, u: upVec[i] ?? 0, a });
				best.sort((x, y) => Math.abs(y.a) - Math.abs(x.a));
				if (best.length > 4) best.pop();
			}
		}
		return best;
	});

	// SVG SiLU curve path for x in [-4, 4]
	const siluPath = (() => {
		const pts: string[] = [];
		for (let s = 0; s <= 60; s++) {
			const x = -4 + (8 * s) / 60;
			const y = SiLU(x);
			const px = ((x + 4) / 8) * 160;
			const py = 54 - ((y + 0.4) / 4.5) * 48;
			pts.push(`${s === 0 ? 'M' : 'L'} ${px.toFixed(1)} ${py.toFixed(1)}`);
		}
		return pts.join(' ');
	})();
</script>

<section
	id="tour-swiglu"
	class="flex w-[320px] shrink-0 flex-col rounded-2xl border border-teal-200/85 bg-gradient-to-b from-teal-50/35 to-white p-3.5 shadow-xs"
>
	<!-- Header -->
	<div class="mb-2 flex items-start justify-between gap-2">
		<div>
			<div class="flex items-center gap-1.5">
				<span
					class="rounded-md bg-teal-600 px-2 py-0.5 font-mono text-[11px] font-bold text-white"
				>
					SwiGLU MLP
				</span>
				<h3 class="text-sm font-bold text-slate-900">门控前馈网络</h3>
			</div>
			<p class="mt-0.5 text-[11px] text-slate-500">
				双分支门控 {d} → {f}（3× 扩展，无偏置）→ {d}
			</p>
		</div>

		<button
			type="button"
			onclick={() => (app.popover = { type: 'rmsnorm', target: 'post_attn' })}
			class="rounded-lg border border-slate-200 bg-white px-2 py-1 text-[10px] font-semibold text-slate-700 shadow-2xs hover:border-teal-400 hover:text-teal-800"
		>
			Post-RMSNorm
		</button>
	</div>

	<!-- Residual Highway -->
	<div
		class="mb-2.5 flex items-center justify-between rounded-lg border border-dashed border-slate-300 bg-slate-50/80 px-2.5 py-1 font-mono text-[10px] text-slate-600"
	>
		<span>x_mid [{T},{d}]</span>
		<span class="text-slate-400">═══ 残差直通 ═══▶</span>
		<span class="font-semibold text-teal-800">⊕ x_out</span>
	</div>

	<!-- Formula Banner -->
	<button
		type="button"
		onclick={() => (app.popover = { type: 'swiglu' })}
		class="mb-2.5 flex items-center justify-between rounded-xl border border-teal-200/80 bg-white px-2.5 py-1.5 text-left shadow-2xs transition hover:border-teal-400"
	>
		<Katex
			math={'\\text{MLP}(h) = W_{\\text{down}}\\big(\\text{SiLU}(W_{\\text{gate}}h) \\odot W_{\\text{up}}h\\big)'}
			class="text-[11px]"
		/>
		<span class="ml-1 shrink-0 font-mono text-[10px] font-semibold text-teal-700">放大 →</span>
	</button>

	<!-- Dual Branch Gate & Up Weight Buttons -->
	<div class="mb-2.5 grid grid-cols-3 gap-1.5 text-center">
		<button
			type="button"
			onclick={() => (app.popover = { type: 'weight', matrix: 'gate_proj' })}
			class="rounded-lg border border-amber-200 bg-amber-50/80 p-1.5 transition hover:bg-amber-100"
		>
			<div class="font-mono text-[10px] font-bold text-amber-900">W_gate</div>
			<div class="font-mono text-[9px] text-amber-700">{d}→{f}</div>
			<div class="font-mono text-[9px] text-slate-500">{fmtParams(d * f)}</div>
		</button>

		<button
			type="button"
			onclick={() => (app.popover = { type: 'weight', matrix: 'up_proj' })}
			class="rounded-lg border border-teal-200 bg-teal-50/80 p-1.5 transition hover:bg-teal-100"
		>
			<div class="font-mono text-[10px] font-bold text-teal-900">W_up</div>
			<div class="font-mono text-[9px] text-teal-700">{d}→{f}</div>
			<div class="font-mono text-[9px] text-slate-500">{fmtParams(d * f)}</div>
		</button>

		<button
			type="button"
			onclick={() => (app.popover = { type: 'weight', matrix: 'down_proj' })}
			class="rounded-lg border border-indigo-200 bg-indigo-50/80 p-1.5 transition hover:bg-indigo-100"
		>
			<div class="font-mono text-[10px] font-bold text-indigo-900">W_down</div>
			<div class="font-mono text-[9px] text-indigo-700">{f}→{d}</div>
			<div class="font-mono text-[9px] text-slate-500">{fmtParams(f * d)}</div>
		</button>
	</div>

	<!-- Selected Token Vectors Through SwiGLU -->
	<div class="mb-2.5 rounded-xl border border-slate-200/90 bg-white p-2.5">
		<div class="mb-1.5 flex items-center justify-between text-[11px]">
			<span class="font-bold text-slate-800">
				Token #{app.tokenIdx}「{displayTokenText(app.promptTokens[app.tokenIdx]?.text ?? '')}」激活流
			</span>
			<span class="font-mono text-[10px] text-slate-400">{f} 神经元</span>
		</div>

		<div class="space-y-1.5">
			<div class="flex items-center justify-between gap-1">
				<span class="font-mono text-[10px] text-slate-600">mlp_norm</span>
				<VectorStrip vec={row2D(lt?.mlp_norm, app.tokenIdx)} width={132} height={13} showNorm={true} />
			</div>
			<div class="flex items-center justify-between gap-1">
				<span class="font-mono text-[10px] text-amber-800">gate ({f})</span>
				<VectorStrip vec={gateVec} width={132} height={13} label="gate" showNorm={true} />
			</div>
			<div class="flex items-center justify-between gap-1">
				<span class="font-mono text-[10px] text-teal-800">up ({f})</span>
				<VectorStrip vec={upVec} width={132} height={13} label="up" showNorm={true} />
			</div>
			<div class="flex items-center justify-between gap-1">
				<span class="font-mono text-[10px] font-semibold text-rose-700">SiLU⊙up</span>
				<VectorStrip
					vec={actVec}
					width={132}
					height={14}
					label="act"
					showNorm={true}
					onclick={() => (app.popover = { type: 'swiglu' })}
				/>
			</div>
			<div class="flex items-center justify-between gap-1 border-t border-slate-100 pt-1">
				<span class="font-mono text-[10px] font-bold text-slate-900">⊕ resid_out</span>
				<VectorStrip
					vec={row2D(lt?.resid_out, app.tokenIdx)}
					width={132}
					height={15}
					label="resid_out"
					showNorm={true}
				/>
			</div>
		</div>
	</div>

	<!-- Mini Live SiLU Curve + Top-4 Active Neurons -->
	<div class="rounded-xl border border-slate-200/80 bg-slate-50/80 p-2">
		<div class="mb-1 flex items-center justify-between">
			<span class="text-[10px] font-bold text-slate-700">SiLU(x)=x·σ(x) 与最活跃神经元</span>
			<button
				type="button"
				onclick={() => (app.popover = { type: 'swiglu' })}
				class="font-mono text-[10px] text-teal-700 hover:underline"
			>
				交互曲线 →
			</button>
		</div>

		<div class="flex items-center gap-2">
			<svg viewBox="0 0 160 60" class="h-14 w-28 shrink-0 rounded border border-slate-200 bg-white">
				<line x1="0" y1="49.7" x2="160" y2="49.7" stroke="#e2e8f0" stroke-width="1" />
				<line x1="80" y1="0" x2="80" y2="60" stroke="#e2e8f0" stroke-width="1" />
				<path d={siluPath} fill="none" stroke="#0d9488" stroke-width="2" />
				{#each topNeurons as n (n.idx)}
					{@const cx = Math.max(4, Math.min(156, ((n.g + 4) / 8) * 160))}
					{@const cy = Math.max(4, Math.min(56, 54 - ((SiLU(n.g) + 0.4) / 4.5) * 48))}
					<circle {cx} {cy} r="3" fill="#e11d48" />
				{/each}
			</svg>

			<div class="min-w-0 flex-1 space-y-0.5 font-mono text-[9.5px]">
				{#each topNeurons as n (n.idx)}
					<div class="flex items-center justify-between truncate text-slate-600">
						<span class="text-slate-400">#{n.idx}</span>
						<span>
							g={fmtFloat(n.g, 1)} · u={fmtFloat(n.u, 1)} →
							<strong class={n.a >= 0 ? 'text-rose-700' : 'text-sky-700'}>
								{fmtFloat(n.a, 2)}
							</strong>
						</span>
					</div>
				{/each}
			</div>
		</div>
	</div>
</section>

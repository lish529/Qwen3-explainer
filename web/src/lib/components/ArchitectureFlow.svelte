<script lang="ts">
	import AttentionPanel from '#lib/components/AttentionPanel.svelte';
	import EmbeddingPanel from '#lib/components/EmbeddingPanel.svelte';
	import OutputSamplingPanel from '#lib/components/OutputSamplingPanel.svelte';
	import SwiGLUPanel from '#lib/components/SwiGLUPanel.svelte';
	import { displayTokenText, fmtPct } from '#lib/format';
	import { app } from '#lib/state.svelte';

	let totalLayers = $derived(app.cfg.num_hidden_layers);
	let track = $derived(app.manifest?.logit_lens_track);
	let curTrack = $derived(track?.layers[app.layer]);
</script>

<div class="mx-auto max-w-[1680px] px-4 pt-3 pb-4">
	<!-- Layer Navigator Ribbon (28 Transformer Blocks Switcher + Logit Lens Emergence Sparkbar) -->
	<div
		id="tour-layer-bar"
		class="mb-3 rounded-2xl border border-slate-200/90 bg-white px-4 py-2.5 shadow-xs"
	>
		<div class="flex flex-wrap items-center justify-between gap-3">
			<div class="flex items-center gap-2.5">
				<span
					class="inline-flex h-6 items-center rounded-md bg-indigo-600 px-2 font-mono text-xs font-bold text-white"
				>
					Block L{app.layer} / {totalLayers - 1}
				</span>
				<span class="text-xs font-semibold text-slate-800">
					28 层解码器堆叠（点击任意层立即切换下方全部真实中间张量）
				</span>
				<div class="hidden items-center gap-1 rounded-lg bg-slate-100 p-0.5 text-[10.5px] font-semibold text-slate-600 md:flex">
					{#each [
						{ id: 'tour-embedding', label: '① 词嵌入' },
						{ id: 'tour-attention', label: '② GQA注意力' },
						{ id: 'tour-swiglu', label: '③ SwiGLU' },
						{ id: 'tour-output', label: '④ 采样漏斗' }
					] as nav (nav.id)}
						<button
							type="button"
							onclick={() =>
								document
									.getElementById(nav.id)
									?.scrollIntoView({ behavior: 'smooth', inline: 'center', block: 'nearest' })}
							class="rounded-md px-2 py-0.5 transition hover:bg-white hover:text-indigo-700"
						>
							{nav.label}
						</button>
					{/each}
				</div>
				{#if app.layerLoading}
					<span class="animate-pulse font-mono text-[11px] text-indigo-600">加载层张量中…</span>
				{/if}
			</div>

			{#if track && curTrack}
				<button
					type="button"
					onclick={() => {
						app.deepDiveTab = 'logit-lens';
						document.getElementById('deep-dive-section')?.scrollIntoView({ behavior: 'smooth' });
					}}
					class="flex items-center gap-2 rounded-lg border border-indigo-100 bg-indigo-50/70 px-2.5 py-1 text-[11px] text-indigo-900 transition hover:bg-indigo-100"
					title="点击跳转到下方 Logit Lens 28 层预测演化热力图"
				>
					<span>
						Logit Lens 追踪最终答案
						<strong class="font-mono">「{displayTokenText(track.token.text)}」</strong>:
					</span>
					<span class="font-mono font-bold text-indigo-700">
						L{app.layer} 概率 {fmtPct(curTrack.p, 1)} (排名 #{curTrack.rank + 1})
					</span>
					<span class="text-[10px] text-indigo-600">热力图 ↓</span>
				</button>
			{/if}
		</div>

		<!-- 28-Layer Interactive Pill Bar with Logit Lens Probability Height Bars -->
		<div class="mt-2 grid grid-cols-14 gap-1 sm:grid-cols-28">
			{#each Array.from({ length: totalLayers }, (_, l) => l) as l (l)}
				{@const isCur = l === app.layer}
				{@const lp = track?.layers[l]?.p ?? 0}
				<button
					type="button"
					onclick={() => app.setLayer(l)}
					class="group relative flex h-9 flex-col items-center justify-end overflow-hidden rounded-lg border transition-all {isCur
						? 'border-indigo-600 bg-indigo-600 text-white shadow-xs ring-2 ring-indigo-400/35'
						: 'border-slate-200 bg-slate-50 text-slate-600 hover:border-indigo-400 hover:bg-white'}"
					title="切换到第 {l} 层（最终预测词在该层的 Logit Lens 概率: {fmtPct(lp, 1)}）"
				>
					{#if !isCur}
						<div
							class="pointer-events-none absolute inset-x-0 bottom-0 bg-emerald-400/25 transition-all"
							style="height: {Math.round(lp * 100)}%;"
						></div>
					{/if}
					<span class="relative z-10 pb-1 font-mono text-[10px] font-bold tabular-nums">
						{l}
					</span>
				</button>
			{/each}
		</div>
	</div>

	<!-- Horizontal Sankey Architecture Canvas: Embedding -> [Transformer Block L: Attention + SwiGLU] -> Output & Sampling -->
	<div class="thin-scroll overflow-x-auto pb-2">
		<div class="flex min-w-[1440px] items-stretch gap-3">
			<!-- 1. Tokenization & Embedding -->
			<EmbeddingPanel />

			<!-- Connector Arrow 1: x_0 / x_{L-1} -->
			<div class="flex w-7 shrink-0 flex-col items-center justify-center text-slate-400">
				<div class="writing-vertical font-mono text-[9px] text-slate-400">
					{app.layer === 0 ? 'x₀' : `x_${app.layer}`}
				</div>
				<svg viewBox="0 0 28 48" class="h-12 w-7">
					<path
						d="M 2 24 C 12 24, 14 24, 23 24"
						stroke="#6366f1"
						stroke-width="2.2"
						fill="none"
					/>
					<polygon points="21,19 27,24 21,29" fill="#6366f1" />
				</svg>
			</div>

			<!-- 2 & 3. Expanded Active Transformer Block (Bounding Container, just like Transformer Explainer) -->
			<div
				id="tour-transformer-block"
				class="flex flex-1 flex-col rounded-3xl border-2 border-indigo-300/80 bg-indigo-50/20 p-3 shadow-xs"
			>
				<div class="mb-2 flex flex-wrap items-center justify-between gap-2 px-1">
					<div class="flex items-center gap-2">
						<span class="text-xs font-extrabold tracking-tight text-indigo-950">
							Transformer 解码器层 · Layer {app.layer}
						</span>
						<span
							class="rounded-full bg-white px-2 py-0.5 font-mono text-[10px] font-medium text-slate-600 shadow-2xs"
						>
							Pre-Norm 架构：x_out = x + Attn(RMSNorm(x)) + SwiGLU(RMSNorm(x_mid))
						</span>
					</div>
					<div class="flex items-center gap-1 font-mono text-[10px] text-slate-500">
						<span>单层参数:</span>
						<strong class="text-indigo-800">
							{app.modelMeta
								? `${(app.modelMeta.params.layer_total / 1e6).toFixed(2)}M`
								: ''}
						</strong>
						<span>× 28 层</span>
					</div>
				</div>

				<div class="flex flex-1 items-stretch gap-3">
					<div class="min-w-0 flex-1">
						<AttentionPanel />
					</div>

					<!-- Intra-block Connector: resid_mid -->
					<div class="flex w-6 shrink-0 flex-col items-center justify-center">
						<span class="font-mono text-[9px] text-indigo-600">x_mid</span>
						<svg viewBox="0 0 24 40" class="h-10 w-6">
							<path d="M 1 20 L 19 20" stroke="#0d9488" stroke-width="2.2" fill="none" />
							<polygon points="17,15 23,20 17,25" fill="#0d9488" />
						</svg>
					</div>

					<SwiGLUPanel />
				</div>
			</div>

			<!-- Connector Arrow 2: x_out -> Layer 27 -> Final Norm -->
			<div class="flex w-9 shrink-0 flex-col items-center justify-center text-center">
				<span class="font-mono text-[9px] font-semibold text-slate-500">
					{app.layer < totalLayers - 1 ? `×${totalLayers - 1 - app.layer}层` : 'L27'}
				</span>
				<svg viewBox="0 0 32 48" class="h-12 w-8">
					<path
						d="M 2 24 L 26 24"
						stroke="#10b981"
						stroke-width="2.2"
						stroke-dasharray={app.layer < totalLayers - 1 ? '3 2' : 'none'}
						fill="none"
					/>
					<polygon points="24,19 30,24 24,29" fill="#10b981" />
				</svg>
			</div>

			<!-- 4. Final RMSNorm, Tied LM Head & Probability / Sampling Funnel -->
			<OutputSamplingPanel />
		</div>
	</div>
</div>

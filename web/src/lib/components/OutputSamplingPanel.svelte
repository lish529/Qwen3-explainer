<script lang="ts">
	import VectorStrip from '#lib/components/common/VectorStrip.svelte';
	import { displayTokenText, fmtFloat, fmtInt, fmtPct } from '#lib/format';
	import { row2D } from '#lib/math/fp16';
	import { app } from '#lib/state.svelte';

	let finalNormTv = $derived(app.globalTensors?.final_norm);
	let visibleItems = $derived(app.sampling.items.slice(0, 14));
	let topItem = $derived(app.sampling.items[0]);
</script>

<section
	id="tour-output"
	class="flex w-[360px] shrink-0 flex-col rounded-2xl border border-slate-200/90 bg-white p-3.5 shadow-xs"
>
	<!-- Header -->
	<div class="mb-2 flex items-start justify-between gap-2">
		<div>
			<div class="flex items-center gap-1.5">
				<span
					class="inline-flex h-5 w-5 items-center justify-center rounded-md bg-emerald-100 font-mono text-[11px] font-bold text-emerald-800"
				>
					4
				</span>
				<h2 class="text-sm font-bold text-slate-900">输出投影与采样漏斗</h2>
			</div>
			<p class="mt-0.5 text-[11px] text-slate-500">
				Final RMSNorm → 共享权重 LM Head → {fmtInt(app.cfg.vocab_size)} 维概率
			</p>
		</div>

		<button
			type="button"
			onclick={() => (app.popover = { type: 'rmsnorm', target: 'final' })}
			class="rounded-lg border border-emerald-200 bg-emerald-50 px-2 py-1 text-[10px] font-semibold text-emerald-800 hover:bg-emerald-100"
		>
			Final Norm
		</button>
	</div>

	<!-- Tied Weights Explanation Pill -->
	<button
		type="button"
		onclick={() => (app.popover = { type: 'weight', matrix: 'embed' })}
		class="mb-2.5 flex items-center justify-between rounded-xl border border-emerald-200/80 bg-emerald-50/50 px-2.5 py-1.5 text-left text-[11px] text-emerald-950 transition hover:bg-emerald-100/60"
	>
		<div>
			<div class="font-semibold">
				权重共享 (<code class="font-mono">tie_word_embeddings = true</code>)
			</div>
			<div class="text-[10px] text-emerald-800">
				<code class="font-mono">logits = final_norm · W_embedᵀ</code>（0 额外参数，省下
				{app.cfg.hidden_size === 1024 ? '155.6M' : '311.2M'} 参数！）
			</div>
		</div>
		{#if finalNormTv}
			<VectorStrip vec={row2D(finalNormTv, app.seqLen - 1)} width={56} height={18} label="final_norm" />
		{/if}
	</button>

	<!-- Funnel Stats Strip -->
	<div
		class="mb-2 grid grid-cols-3 gap-1.5 rounded-xl border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-center"
	>
		<div>
			<div class="text-[9.5px] text-slate-500">入围候选词</div>
			<div class="font-mono text-xs font-bold text-indigo-700">
				{app.sampling.keptCount}
				<span class="text-[10px] font-normal text-slate-400">/ {fmtInt(app.cfg.vocab_size)}</span>
			</div>
		</div>
		<div>
			<div class="text-[9.5px] text-slate-500">截断前累计质量</div>
			<div class="font-mono text-xs font-bold text-slate-800">
				{fmtPct(app.sampling.keptMassBeforeRenorm, 1)}
			</div>
		</div>
		<div>
			<div class="text-[9.5px] text-slate-500">采样熵 H</div>
			<div class="font-mono text-xs font-bold text-emerald-700">
				{fmtFloat(app.sampling.entropyBits, 2)} bit
			</div>
		</div>
	</div>

	<!-- Column Header -->
	<div
		class="mb-1 grid grid-cols-[66px_44px_1fr_50px] items-center gap-1.5 px-1 text-[9.5px] font-semibold tracking-wider text-slate-400 uppercase"
	>
		<span>候选 Token</span>
		<span class="text-right">Logit</span>
		<span>重归一化采样概率 (T={fmtFloat(app.temperature, 2)})</span>
		<span class="text-right">P(w)</span>
	</div>

	<!-- Candidate Probability Bars -->
	<div class="flex flex-col gap-1">
		{#each visibleItems as item (item.id)}
			{@const barW = Math.max(1.5, item.finalProb * 100)}
			{@const tempW = Math.max(1, item.tempProb * 100)}
			<div
				class="grid grid-cols-[66px_44px_1fr_50px] items-center gap-1.5 rounded-lg px-1.5 py-1 transition {item.kept
					? item.rank === 1
						? 'bg-emerald-50/70 ring-1 ring-emerald-300/70'
						: 'bg-slate-50/80 hover:bg-indigo-50/50'
					: 'bg-slate-50/30 opacity-50'}"
				title="token_id={item.id} · 原始 logit={fmtFloat(item.rawLogit, 3)} · 温度后全词表概率={fmtPct(item.tempProb, 2)} · 累计概率={fmtPct(item.cumTempProb, 2)}"
			>
				<div class="flex min-w-0 items-center gap-1">
					<span class="font-mono text-[9px] text-slate-400">{item.rank}.</span>
					<span
						class="truncate rounded px-1 py-0.5 font-mono text-[11px] font-semibold {item.kept
							? item.rank === 1
								? 'bg-emerald-600 text-white'
								: 'bg-white text-slate-800 shadow-2xs'
							: 'bg-slate-100 text-slate-400 line-through'}"
					>
						{displayTokenText(item.text)}
					</span>
				</div>

				<span class="text-right font-mono text-[10px] text-slate-500 tabular-nums">
					{fmtFloat(item.rawLogit, 1)}
				</span>

				<div class="relative h-4 overflow-hidden rounded bg-slate-200/70">
					{#if item.kept}
						<div
							class="h-full rounded transition-all duration-200 {item.rank === 1
								? 'bg-gradient-to-r from-emerald-500 to-teal-500'
								: 'bg-gradient-to-r from-indigo-500 to-violet-500'}"
							style="width: {Math.min(100, barW)}%;"
						></div>
					{:else}
						<div
							class="h-full rounded bg-slate-400/50"
							style="width: {Math.min(100, tempW)}%;"
						></div>
						<span class="absolute inset-y-0 right-1 flex items-center text-[8.5px] font-medium text-slate-600">
							{!item.keptByTopK ? `>Top-${app.topK}` : `累计>${fmtFloat(app.topP, 2)}`}
						</span>
					{/if}
				</div>

				<span
					class="text-right font-mono text-[10.5px] font-semibold tabular-nums {item.kept
						? item.rank === 1
							? 'text-emerald-700'
							: 'text-indigo-700'
						: 'text-slate-400'}"
				>
					{item.kept ? fmtPct(item.finalProb, 1) : fmtPct(item.tempProb, 1)}
				</span>
			</div>
		{/each}
	</div>

	{#if topItem}
		<div
			class="mt-auto pt-2.5 text-[10.5px] text-slate-500"
		>
			<div class="rounded-lg bg-slate-100/80 px-2.5 py-1.5">
				当前第 <strong>{app.decodeStep + 1}</strong> 步最高概率输出：
				<code class="rounded bg-emerald-600 px-1.5 py-0.5 font-mono font-bold text-white">
					{displayTokenText(topItem.text)}
				</code>
				（{fmtPct(topItem.finalProb, 1)}，{app.sampling.usedFullVocab
					? `基于完整 ${fmtInt(app.sampling.vocabSize)} 词表精确归一化`
					: '基于候选集归一化'}）
			</div>
		</div>
	{/if}
</section>

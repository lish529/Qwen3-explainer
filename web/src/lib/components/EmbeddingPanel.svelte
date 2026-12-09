<script lang="ts">
	import VectorStrip from '#lib/components/common/VectorStrip.svelte';
	import { displayTokenText, fmtInt, fmtParams } from '#lib/format';
	import { row2D } from '#lib/math/fp16';
	import { app } from '#lib/state.svelte';

	let embedTv = $derived(app.globalTensors?.embed);
	let embedParams = $derived(app.cfg.vocab_size * app.cfg.hidden_size);
</script>

<section
	id="tour-embedding"
	class="flex w-[300px] shrink-0 flex-col rounded-2xl border border-slate-200/90 bg-white p-3.5 shadow-xs"
>
	<!-- Header -->
	<div class="mb-2.5 flex items-start justify-between gap-2">
		<div>
			<div class="flex items-center gap-1.5">
				<span
					class="inline-flex h-5 w-5 items-center justify-center rounded-md bg-sky-100 font-mono text-[11px] font-bold text-sky-700"
				>
					1
				</span>
				<h2 class="text-sm font-bold text-slate-900">分词与词嵌入</h2>
			</div>
			<p class="mt-0.5 text-[11px] text-slate-500">
				Byte-level BPE → {fmtInt(app.cfg.vocab_size)} 词表查表
			</p>
		</div>

		<button
			type="button"
			onclick={() => (app.popover = { type: 'weight', matrix: 'embed' })}
			class="rounded-lg border border-sky-200 bg-sky-50 px-2 py-1 font-mono text-[10px] font-semibold text-sky-800 transition hover:bg-sky-100"
			title="点击查看词嵌入权重矩阵详情（与输出 LM Head 共享权重）"
		>
			W_embed · {fmtParams(embedParams)}
		</button>
	</div>

	<!-- Key Difference vs GPT-2 Callout -->
	<button
		type="button"
		onclick={() => (app.popover = { type: 'rope' })}
		class="mb-2.5 flex items-center justify-between gap-1.5 rounded-lg border border-dashed border-indigo-200 bg-indigo-50/60 px-2.5 py-1.5 text-left text-[11px] text-indigo-900 transition hover:bg-indigo-100/70"
	>
		<span>
			<strong>无位置向量相加！</strong>Qwen3 不在此处加 <code class="font-mono">pos_emb</code>，而是在注意力内用
			<strong>RoPE 旋转</strong>
		</span>
		<span class="shrink-0 font-mono text-[10px] font-semibold text-indigo-600">查看 →</span>
	</button>

	<!-- Column Headers -->
	<div
		class="mb-1.5 grid grid-cols-[22px_1fr_54px_88px] items-center gap-1.5 px-1.5 text-[10px] font-semibold tracking-wider text-slate-400 uppercase"
	>
		<span>#</span>
		<span>Token / UTF-8</span>
		<span class="text-right">ID</span>
		<span class="text-right">向量 ({app.cfg.hidden_size}d)</span>
	</div>

	<!-- Token Rows -->
	<div class="flex flex-col gap-1.5">
		{#each app.promptTokens as tok, t (t)}
			{@const isSel = t === app.tokenIdx}
			{@const vec = row2D(embedTv, t)}
			<div
				role="button"
				tabindex="0"
				onclick={() => (app.tokenIdx = t)}
				onkeydown={(e) => (e.key === 'Enter' || e.key === ' ') && (app.tokenIdx = t)}
				class="grid cursor-pointer grid-cols-[22px_1fr_54px_88px] items-center gap-1.5 rounded-xl border px-1.5 py-1.5 transition-all {isSel
					? 'border-indigo-500 bg-indigo-50/65 shadow-2xs'
					: 'border-slate-100 bg-slate-50/60 hover:border-slate-300 hover:bg-white'}"
			>
				<span
					class="font-mono text-[10px] font-semibold {isSel ? 'text-indigo-700' : 'text-slate-400'}"
				>
					{t}
				</span>

				<div class="min-w-0">
					<div class="flex items-center gap-1">
						<span
							class="truncate rounded px-1.5 py-0.5 font-mono text-xs font-semibold {tok.special
								? 'bg-amber-100 text-amber-900'
								: isSel
									? 'bg-indigo-600 text-white'
									: 'bg-white text-slate-800 shadow-2xs'}"
						>
							{displayTokenText(tok.text)}
						</span>
						{#if tok.special}
							<span class="text-[9px] font-semibold text-amber-700">特殊</span>
						{/if}
					</div>
					{#if tok.bytes}
						<div
							class="mt-0.5 truncate font-mono text-[9px] text-slate-400"
							title="UTF-8 字节十六进制: {tok.bytes}"
						>
							{tok.bytes}
						</div>
					{/if}
				</div>

				<span class="text-right font-mono text-[10px] text-slate-500 tabular-nums">
					{tok.id}
				</span>

				<div class="flex justify-end">
					<VectorStrip
						{vec}
						width={84}
						height={20}
						absmax={embedTv?.absmax ?? 0}
						label="embed[{t}]"
						selected={isSel}
					/>
				</div>
			</div>
		{/each}
	</div>

	<!-- Footer Tensor Shape Summary -->
	<div class="mt-auto pt-3">
		<div
			class="flex items-center justify-between rounded-lg bg-slate-100/80 px-2.5 py-1.5 font-mono text-[10px] text-slate-600"
		>
			<span>输出张量 x₀</span>
			<span class="font-semibold text-slate-800">
				[{app.seqLen}, {app.cfg.hidden_size}]
			</span>
		</div>
	</div>
</section>

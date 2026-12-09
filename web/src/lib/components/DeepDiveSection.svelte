<script lang="ts">
	import Katex from '#lib/components/common/Katex.svelte';
	import {
		displayTokenText,
		fmtBytes,
		fmtFloat,
		fmtInt,
		fmtParams,
		fmtPct
	} from '#lib/format';
	import { computeParamBreakdown } from '#lib/math/sampling';
	import { app } from '#lib/state.svelte';
	import type { DeepDiveTab, LogitLensCell, Qwen3Config } from '#lib/types';

	const TABS: { id: DeepDiveTab; label: string; badge: string }[] = [
		{ id: 'logit-lens', label: '🔬 Logit Lens 28层预测透视', badge: '答案在第几层浮现' },
		{ id: 'kv-cache', label: '⚡ KV Cache 与自回归解码', badge: '112 KB / Token' },
		{ id: 'model-compare', label: '⚖️ Qwen3-0.6B vs 1.7B 对比', badge: '同深度·倍增宽度' },
		{ id: 'params', label: '🧮 参数量精确核算表', badge: '逐矩阵审计' }
	];

	// --- Tab 1: Logit Lens state ---
	let hoverLens = $state<{ l: number; t: number; cells: LogitLensCell[] } | null>(null);
	let lensGrid = $derived(app.manifest?.logit_lens ?? []);
	let track = $derived(app.manifest?.logit_lens_track);

	// --- Tab 2: KV Cache calculator state ---
	let simCtxLen = $state<number>(4096);
	let activeDecodeAttnRow = $derived.by(() => {
		const step = app.decodeStep;
		const tv = app.decodeTensors?.[`attn_${step}`];
		if (!tv || tv.shape.length !== 3) return null;
		const [, nH, ctx] = tv.shape;
		const start = (app.layer * nH + app.head) * ctx;
		return tv.data.subarray(start, start + ctx);
	});
	let activeDecodeContextTokens = $derived.by(() => {
		if (!app.manifest) return [];
		const base = app.manifest.tokens;
		const extra = app.manifest.generated.slice(0, app.decodeStep);
		return [...base, ...extra];
	});

	// --- Tab 3: 0.6B vs 1.7B configs & empirical comparison ---
	const CFG_06: Qwen3Config = {
		hidden_size: 1024,
		num_hidden_layers: 28,
		num_attention_heads: 16,
		num_key_value_heads: 8,
		head_dim: 128,
		intermediate_size: 3072,
		vocab_size: 151936,
		rope_theta: 1_000_000,
		rms_norm_eps: 1e-6,
		tie_word_embeddings: true
	};
	const CFG_17: Qwen3Config = {
		...CFG_06,
		hidden_size: 2048,
		intermediate_size: 6144
	};
	const P06 = computeParamBreakdown(CFG_06);
	const P17 = computeParamBreakdown(CFG_17);

	let man06 = $derived(app.modelId.includes('0.6') ? app.manifest : app.otherManifest);
	let man17 = $derived(app.modelId.includes('1.7') ? app.manifest : app.otherManifest);

	function curvePath(vals: number[], W = 440, H = 120): string {
		if (!vals.length) return '';
		return vals
			.map((v, i) => {
				const x = (i / Math.max(1, vals.length - 1)) * W;
				const y = H - Math.max(0, Math.min(1, v)) * (H - 12) - 6;
				return `${i === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`;
			})
			.join(' ');
	}
</script>

<section id="deep-dive-section" class="mx-auto max-w-[1680px] px-4 py-4">
	<div class="rounded-3xl border border-slate-200/90 bg-white p-4 shadow-xs sm:p-5">
		<!-- Tab Bar -->
		<div class="mb-4 flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
			<div class="flex flex-wrap gap-1.5">
				{#each TABS as tab (tab.id)}
					{@const active = app.deepDiveTab === tab.id}
					<button
						type="button"
						onclick={() => (app.deepDiveTab = tab.id)}
						class="flex items-center gap-1.5 rounded-xl px-3 py-2 text-xs font-bold transition {active
							? 'bg-indigo-600 text-white shadow-xs'
							: 'bg-slate-100/90 text-slate-700 hover:bg-slate-200/80'}"
					>
						<span>{tab.label}</span>
						<span
							class="rounded-full px-1.5 py-0.5 font-mono text-[10px] font-medium {active
								? 'bg-indigo-500 text-indigo-50'
								: 'bg-white text-slate-500'}"
						>
							{tab.badge}
						</span>
					</button>
				{/each}
			</div>

			<span class="font-mono text-[11px] text-slate-400">
				当前模型: {app.modelMeta?.name ?? app.modelId} · 示例「{app.manifest?.title ?? ''}」
			</span>
		</div>

		<!-- ==================== TAB 1: LOGIT LENS ==================== -->
		{#if app.deepDiveTab === 'logit-lens'}
			<div class="space-y-4">
				<div class="flex flex-col justify-between gap-3 lg:flex-row lg:items-center">
					<div class="max-w-3xl text-xs leading-relaxed text-slate-600">
						<strong class="text-slate-900">什么是 Logit Lens（逐层解码透视镜）？</strong>
						由于 Qwen3 采用 Pre-Norm 残差结构，所有 28 层都在同一个 <code class="font-mono">{app.cfg.hidden_size}</code> 维向量空间上增量累加信息。如果我们直接把<strong>第 L 层的残差流</strong>提前送入
						<Katex math={'\\text{softmax}(\\text{RMSNorm}(x_L) W_{\\text{embed}}^\\top)'} />，就能亲眼看到模型在每一层「心里想的最高概率词」是什么！点击表格中任意格子可将该层加载至上方主画布。
					</div>

					{#if track}
						<div class="shrink-0 rounded-xl border border-emerald-200 bg-emerald-50/70 px-3.5 py-2 text-xs">
							<div class="text-[10px] font-semibold text-emerald-700">最终输出 Top-1 追踪词</div>
							<div class="mt-0.5 font-mono text-sm font-bold text-emerald-950">
								「{displayTokenText(track.token.text)}」 (id={track.token.id}) · L27 概率
								{fmtPct(track.layers[track.layers.length - 1]?.p ?? 0, 1)}
							</div>
						</div>
					{/if}
				</div>

				<!-- Emergence Trajectory Chart across 28 Layers -->
				{#if track}
					<div class="rounded-2xl border border-slate-200 bg-slate-50/60 p-3">
						<div class="mb-1.5 flex items-center justify-between text-xs">
							<span class="font-bold text-slate-800">
								最终答案「{displayTokenText(track.token.text)}」在 Layer 0 → Layer 27 的概率与词表排名演化
							</span>
							<span class="font-mono text-[10.5px] text-slate-500">
								点击任意柱子切换上方主画布层号
							</span>
						</div>
						<div class="grid grid-cols-28 items-end gap-1 pt-2" style="height: 96px;">
							{#each track.layers as pt, l (l)}
								{@const isCur = l === app.layer}
								<button
									type="button"
									onclick={() => app.setLayer(l)}
									class="group flex h-full flex-col items-center justify-end"
									title="Layer {l}: P({displayTokenText(track.token.text)}) = {fmtPct(pt.p, 2)}, 词表排名 #{pt.rank + 1}"
								>
									<div
										class="w-full rounded-t transition-all {isCur
											? 'bg-indigo-600 ring-2 ring-indigo-400'
											: pt.rank === 0
												? 'bg-emerald-500 group-hover:bg-emerald-600'
												: 'bg-slate-300 group-hover:bg-indigo-400'}"
										style="height: {Math.max(5, pt.p * 100)}%;"
									></div>
									<span
										class="mt-1 font-mono text-[9px] {isCur
											? 'font-bold text-indigo-700'
											: 'text-slate-500'}"
									>
										{l}
									</span>
								</button>
							{/each}
						</div>
					</div>
				{/if}

				<!-- Full 28 Layers x T Tokens Interactive Heatmap Table -->
				{#if lensGrid.length}
					<div class="relative">
						{#if hoverLens}
							<div
								class="mb-2 flex flex-wrap items-center gap-2 rounded-xl border border-indigo-200 bg-indigo-50/80 px-3 py-1.5 font-mono text-[11px] text-indigo-950"
							>
								<span class="font-bold">
									Layer {hoverLens.l} · 位置 #{hoverLens.t}「{displayTokenText(
										app.promptTokens[hoverLens.t]?.text ?? ''
									)}」Top-5 预测:
								</span>
								{#each hoverLens.cells as c, idx (idx)}
									<span class="rounded bg-white px-1.5 py-0.5 shadow-2xs">
										{idx + 1}. <strong>{displayTokenText(c.text)}</strong> ({fmtPct(c.p, 1)})
									</span>
								{/each}
							</div>
						{/if}

						<div class="thin-scroll max-h-[460px] overflow-auto rounded-xl border border-slate-200">
							<table class="w-full border-collapse font-mono text-[10.5px]">
								<thead class="sticky top-0 z-10 bg-slate-100 text-slate-700">
									<tr>
										<th class="border-b border-slate-200 px-2.5 py-1.5 text-left">层 \ 输入位置</th>
										{#each app.promptTokens as tok, t (t)}
											<th
												class="border-b border-slate-200 px-2 py-1.5 text-center {t ===
												app.seqLen - 1
													? 'bg-emerald-100/80 font-bold text-emerald-950'
													: ''}"
											>
												#{t} {displayTokenText(tok.text)}
											</th>
										{/each}
									</tr>
								</thead>
								<tbody>
									{#each lensGrid as row, l (l)}
										{@const isCurL = l === app.layer}
										<tr class={isCurL ? 'ring-2 ring-indigo-500 ring-inset' : 'hover:bg-slate-50/70'}>
											<td
												onclick={() => app.setLayer(l)}
												class="cursor-pointer border-b border-slate-100 bg-slate-50 px-2.5 py-1 font-bold {isCurL
													? 'text-indigo-700'
													: 'text-slate-600'}"
											>
												Layer {l}
											</td>
											{#each row as topList, t (t)}
												{@const best = topList[0]}
												{@const p = best?.p ?? 0}
												{@const matchesFinal = best?.id === track?.token.id && t === app.seqLen - 1}
												<td
													onmouseenter={() => (hoverLens = { l, t, cells: topList })}
													onclick={() => {
														app.setLayer(l);
														app.tokenIdx = t;
													}}
													style="background-color: {matchesFinal
														? `rgba(16, 185, 129, ${(0.12 + p * 0.65).toFixed(2)})`
														: `rgba(79, 70, 229, ${(0.03 + p * 0.48).toFixed(2)})`};"
													class="cursor-pointer border-b border-l border-slate-100 px-2 py-1 text-center transition hover:ring-1 hover:ring-indigo-500"
												>
													<div class="truncate font-semibold text-slate-900">
														{best ? displayTokenText(best.text) : '—'}
													</div>
													<div class="text-[9px] text-slate-600">{fmtPct(p, 0)}</div>
												</td>
											{/each}
										</tr>
									{/each}
								</tbody>
							</table>
						</div>
					</div>
				{/if}
			</div>

		<!-- ==================== TAB 2: KV CACHE & AUTOREGRESSIVE DECODE ==================== -->
		{:else if app.deepDiveTab === 'kv-cache'}
			{@const bytesPerTokGqa =
				2 *
				app.cfg.num_hidden_layers *
				app.cfg.num_key_value_heads *
				app.cfg.head_dim *
				2}
			{@const bytesPerTokMha =
				2 *
				app.cfg.num_hidden_layers *
				app.cfg.num_attention_heads *
				app.cfg.head_dim *
				2}
			{@const totalGqaBytes = simCtxLen * bytesPerTokGqa}
			{@const totalMhaBytes = simCtxLen * bytesPerTokMha}
			{@const weightBytesBf16 = (app.modelMeta?.params.total ?? 596_049_920) * 2}

			<div class="grid grid-cols-1 gap-4 lg:grid-cols-2">
				<!-- Left: Live Decode Single-Row Attention using exported decode.bin -->
				<div class="rounded-2xl border border-slate-200 p-4">
					<div class="mb-2 flex flex-wrap items-center justify-between gap-2">
						<div>
							<h3 class="text-sm font-bold text-slate-900">
								Prefill vs Decode：生成新词时只算 1 行 Query！
							</h3>
							<p class="text-[11px] text-slate-500">
								Prefill 阶段并行计算 <code class="font-mono">{app.seqLen}×{app.seqLen}</code> 下三角矩阵；进入
								Decode 阶段后，历史 K、V 全部驻留缓存，每步仅计算最新 1 个位置的 Query 向量与缓存点积。
							</p>
						</div>
					</div>

					<!-- Decode Step Switcher -->
					<div class="mb-3 flex flex-wrap items-center gap-1.5 rounded-xl bg-slate-50 p-2">
						<span class="text-[11px] font-semibold text-slate-600">选择生成步:</span>
						{#each app.manifest?.decode.steps ?? [] as st (st.step)}
							<button
								type="button"
								onclick={() => (app.decodeStep = st.step)}
								class="rounded-lg px-2 py-1 font-mono text-[11px] font-semibold transition {app.decodeStep ===
								st.step
									? 'bg-indigo-600 text-white shadow-2xs'
									: 'bg-white text-slate-700 hover:bg-indigo-50'}"
							>
								步 {st.step + 1} →「{displayTokenText(st.token.text)}」
							</button>
						{/each}
					</div>

					<!-- Single-row 1 x (T+s) attention heatmap from decode.bin -->
					{#if activeDecodeAttnRow && activeDecodeContextTokens.length}
						<div class="rounded-xl border border-indigo-100 bg-indigo-50/30 p-3">
							<div class="mb-2 flex items-center justify-between font-mono text-[11px]">
								<span class="font-bold text-indigo-950">
									Layer {app.layer} · Head Q{app.head} (读取缓存 KV{app.kvHead}) 的单行注意力 [1 × {activeDecodeContextTokens.length}]
								</span>
								<span class="text-indigo-700">
									预测输出:「{displayTokenText(
										app.manifest?.decode.steps[app.decodeStep]?.token.text ?? ''
									)}」
								</span>
							</div>

							<div class="flex flex-wrap gap-1.5">
								{#each activeDecodeContextTokens as tok, idx (idx)}
									{@const w = activeDecodeAttnRow[idx] ?? 0}
									{@const isFromCache = idx < activeDecodeContextTokens.length - 1}
									<div
										class="flex flex-col items-center rounded-lg border px-2 py-1 font-mono text-[10px] {isFromCache
											? 'border-teal-200'
											: 'border-rose-300 ring-1 ring-rose-300'}"
										style="background-color: rgba(79, 70, 229, {(0.06 + w * 0.78).toFixed(2)}); color: {w > 0.45
											? '#fff'
											: '#0f172a'};"
										title="{isFromCache ? '来自 KV Cache 历史缓存' : '本步新计算并追加进 KV Cache'} · 注意力权重 {fmtPct(w, 2)}"
									>
										<span class="font-bold">{displayTokenText(tok.text)}</span>
										<span class="text-[9px] opacity-85">{fmtPct(w, 1)}</span>
										<span class="text-[8px] opacity-75">{isFromCache ? 'Cache' : 'New Q,K,V'}</span>
									</div>
								{/each}
							</div>
						</div>
					{/if}
				</div>

				<!-- Right: Interactive KV Cache Formula & Context Length Memory Simulator -->
				<div class="rounded-2xl border border-slate-200 p-4">
					<h3 class="text-sm font-bold text-slate-900">
						KV Cache 显存精确计算器（GQA 节省整整 50%）
					</h3>
					<div class="my-2.5 rounded-xl bg-slate-50 p-2.5 text-center">
						<Katex
							math={'\\text{KV Cache / token} = 2_{(K,V)} \\times 28_{\\text{层}} \\times 8_{\\text{KV头}} \\times 128_{\\text{维}} \\times 2\\text{ B (bf16)} = 114{,}688\\text{ B} = 112\\text{ KB}'}
							class="text-xs"
						/>
					</div>

					<label
						for="sim-ctx-range"
						class="mt-2 flex items-center justify-between text-xs font-semibold text-slate-700"
					>
						<span>拖动模拟上下文长度 (最大 40,960 Tokens)</span>
						<span class="font-mono text-indigo-700">{fmtInt(simCtxLen)} Tokens</span>
					</label>
					<input
						id="sim-ctx-range"
						type="range"
						min="512"
						max="40960"
						step="512"
						bind:value={simCtxLen}
						class="mt-1.5 w-full accent-indigo-600"
					/>

					<div class="mt-3 space-y-2.5 text-xs">
						<div>
							<div class="mb-1 flex justify-between font-mono text-[11px]">
								<span class="font-bold text-teal-800">Qwen3 GQA (8 KV 头 · 112 KB/tok)</span>
								<span class="font-bold text-teal-800">{fmtBytes(totalGqaBytes)}</span>
							</div>
							<div class="h-4 overflow-hidden rounded-full bg-slate-100">
								<div
									class="h-full rounded-full bg-teal-600 transition-all"
									style="width: {Math.min(100, (totalGqaBytes / (40960 * bytesPerTokMha)) * 100)}%;"
								></div>
							</div>
						</div>

						<div>
							<div class="mb-1 flex justify-between font-mono text-[11px]">
								<span class="text-slate-600">若不用 GQA (标准 MHA 16 KV 头 · 224 KB/tok)</span>
								<span class="text-slate-600">{fmtBytes(totalMhaBytes)} (2.0×)</span>
							</div>
							<div class="h-4 overflow-hidden rounded-full bg-slate-100">
								<div
									class="h-full rounded-full bg-rose-400 transition-all"
									style="width: {Math.min(100, (totalMhaBytes / (40960 * bytesPerTokMha)) * 100)}%;"
								></div>
							</div>
						</div>

						<div>
							<div class="mb-1 flex justify-between font-mono text-[11px]">
								<span class="text-indigo-800">{app.modelMeta?.name ?? '模型'} 自身 bf16 权重大小</span>
								<span class="text-indigo-800">{fmtBytes(weightBytesBf16)}</span>
							</div>
							<div class="h-4 overflow-hidden rounded-full bg-slate-100">
								<div
									class="h-full rounded-full bg-indigo-500"
									style="width: {Math.min(100, (weightBytesBf16 / (40960 * bytesPerTokMha)) * 100)}%;"
								></div>
							</div>
						</div>
					</div>

					<p class="mt-3 rounded-xl bg-amber-50/80 p-2.5 text-[11px] text-amber-950">
						💡 <strong>洞察：</strong>当上下文达到 <strong>{fmtInt(Math.round(weightBytesBf16 / bytesPerTokGqa))}</strong>
						Tokens 时，光单条请求的 KV Cache 显存就会<strong>超过整个 {app.modelMeta?.name ?? 'Qwen3'} 模型本身的权重大小</strong>！而且
						<strong>Qwen3-0.6B 与 Qwen3-1.7B 的 KV Cache 完全一样大（都是 112 KB/token）</strong>，因为它们的层数、KV 头数和 head_dim 完全相同。
					</p>
				</div>
			</div>

		<!-- ==================== TAB 3: 0.6B vs 1.7B COMPARISON ==================== -->
		{:else if app.deepDiveTab === 'model-compare'}
			{@const attn06 =
				28 *
				(P06.per_layer.q_proj +
					P06.per_layer.k_proj +
					P06.per_layer.v_proj +
					P06.per_layer.o_proj +
					P06.per_layer.q_norm +
					P06.per_layer.k_norm)}
			{@const mlp06 =
				28 * (P06.per_layer.gate_proj + P06.per_layer.up_proj + P06.per_layer.down_proj)}
			{@const attn17 =
				28 *
				(P17.per_layer.q_proj +
					P17.per_layer.k_proj +
					P17.per_layer.v_proj +
					P17.per_layer.o_proj +
					P17.per_layer.q_norm +
					P17.per_layer.k_norm)}
			{@const mlp17 =
				28 * (P17.per_layer.gate_proj + P17.per_layer.up_proj + P17.per_layer.down_proj)}

			<div class="space-y-4">
				<div class="grid grid-cols-1 gap-4 lg:grid-cols-2">
					<!-- Spec Comparison Table -->
					<div class="rounded-2xl border border-slate-200 p-4">
						<h3 class="mb-2.5 text-sm font-bold text-slate-900">
							Qwen3-0.6B vs Qwen3-1.7B 架构超参数逐项对比
						</h3>
						<table class="w-full border-collapse text-xs">
							<thead>
								<tr class="border-b border-slate-200 text-left text-slate-500">
									<th class="py-1.5">超参数</th>
									<th class="py-1.5 font-mono">Qwen3-0.6B</th>
									<th class="py-1.5 font-mono">Qwen3-1.7B</th>
									<th class="py-1.5">缩放规律</th>
								</tr>
							</thead>
							<tbody class="divide-y divide-slate-100 font-mono text-[11.5px]">
								<tr class="bg-indigo-50/40">
									<td class="py-1.5 font-sans font-semibold">残差宽度 hidden_size</td>
									<td class="font-bold text-indigo-700">1,024</td>
									<td class="font-bold text-indigo-700">2,048</td>
									<td class="font-sans text-indigo-700">×2.0 翻倍</td>
								</tr>
								<tr class="bg-teal-50/40">
									<td class="py-1.5 font-sans font-semibold">SwiGLU intermediate_size</td>
									<td class="font-bold text-teal-800">3,072 (3d)</td>
									<td class="font-bold text-teal-800">6,144 (3d)</td>
									<td class="font-sans text-teal-800">×2.0 翻倍 (MLP参数 ×4)</td>
								</tr>
								<tr>
									<td class="py-1.5 font-sans">解码器层数 num_hidden_layers</td>
									<td>28</td>
									<td>28</td>
									<td class="font-sans text-slate-500">完全相同</td>
								</tr>
								<tr>
									<td class="py-1.5 font-sans">注意力头 (Q 头 / KV 头 · head_dim)</td>
									<td>16 / 8 · 128</td>
									<td>16 / 8 · 128</td>
									<td class="font-sans text-slate-500">完全相同 (Q总宽皆为 2048!)</td>
								</tr>
								<tr>
									<td class="py-1.5 font-sans">每 Token KV Cache (bf16)</td>
									<td class="font-bold text-emerald-700">112 KB</td>
									<td class="font-bold text-emerald-700">112 KB</td>
									<td class="font-sans font-semibold text-emerald-700">完全相同！</td>
								</tr>
								<tr>
									<td class="py-1.5 font-sans">词表大小 / RoPE θ / 权重共享</td>
									<td>151,936 / 10⁶ / ✅</td>
									<td>151,936 / 10⁶ / ✅</td>
									<td class="font-sans text-slate-500">完全相同</td>
								</tr>
								<tr class="bg-slate-50 font-bold">
									<td class="py-1.5 font-sans">总参数量 (非词表主干参数)</td>
									<td>596.05M (440.47M)</td>
									<td>1,720.57M (1,409.41M)</td>
									<td class="font-sans text-slate-800">总计 ×2.89 / 主干 ×3.20</td>
								</tr>
							</tbody>
						</table>
					</div>

					<!-- Parameter Share Stacked Bars + Empirical Prompt Comparison -->
					<div class="flex flex-col justify-between gap-3 rounded-2xl border border-slate-200 p-4">
						<div>
							<h3 class="mb-2 text-sm font-bold text-slate-900">
								参数预算分配：为什么小模型有 1/4 参数都在词表上？
							</h3>

							<!-- 0.6B Bar -->
							<div class="mb-2.5">
								<div class="mb-1 flex justify-between font-mono text-[11px]">
									<span class="font-bold">Qwen3-0.6B (596.05M)</span>
									<span class="text-slate-500">
										词表 {fmtPct(P06.embedding / P06.total)} · 注意力 {fmtPct(attn06 / P06.total)} · SwiGLU {fmtPct(mlp06 / P06.total)}
									</span>
								</div>
								<div class="flex h-5 overflow-hidden rounded-lg">
									<div
										class="bg-sky-500"
										style="width: {(P06.embedding / P06.total) * 100}%;"
										title="词嵌入: {fmtParams(P06.embedding)}"
									></div>
									<div
										class="bg-indigo-600"
										style="width: {(attn06 / P06.total) * 100}%;"
										title="28层注意力: {fmtParams(attn06)}"
									></div>
									<div
										class="bg-teal-500"
										style="width: {(mlp06 / P06.total) * 100}%;"
										title="28层 SwiGLU: {fmtParams(mlp06)}"
									></div>
								</div>
							</div>

							<!-- 1.7B Bar -->
							<div>
								<div class="mb-1 flex justify-between font-mono text-[11px]">
									<span class="font-bold">Qwen3-1.7B (1,720.57M)</span>
									<span class="text-slate-500">
										词表 {fmtPct(P17.embedding / P17.total)} · 注意力 {fmtPct(attn17 / P17.total)} · SwiGLU {fmtPct(mlp17 / P17.total)}
									</span>
								</div>
								<div class="flex h-5 overflow-hidden rounded-lg">
									<div
										class="bg-sky-500"
										style="width: {(P17.embedding / P17.total) * 100}%;"
										title="词嵌入: {fmtParams(P17.embedding)}"
									></div>
									<div
										class="bg-indigo-600"
										style="width: {(attn17 / P17.total) * 100}%;"
										title="28层注意力: {fmtParams(attn17)}"
									></div>
									<div
										class="bg-teal-500"
										style="width: {(mlp17 / P17.total) * 100}%;"
										title="28层 SwiGLU: {fmtParams(mlp17)}"
									></div>
								</div>
							</div>

							<div class="mt-2 flex gap-4 font-mono text-[10px] text-slate-600">
								<span><span class="inline-block h-2 w-2 rounded-full bg-sky-500"></span> 词嵌入 (共享 LM Head)</span>
								<span><span class="inline-block h-2 w-2 rounded-full bg-indigo-600"></span> 28×GQA 注意力</span>
								<span><span class="inline-block h-2 w-2 rounded-full bg-teal-500"></span> 28×SwiGLU MLP</span>
							</div>
						</div>

						<!-- Live Prediction Comparison on Current Example -->
						{#if man06 && man17}
							<div class="rounded-xl border border-slate-200 bg-slate-50/70 p-3">
								<div class="mb-2 flex items-center justify-between text-xs font-bold text-slate-800">
									<span>当前示例「{app.manifest?.title}」在两模型上的真实输出对比</span>
									<svg viewBox="0 0 180 42" class="h-9 w-36 rounded border border-slate-200 bg-white px-1">
										<path
											d={curvePath(
												man06.logit_lens_track.layers.map((x) => x.p),
												172,
												40
											)}
											fill="none"
											stroke="#6366f1"
											stroke-width="2"
										/>
										<path
											d={curvePath(
												man17.logit_lens_track.layers.map((x) => x.p),
												172,
												40
											)}
											fill="none"
											stroke="#10b981"
											stroke-width="2"
										/>
									</svg>
								</div>
								<div class="grid grid-cols-1 gap-2 sm:grid-cols-2 font-mono text-[11px]">
									<div class="rounded-lg bg-white p-2 shadow-2xs">
										<div class="font-bold text-indigo-700">● Qwen3-0.6B 贪心续写</div>
										<div class="mt-0.5 truncate text-slate-800">
											{man06.generated_text.replace(/\n/g, '↵')}
										</div>
										<div class="mt-1 text-[10px] text-slate-500">
											首词 Top-1: <strong>{displayTokenText(man06.top_next[0]?.text ?? '')}</strong>
											({fmtPct(man06.top_next[0]?.p ?? 0, 1)})
										</div>
									</div>
									<div class="rounded-lg bg-white p-2 shadow-2xs">
										<div class="font-bold text-emerald-700">● Qwen3-1.7B 贪心续写</div>
										<div class="mt-0.5 truncate text-slate-800">
											{man17.generated_text.replace(/\n/g, '↵')}
										</div>
										<div class="mt-1 text-[10px] text-slate-500">
											首词 Top-1: <strong>{displayTokenText(man17.top_next[0]?.text ?? '')}</strong>
											({fmtPct(man17.top_next[0]?.p ?? 0, 1)})
										</div>
									</div>
								</div>
							</div>
						{/if}
					</div>
				</div>
			</div>

		<!-- ==================== TAB 4: EXACT PARAMETER AUDIT ==================== -->
		{:else if app.deepDiveTab === 'params'}
			{@const p = app.modelMeta?.params ?? computeParamBreakdown(app.cfg)}
			{@const c = app.cfg}
			{@const rows = [
				{
					name: 'model.embed_tokens.weight',
					role: '词嵌入查表（与 lm_head 共享）',
					shape: `[${fmtInt(c.vocab_size)}, ${c.hidden_size}]`,
					single: p.embedding,
					mult: 1
				},
				{
					name: 'layers.{0..27}.input_layernorm.weight',
					role: '注意力入口 RMSNorm γ',
					shape: `[${c.hidden_size}]`,
					single: p.per_layer.input_layernorm,
					mult: c.num_hidden_layers
				},
				{
					name: 'layers.{0..27}.self_attn.q_proj.weight',
					role: '16 个 Query 头投影（无 bias）',
					shape: `[${c.num_attention_heads * c.head_dim}, ${c.hidden_size}]`,
					single: p.per_layer.q_proj,
					mult: c.num_hidden_layers
				},
				{
					name: 'layers.{0..27}.self_attn.k_proj.weight',
					role: '8 个 Key 头投影（GQA，无 bias）',
					shape: `[${c.num_key_value_heads * c.head_dim}, ${c.hidden_size}]`,
					single: p.per_layer.k_proj,
					mult: c.num_hidden_layers
				},
				{
					name: 'layers.{0..27}.self_attn.v_proj.weight',
					role: '8 个 Value 头投影（GQA，无 bias）',
					shape: `[${c.num_key_value_heads * c.head_dim}, ${c.hidden_size}]`,
					single: p.per_layer.v_proj,
					mult: c.num_hidden_layers
				},
				{
					name: 'layers.{0..27}.self_attn.{q_norm,k_norm}.weight',
					role: 'QK-Norm 逐头 128d RMSNorm γ',
					shape: `2 × [${c.head_dim}]`,
					single: p.per_layer.q_norm + p.per_layer.k_norm,
					mult: c.num_hidden_layers
				},
				{
					name: 'layers.{0..27}.self_attn.o_proj.weight',
					role: '16 头拼接后输出投影（无 bias）',
					shape: `[${c.hidden_size}, ${c.num_attention_heads * c.head_dim}]`,
					single: p.per_layer.o_proj,
					mult: c.num_hidden_layers
				},
				{
					name: 'layers.{0..27}.post_attention_layernorm.weight',
					role: 'MLP 入口 RMSNorm γ',
					shape: `[${c.hidden_size}]`,
					single: p.per_layer.post_attention_layernorm,
					mult: c.num_hidden_layers
				},
				{
					name: 'layers.{0..27}.mlp.gate_proj.weight',
					role: 'SwiGLU 门控分支（无 bias）',
					shape: `[${c.intermediate_size}, ${c.hidden_size}]`,
					single: p.per_layer.gate_proj,
					mult: c.num_hidden_layers
				},
				{
					name: 'layers.{0..27}.mlp.up_proj.weight',
					role: 'SwiGLU 上投影分支（无 bias）',
					shape: `[${c.intermediate_size}, ${c.hidden_size}]`,
					single: p.per_layer.up_proj,
					mult: c.num_hidden_layers
				},
				{
					name: 'layers.{0..27}.mlp.down_proj.weight',
					role: 'SwiGLU 下投影分支（无 bias）',
					shape: `[${c.hidden_size}, ${c.intermediate_size}]`,
					single: p.per_layer.down_proj,
					mult: c.num_hidden_layers
				},
				{
					name: 'model.norm.weight',
					role: '最终输出 Final RMSNorm γ',
					shape: `[${c.hidden_size}]`,
					single: p.final_norm,
					mult: 1
				},
				{
					name: 'lm_head.weight (tied)',
					role: '复用 embed_tokens.weightᵀ',
					shape: '共享 (0 新增)',
					single: 0,
					mult: 1
				}
			]}

			<div class="thin-scroll overflow-x-auto">
				<table class="w-full border-collapse text-xs">
					<thead>
						<tr class="border-b border-slate-200 bg-slate-50 text-left text-slate-600">
							<th class="px-3 py-2">Safetensors 权重键名</th>
							<th class="px-3 py-2">功能角色</th>
							<th class="px-3 py-2 font-mono">单层形状</th>
							<th class="px-3 py-2 text-right font-mono">层倍数</th>
							<th class="px-3 py-2 text-right font-mono">合计参数量</th>
							<th class="px-3 py-2 text-right font-mono">占比</th>
						</tr>
					</thead>
					<tbody class="divide-y divide-slate-100 font-mono text-[11.5px]">
						{#each rows as r (r.name)}
							{@const tot = r.single * r.mult}
							<tr class="hover:bg-slate-50/80">
								<td class="px-3 py-1.5 font-semibold text-slate-800">{r.name}</td>
								<td class="px-3 py-1.5 font-sans text-slate-600">{r.role}</td>
								<td class="px-3 py-1.5 text-slate-600">{r.shape}</td>
								<td class="px-3 py-1.5 text-right text-slate-500">×{r.mult}</td>
								<td class="px-3 py-1.5 text-right font-semibold text-indigo-700 tabular-nums">
									{fmtInt(tot)}
								</td>
								<td class="px-3 py-1.5 text-right text-slate-600 tabular-nums">
									{fmtPct(tot / p.total, 2)}
								</td>
							</tr>
						{/each}
					</tbody>
					<tfoot>
						<tr class="border-t-2 border-slate-300 bg-indigo-50/50 font-mono font-bold">
							<td colspan="4" class="px-3 py-2 font-sans text-slate-900">
								{app.modelMeta?.name ?? 'Qwen3'} 精确参数总计（非词表主干: {fmtInt(p.non_embedding)}）
							</td>
							<td class="px-3 py-2 text-right text-indigo-900">{fmtInt(p.total)}</td>
							<td class="px-3 py-2 text-right text-indigo-900">100.00%</td>
						</tr>
					</tfoot>
				</table>
			</div>
		{/if}
	</div>
</section>

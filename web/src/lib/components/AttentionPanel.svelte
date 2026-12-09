<script lang="ts">
	import Katex from '#lib/components/common/Katex.svelte';
	import VectorStrip from '#lib/components/common/VectorStrip.svelte';
	import { displayTokenText, fmtFloat, fmtParams, fmtPct } from '#lib/format';
	import { row2D, sliceHeadMatrix, sliceTHd, vecL2Norm } from '#lib/math/fp16';
	import { app } from '#lib/state.svelte';
	import type { AttentionStage } from '#lib/types';

	let lt = $derived(app.layerTensors);
	let T = $derived(app.seqLen);
	let d = $derived(app.cfg.hidden_size);
	let hd = $derived(app.cfg.head_dim);
	let nH = $derived(app.cfg.num_attention_heads);
	let nKV = $derived(app.cfg.num_key_value_heads);
	let sqrtHd = $derived(Math.sqrt(hd));

	let scoresMat = $derived(sliceHeadMatrix(lt?.scores, app.head));
	let probsMat = $derived(sliceHeadMatrix(lt?.probs, app.head));

	let activeQRow = $derived(app.hoveredQueryIdx ?? app.tokenIdx);

	// Selected token's Q and K norms before & after QK-Norm
	let qRawNorm = $derived(vecL2Norm(sliceTHd(lt?.q, app.tokenIdx, app.head)));
	let qNormedNorm = $derived(vecL2Norm(sliceTHd(lt?.q_normed, app.tokenIdx, app.head)));
	let kRawNorm = $derived(vecL2Norm(sliceTHd(lt?.k, app.tokenIdx, app.kvHead)));
	let kNormedNorm = $derived(vecL2Norm(sliceTHd(lt?.k_normed, app.tokenIdx, app.kvHead)));

	let kvGroups = $derived(
		Array.from({ length: nKV }, (_, g) => ({
			kv: g,
			qHeads: Array.from({ length: app.nRep }, (_, r) => g * app.nRep + r)
		}))
	);

	function cellValue(q: number, k: number, stage: AttentionStage): number {
		const idx = q * T + k;
		const scaled = scoresMat.mat[idx] ?? 0;
		if (stage === 'raw') return scaled * sqrtHd;
		if (stage === 'scaled') return scaled;
		if (stage === 'masked') return k > q ? -Infinity : scaled;
		return probsMat.mat[idx] ?? 0;
	}

	function cellBg(q: number, k: number, stage: AttentionStage): string {
		if ((stage === 'masked' || stage === 'probs') && k > q) {
			return 'background: repeating-linear-gradient(135deg,#f8fafc,#f8fafc 3px,#f1f5f9 3px,#f1f5f9 6px); color: #94a3b8;';
		}
		if (stage === 'probs') {
			const p = probsMat.mat[q * T + k] ?? 0;
			const alpha = Math.min(0.95, Math.pow(p, 0.65) * 0.92 + 0.04);
			const textCol = p > 0.42 ? '#ffffff' : '#1e1b4b';
			return `background-color: rgba(79, 70, 229, ${alpha.toFixed(3)}); color: ${textCol};`;
		}
		const v = cellValue(q, k, stage);
		const norm = Math.max(-1, Math.min(1, v / (stage === 'raw' ? 35 : 4)));
		if (norm >= 0) {
			return `background-color: rgba(225, 29, 72, ${(norm * 0.55 + 0.05).toFixed(3)}); color: #1e293b;`;
		}
		return `background-color: rgba(37, 99, 235, ${(-norm * 0.55 + 0.05).toFixed(3)}); color: #1e293b;`;
	}

	const STAGES: { id: AttentionStage; label: string; tip: string }[] = [
		{ id: 'raw', label: '1. QKᵀ', tip: '旋转后 128 维向量的原始点积 q_rope · k_rope' },
		{ id: 'scaled', label: '2. ÷√128', tip: '除以 √d_k = 11.314，防止点积方差过大导致 Softmax 梯度消失' },
		{ id: 'masked', label: '3. +因果掩码', tip: '上三角未来位置 (k > q) 置为 −∞，保证自回归因果性' },
		{ id: 'probs', label: '4. Softmax', tip: '每一行对可见历史位置归一化为概率分布（和为 1）' }
	];

	// SVG Sankey attention beam geometry
	const ROW_H = 26;
	let svgH = $derived(Math.max(80, T * ROW_H));
</script>

<div
	id="tour-attention"
	class="flex flex-col rounded-2xl border border-indigo-200/80 bg-gradient-to-b from-indigo-50/35 to-white p-3.5 shadow-xs"
>
	<!-- Sub-block Title & Residual Bypass Indicator -->
	<div class="mb-2.5 flex flex-wrap items-center justify-between gap-2">
		<div>
			<div class="flex items-center gap-2">
				<span
					class="rounded-md bg-indigo-600 px-2 py-0.5 font-mono text-[11px] font-bold text-white"
				>
					GQA 自注意力
				</span>
				<h3 class="text-sm font-bold text-slate-900">
					分组查询注意力 + QK-Norm + RoPE
				</h3>
			</div>
			<p class="mt-0.5 text-[11px] text-slate-500">
				{nH} 个 Query 头共享 {nKV} 个 KV 头（每 {app.nRep} 个 Q 头复用 1 组 K,V）· head_dim = {hd}
			</p>
		</div>

		<!-- Clickable Operation Formula Pills -->
		<div class="flex flex-wrap items-center gap-1.5">
			<button
				type="button"
				onclick={() => (app.popover = { type: 'rmsnorm', target: 'input' })}
				class="rounded-lg border border-slate-200 bg-white px-2 py-1 text-[11px] font-semibold text-slate-700 shadow-2xs transition hover:border-indigo-400 hover:text-indigo-700"
			>
				① RMSNorm
			</button>
			<button
				type="button"
				id="tour-qknorm-pill"
				onclick={() => (app.popover = { type: 'qknorm' })}
				class="rounded-lg border border-violet-200 bg-violet-50 px-2 py-1 text-[11px] font-semibold text-violet-800 transition hover:bg-violet-100"
			>
				② QK-Norm
			</button>
			<button
				type="button"
				id="tour-rope-pill"
				onclick={() => (app.popover = { type: 'rope' })}
				class="rounded-lg border border-amber-200 bg-amber-50 px-2 py-1 text-[11px] font-semibold text-amber-900 transition hover:bg-amber-100"
			>
				③ RoPE (θ=10⁶)
			</button>
		</div>
	</div>

	<!-- Residual Bypass Top Highway Diagram -->
	<div
		class="mb-2.5 flex items-center justify-between rounded-lg border border-dashed border-slate-300 bg-slate-50/80 px-3 py-1 text-[11px] text-slate-600"
	>
		<span class="font-mono">x_in [{T}, {d}]</span>
		<span class="text-slate-400">══════ 残差直通支路 (Residual Stream Bypass) ══════▶</span>
		<span class="font-mono font-semibold text-indigo-700">⊕ x_mid = x_in + o_proj</span>
	</div>

	<!-- GQA 8 KV Groups x 2 Q Heads Selector -->
	<div
		id="tour-gqa-heads"
		class="mb-3 rounded-xl border border-indigo-100 bg-white p-2.5 shadow-2xs"
	>
		<div class="mb-1.5 flex flex-wrap items-center justify-between gap-2">
			<span class="text-[11px] font-bold text-slate-700">
				GQA 头选择器：8 个 KV 组 × 每组 {app.nRep} 个 Q 头
			</span>
			<span class="font-mono text-[11px] text-indigo-700">
				当前: <strong>Q{app.head}</strong>（同组兄弟 <strong>Q{app.siblingHead}</strong>）⇄ 共享
				<strong class="text-teal-700">KV{app.kvHead}</strong>
			</span>
		</div>

		<div class="grid grid-cols-4 gap-1.5 sm:grid-cols-8">
			{#each kvGroups as grp (grp.kv)}
				{@const isGrp = grp.kv === app.kvHead}
				<div
					class="flex flex-col rounded-lg border p-1 transition-all {isGrp
						? 'border-teal-500 bg-teal-50/50 shadow-2xs'
						: 'border-slate-200 bg-slate-50/60'}"
				>
					<button
						type="button"
						onclick={() => app.setKvGroup(grp.kv)}
						class="mb-1 rounded px-1 py-0.5 text-center font-mono text-[10px] font-bold {isGrp
							? 'bg-teal-600 text-white'
							: 'text-slate-500 hover:text-slate-800'}"
						title="KV 头 #{grp.kv}（由 Q{grp.qHeads.join(', Q')} 共同读取）"
					>
						KV{grp.kv}
					</button>
					<div class="grid grid-cols-2 gap-1">
						{#each grp.qHeads as qh (qh)}
							{@const activeQ = qh === app.head}
							<button
								type="button"
								onclick={() => app.setHead(qh)}
								class="rounded py-0.5 font-mono text-[10px] font-semibold transition {activeQ
									? 'bg-indigo-600 text-white shadow-2xs'
									: isGrp
										? 'bg-indigo-100 text-indigo-800 hover:bg-indigo-200'
										: 'bg-white text-slate-600 hover:bg-indigo-50'}"
								title="切换查看 Query 头 Q{qh} 的 Q/K/V 向量与注意力矩阵"
							>
								Q{qh}
							</button>
						{/each}
					</div>
				</div>
			{/each}
		</div>
	</div>

	<!-- Horizontal Pipeline Inside Attention: Q/K/V Projections -> QK-Norm & RoPE -> Sankey + Matrix -> Weighted V & O_proj -->
	<div class="grid grid-cols-1 gap-3 xl:grid-cols-[270px_1fr_215px]">
		<!-- Column A: Asymmetric Q/K/V + QK-Norm + RoPE for Selected Token & All Tokens -->
		<div class="flex flex-col gap-2 rounded-xl border border-slate-200/90 bg-white p-2.5">
			<div class="flex items-center justify-between">
				<span class="text-xs font-bold text-slate-800">Q / K / V 投影与旋转</span>
				<span class="font-mono text-[10px] text-slate-500">
					Token #{app.tokenIdx}「{displayTokenText(app.promptTokens[app.tokenIdx]?.text ?? '')}」
				</span>
			</div>

			<!-- Asymmetric Projection Buttons -->
			<div class="grid grid-cols-3 gap-1 text-center">
				<button
					type="button"
					onclick={() => (app.popover = { type: 'weight', matrix: 'q_proj' })}
					class="rounded-lg border border-rose-200 bg-rose-50/80 p-1.5 transition hover:bg-rose-100"
					title="点击查看 q_proj 权重热图与分布（注意 0.6B 中 1024→2048 是升维投影！）"
				>
					<div class="font-mono text-[10px] font-bold text-rose-800">W_Q</div>
					<div class="font-mono text-[9px] text-rose-600">{d}→{nH * hd}</div>
					<div class="font-mono text-[9px] text-slate-500">
						{fmtParams(d * nH * hd)}
					</div>
				</button>
				<button
					type="button"
					onclick={() => (app.popover = { type: 'weight', matrix: 'k_proj' })}
					class="rounded-lg border border-teal-200 bg-teal-50/80 p-1.5 transition hover:bg-teal-100"
					title="点击查看 k_proj 权重热图（仅 8 个头 = 1024 维，只有 Q 的一半！）"
				>
					<div class="font-mono text-[10px] font-bold text-teal-800">W_K</div>
					<div class="font-mono text-[9px] text-teal-600">{d}→{nKV * hd}</div>
					<div class="font-mono text-[9px] text-slate-500">
						{fmtParams(d * nKV * hd)}
					</div>
				</button>
				<button
					type="button"
					onclick={() => (app.popover = { type: 'weight', matrix: 'v_proj' })}
					class="rounded-lg border border-sky-200 bg-sky-50/80 p-1.5 transition hover:bg-sky-100"
					title="点击查看 v_proj 权重热图（8 个头 = 1024 维）"
				>
					<div class="font-mono text-[10px] font-bold text-sky-800">W_V</div>
					<div class="font-mono text-[9px] text-sky-600">{d}→{nKV * hd}</div>
					<div class="font-mono text-[9px] text-slate-500">
						{fmtParams(d * nKV * hd)}
					</div>
				</button>
			</div>

			<!-- Live QK-Norm & RoPE Pipeline for Selected Token -->
			<div class="rounded-lg bg-slate-50 p-2 text-[11px]">
				<div class="mb-1 flex items-center justify-between">
					<span class="font-semibold text-slate-700">单头 128d 演化 (Q{app.head} / KV{app.kvHead})</span>
					<button
						type="button"
						onclick={() => (app.popover = { type: 'qknorm' })}
						class="font-mono text-[10px] text-violet-700 hover:underline"
					>
						范数详情 →
					</button>
				</div>
				<div class="space-y-1.5">
					<div class="flex items-center justify-between gap-1">
						<span class="font-mono text-[10px] text-rose-700">q 原始</span>
						<VectorStrip
							vec={sliceTHd(lt?.q, app.tokenIdx, app.head)}
							width={112}
							height={14}
							label="q"
							showNorm={true}
						/>
					</div>
					<div class="flex items-center justify-between gap-1">
						<span class="font-mono text-[10px] text-violet-700">q_norm</span>
						<VectorStrip
							vec={sliceTHd(lt?.q_normed, app.tokenIdx, app.head)}
							width={112}
							height={14}
							label="q_normed"
							showNorm={true}
							onclick={() => (app.popover = { type: 'qknorm' })}
						/>
					</div>
					<div class="flex items-center justify-between gap-1">
						<span class="font-mono text-[10px] text-amber-800">q_rope</span>
						<VectorStrip
							vec={sliceTHd(lt?.q_rope, app.tokenIdx, app.head)}
							width={112}
							height={14}
							label="q_rope"
							showNorm={true}
							onclick={() => (app.popover = { type: 'rope' })}
						/>
					</div>
					<div class="my-1 border-t border-slate-200/80"></div>
					<div class="flex items-center justify-between gap-1">
						<span class="font-mono text-[10px] text-teal-700">k_rope</span>
						<VectorStrip
							vec={sliceTHd(lt?.k_rope, app.tokenIdx, app.kvHead)}
							width={112}
							height={14}
							label="k_rope"
							showNorm={true}
							onclick={() => (app.popover = { type: 'rope' })}
						/>
					</div>
					<div class="flex items-center justify-between gap-1">
						<span class="font-mono text-[10px] text-sky-700">v 向量</span>
						<VectorStrip
							vec={sliceTHd(lt?.v, app.tokenIdx, app.kvHead)}
							width={112}
							height={14}
							label="v"
							showNorm={true}
						/>
					</div>
				</div>
				<div class="mt-1.5 font-mono text-[10px] text-slate-500">
					QK-Norm: ‖q‖ {fmtFloat(qRawNorm, 1)}→{fmtFloat(qNormedNorm, 1)} · ‖k‖ {fmtFloat(
						kRawNorm,
						1
					)}→{fmtFloat(kNormedNorm, 1)}
				</div>
			</div>
		</div>

		<!-- Column B: Sankey Attention Beams + Interactive T x T Attention Matrix -->
		<div
			id="tour-attn-matrix"
			class="flex flex-col rounded-xl border border-slate-200/90 bg-white p-2.5"
		>
			<div class="mb-2 flex flex-wrap items-center justify-between gap-1.5">
				<div class="flex items-center gap-1.5">
					<span class="text-xs font-bold text-slate-800">
						注意力矩阵 (Q{app.head} · KV{app.kvHead})
					</span>
					<Katex
						math={'\\text{softmax}\\!\\left(\\frac{Q_{\\text{rope}} K_{\\text{rope}}^\\top}{\\sqrt{128}} + M\\right)'}
						class="hidden text-xs sm:inline"
					/>
				</div>

				<!-- 4-Stage Pill Switcher -->
				<div class="flex rounded-lg border border-slate-200 bg-slate-100 p-0.5">
					{#each STAGES as st (st.id)}
						<button
							type="button"
							onclick={() => (app.attnStage = st.id)}
							title={st.tip}
							class="rounded-md px-2 py-0.5 text-[10px] font-semibold transition {app.attnStage ===
							st.id
								? 'bg-white text-indigo-700 shadow-2xs'
								: 'text-slate-600 hover:text-slate-900'}"
						>
							{st.label}
						</button>
					{/each}
				</div>
			</div>

			<!-- Sankey Token-to-Token Ribbons + Matrix Grid -->
			<div class="thin-scroll flex items-start gap-2 overflow-x-auto pb-1">
				<!-- Left Mini Sankey Token-to-Token Attention Flow -->
				<div class="hidden shrink-0 flex-col sm:flex">
					<div class="mb-1 text-center text-[9px] font-semibold text-slate-400">
						Query #{activeQRow} 注意力流向
					</div>
					<div class="flex items-center">
						<div class="flex flex-col" style="gap: 0px;">
							{#each app.promptTokens as tok, idx (idx)}
								<button
									type="button"
									onclick={() => (app.tokenIdx = idx)}
									class="flex h-[26px] w-14 items-center justify-end truncate pr-1 font-mono text-[10px] {idx ===
									activeQRow
										? 'font-bold text-indigo-700'
										: 'text-slate-500'}"
								>
									{displayTokenText(tok.text)}
								</button>
							{/each}
						</div>

						<svg width="86" height={svgH} class="shrink-0 overflow-visible">
							{#each app.promptTokens as _, kIdx (kIdx)}
								{#if kIdx <= activeQRow}
									{@const w = probsMat.mat[activeQRow * T + kIdx] ?? 0}
									{@const y1 = activeQRow * ROW_H + ROW_H / 2}
									{@const y2 = kIdx * ROW_H + ROW_H / 2}
									{@const isHov = app.hoveredKeyIdx === kIdx}
									<path
										d="M 2 {y1} C 42 {y1}, 44 {y2}, 84 {y2}"
										fill="none"
										stroke={isHov ? '#e11d48' : '#4f46e5'}
										stroke-width={Math.max(1, w * 11)}
										stroke-opacity={Math.max(0.12, Math.min(0.95, w * 1.25))}
									/>
								{/if}
							{/each}
						</svg>

						<div class="flex flex-col">
							{#each app.promptTokens as tok, kIdx (kIdx)}
								{@const w = kIdx <= activeQRow ? (probsMat.mat[activeQRow * T + kIdx] ?? 0) : 0}
								<div
									class="flex h-[26px] w-20 items-center gap-1 pl-1 font-mono text-[10px] {kIdx >
									activeQRow
										? 'text-slate-300'
										: 'text-slate-700'}"
								>
									<span class="truncate">{displayTokenText(tok.text)}</span>
									{#if kIdx <= activeQRow}
										<span class="ml-auto text-[9px] font-semibold text-indigo-600 tabular-nums">
											{fmtPct(w, 0)}
										</span>
									{/if}
								</div>
							{/each}
						</div>
					</div>
				</div>

				<!-- Interactive T x T Attention Matrix Table -->
				<div class="min-w-0 flex-1">
					<table class="border-collapse font-mono text-[10px]">
						<thead>
							<tr>
								<th class="p-1 text-right text-[9px] font-semibold text-slate-400">Q \ K</th>
								{#each app.promptTokens as kTok, kIdx (kIdx)}
									<th
										class="max-w-[44px] truncate px-1 py-0.5 text-center font-medium text-slate-600 {app.hoveredKeyIdx ===
										kIdx
											? 'bg-indigo-50 font-bold text-indigo-700'
											: ''}"
										title="Key #{kIdx}: {kTok.text}"
									>
										{displayTokenText(kTok.text).slice(0, 4)}
									</th>
								{/each}
							</tr>
						</thead>
						<tbody>
							{#each app.promptTokens as qTok, qIdx (qIdx)}
								{@const isSelRow = qIdx === app.tokenIdx}
								<tr class={isSelRow ? 'ring-1 ring-indigo-500' : ''}>
									<td
										onclick={() => (app.tokenIdx = qIdx)}
										class="max-w-[54px] cursor-pointer truncate pr-1.5 py-0.5 text-right font-medium {isSelRow
											? 'font-bold text-indigo-700'
											: 'text-slate-600 hover:text-indigo-600'}"
										title="Query #{qIdx}: {qTok.text}"
									>
										{displayTokenText(qTok.text).slice(0, 5)}
									</td>
									{#each app.promptTokens as _, kIdx (kIdx)}
										{@const val = cellValue(qIdx, kIdx, app.attnStage)}
										<td class="p-0.5">
											<button
												type="button"
												onmouseenter={() => {
													app.hoveredQueryIdx = qIdx;
													app.hoveredKeyIdx = kIdx;
												}}
												onmouseleave={() => {
													app.hoveredQueryIdx = null;
													app.hoveredKeyIdx = null;
												}}
												onclick={() => {
													app.tokenIdx = qIdx;
													app.popover = { type: 'attn-cell', qIdx, kIdx };
												}}
												style={cellBg(qIdx, kIdx, app.attnStage)}
												class="flex h-[24px] w-[38px] items-center justify-center rounded-xs text-[9.5px] font-medium tabular-nums transition-transform hover:z-10 hover:scale-110 hover:ring-2 hover:ring-indigo-600"
												title="点击查看 Q[{qIdx}]·K[{kIdx}] 的 128 维点积与 Softmax 计算明细"
											>
												{#if !Number.isFinite(val)}
													−∞
												{:else if app.attnStage === 'probs'}
													{(val * 100).toFixed(0)}%
												{:else}
													{val.toFixed(1)}
												{/if}
											</button>
										</td>
									{/each}
								</tr>
							{/each}
						</tbody>
					</table>
				</div>
			</div>
			<p class="mt-1 text-[10px] text-slate-400">
				💡 悬停任意格子可联动左侧注意力流向曲线；<strong>点击任意格子</strong>弹出 128 维点积与 Softmax 精确数值拆解。
			</p>
		</div>

		<!-- Column C: Weighted Value Sum -> Concat 16 heads -> W_O -> + Residual = resid_mid -->
		<div class="flex flex-col justify-between gap-2 rounded-xl border border-slate-200/90 bg-white p-2.5">
			<div>
				<div class="mb-1.5 flex items-center justify-between">
					<span class="text-xs font-bold text-slate-800">加权求和与输出投影</span>
					<button
						type="button"
						onclick={() => (app.popover = { type: 'weight', matrix: 'o_proj' })}
						class="rounded border border-indigo-200 bg-indigo-50 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-indigo-700 hover:bg-indigo-100"
					>
						W_O ({nH * hd}→{d})
					</button>
				</div>
				<p class="mb-2 text-[10px] text-slate-500">
					16 个头的 128d 输出拼接为 <strong>{nH * hd}d</strong>，经 <code class="font-mono">o_proj</code>
					投回残差维度 <strong>{d}d</strong> 并与输入相加：
				</p>

				<div class="space-y-1.5 rounded-lg bg-slate-50 p-2">
					<div class="text-[10px] font-semibold text-slate-600">
						Token #{app.tokenIdx}「{displayTokenText(app.promptTokens[app.tokenIdx]?.text ?? '')}」
					</div>
					<div class="flex items-center justify-between gap-1">
						<span class="font-mono text-[10px] text-slate-600">head_{app.head}</span>
						<VectorStrip
							vec={sliceTHd(lt?.attn_heads, app.tokenIdx, app.head)}
							width={88}
							height={15}
							label="attn_head"
							showNorm={true}
						/>
					</div>
					<div class="flex items-center justify-between gap-1">
						<span class="font-mono text-[10px] text-indigo-700">o_proj</span>
						<VectorStrip
							vec={row2D(lt?.o_proj, app.tokenIdx)}
							width={88}
							height={15}
							label="o_proj"
							showNorm={true}
						/>
					</div>
					<div class="flex items-center justify-between gap-1 border-t border-slate-200 pt-1">
						<span class="font-mono text-[10px] font-bold text-slate-900">⊕ x_mid</span>
						<VectorStrip
							vec={row2D(lt?.resid_mid, app.tokenIdx)}
							width={88}
							height={16}
							label="resid_mid"
							showNorm={true}
						/>
					</div>
				</div>
			</div>

			<!-- Per-token resid_mid mini stack -->
			<div class="rounded-lg border border-slate-100 bg-slate-50/70 p-1.5">
				<div class="mb-1 flex justify-between font-mono text-[9px] text-slate-400">
					<span>所有位置 resid_mid</span>
					<span>[{T}, {d}]</span>
				</div>
				<div class="flex flex-col gap-1">
					{#each app.promptTokens as tok, t (t)}
						<div class="flex items-center justify-between gap-1">
							<span class="w-12 truncate font-mono text-[9px] text-slate-500">
								{displayTokenText(tok.text)}
							</span>
							<VectorStrip
								vec={row2D(lt?.resid_mid, t)}
								width={118}
								height={10}
								absmax={lt?.resid_mid?.absmax ?? 0}
								selected={t === app.tokenIdx}
								onclick={() => (app.tokenIdx = t)}
							/>
						</div>
					{/each}
				</div>
			</div>
		</div>
	</div>
</div>

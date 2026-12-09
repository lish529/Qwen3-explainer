<script lang="ts">
	import Katex from '#lib/components/common/Katex.svelte';
	import MatrixCanvas from '#lib/components/common/MatrixCanvas.svelte';
	import VectorStrip from '#lib/components/common/VectorStrip.svelte';
	import { displayTokenText, fmtFloat, fmtInt, fmtParams, fmtPct } from '#lib/format';
	import { row2D, sliceHeadMatrix, sliceTHd, vecDot, vecL2Norm, vecStats } from '#lib/math/fp16';
	import { SiLU, ropeFrequency, rotateRopePair } from '#lib/math/sampling';
	import { app } from '#lib/state.svelte';

	let pop = $derived(app.popover);
	let lt = $derived(app.layerTensors);
	let T = $derived(app.seqLen);
	let d = $derived(app.cfg.hidden_size);
	let hd = $derived(app.cfg.head_dim);
	let nH = $derived(app.cfg.num_attention_heads);
	let nKV = $derived(app.cfg.num_key_value_heads);
	let f = $derived(app.cfg.intermediate_size);

	// Interactive controls inside RoPE popover
	let ropePair = $state<number>(4);
	let ropeDemoShift = $state<number>(7);

	function close() {
		app.popover = null;
	}

	const MATRIX_META: Record<
		string,
		{ title: string; formula: string; desc: string; shapeFn: () => [number, number] }
	> = {
		embed: {
			title: '词嵌入 / 共享输出矩阵 W_embed (Tied LM Head)',
			formula: 'x_0[t] = W_{\\text{embed}}[\\text{id}_t], \\quad \\text{logits} = h_{\\text{final}} W_{\\text{embed}}^\\top',
			desc: 'Qwen3-0.6B 与 1.7B 均启用 tie_word_embeddings=true：输入查表矩阵与最终 151,936 分类头完全共享同一块权重，无偏置项。',
			shapeFn: () => [app.cfg.vocab_size, d]
		},
		q_proj: {
			title: 'Query 线性投影矩阵 W_Q（无偏置）',
			formula: 'Q = h W_Q^\\top \\in \\mathbb{R}^{T \\times (16 \\cdot 128)}',
			desc: '注意在 Qwen3-0.6B 中 hidden_size=1024，但 16×128=2048，因此 W_Q 实际上是一次 2 倍升维投影！所有线性层 attention_bias=false。',
			shapeFn: () => [nH * hd, d]
		},
		k_proj: {
			title: 'Key 线性投影矩阵 W_K（GQA 8 头，无偏置）',
			formula: 'K = h W_K^\\top \\in \\mathbb{R}^{T \\times (8 \\cdot 128)}',
			desc: 'GQA 仅投影出 8 个 Key 头（共 1024 维），参数量与 KV Cache 体积均为 Query 的一半。',
			shapeFn: () => [nKV * hd, d]
		},
		v_proj: {
			title: 'Value 线性投影矩阵 W_V（GQA 8 头，无偏置）',
			formula: 'V = h W_V^\\top \\in \\mathbb{R}^{T \\times (8 \\cdot 128)}',
			desc: '与 Key 头一一对应，每 2 个 Query 头共享同一组 Value 向量进行注意力加权求和。',
			shapeFn: () => [nKV * hd, d]
		},
		o_proj: {
			title: '注意力输出合并矩阵 W_O（无偏置）',
			formula: 'o = \\text{Concat}(\\text{head}_0,\\dots,\\text{head}_{15}) W_O^\\top \\in \\mathbb{R}^{T \\times d}',
			desc: '把 16 个头的 128 维输出拼接成的 2048 维向量重新投回残差流维度 d，随后与输入残差直接相加。',
			shapeFn: () => [d, nH * hd]
		},
		gate_proj: {
			title: 'SwiGLU 门控分支矩阵 W_gate（无偏置）',
			formula: 'g = h_{\\text{mlp}} W_{\\text{gate}}^\\top \\in \\mathbb{R}^{T \\times d_{\\text{ff}}}',
			desc: 'SwiGLU 的门控之路：输出经过平滑非单调激活函数 SiLU(g) = g·σ(g)，控制每个中间通道的开关比例。',
			shapeFn: () => [f, d]
		},
		up_proj: {
			title: 'SwiGLU 内容上投影矩阵 W_up（无偏置）',
			formula: 'u = h_{\\text{mlp}} W_{\\text{up}}^\\top \\in \\mathbb{R}^{T \\times d_{\\text{ff}}}',
			desc: 'SwiGLU 的线性内容之路：与 SiLU(g) 逐元素相乘（Hadamard 积），实现数据依赖的动态特征筛选。',
			shapeFn: () => [f, d]
		},
		down_proj: {
			title: 'SwiGLU 下投影矩阵 W_down（无偏置）',
			formula: 'y = (\\text{SiLU}(g) \\odot u) W_{\\text{down}}^\\top \\in \\mathbb{R}^{T \\times d}',
			desc: '把 3× 扩展维度的门控激活重新压缩回残差流维度 d，并累加回残差主干。',
			shapeFn: () => [d, f]
		}
	};
</script>

{#if pop}
	<!-- Backdrop -->
	<div
		role="dialog"
		aria-modal="true"
		tabindex="-1"
		onclick={(e) => e.target === e.currentTarget && close()}
		onkeydown={(e) => e.key === 'Escape' && close()}
		class="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/55 p-4 backdrop-blur-xs"
	>
		<div
			class="thin-scroll max-h-[90vh] w-full max-w-3xl overflow-y-auto rounded-2xl border border-slate-200 bg-white p-5 shadow-2xl"
		>
			<!-- Close Header -->
			<div class="mb-4 flex items-start justify-between gap-3 border-b border-slate-100 pb-3">
				<div>
					<div class="font-mono text-[11px] font-semibold text-indigo-600 uppercase">
						{app.modelMeta?.name ?? app.modelId} · Layer {app.layer} · 算子与真实张量拆解
					</div>
					<h3 class="mt-0.5 text-base font-bold text-slate-900">
						{#if pop.type === 'rmsnorm'}
							{pop.target === 'input'
								? 'Attention Pre-RMSNorm (input_layernorm)'
								: pop.target === 'post_attn'
									? 'MLP Pre-RMSNorm (post_attention_layernorm)'
									: '最终输出归一化 Final RMSNorm (model.norm)'}
						{:else if pop.type === 'qknorm'}
							逐头查询/键归一化 QK-Norm (q_norm / k_norm)
						{:else if pop.type === 'rope'}
							旋转位置编码 RoPE (Rotary Position Embedding, θ = 1,000,000)
						{:else if pop.type === 'weight'}
							{MATRIX_META[pop.matrix]?.title}
						{:else if pop.type === 'attn-cell'}
							注意力打分与因果 Softmax 逐项拆解 (Q#{pop.qIdx} → K#{pop.kIdx}, Head Q{app.head}/KV{app.kvHead})
						{:else if pop.type === 'swiglu'}
							SwiGLU 门控前馈网络与 SiLU 激活曲线
						{/if}
					</h3>
				</div>

				<button
					type="button"
					onclick={close}
					class="rounded-lg border border-slate-200 px-2.5 py-1 text-xs font-semibold text-slate-600 hover:bg-slate-100"
				>
					✕ 关闭
				</button>
			</div>

			<!-- 1. RMSNORM POPOVER -->
			{#if pop.type === 'rmsnorm'}
				{@const gammaTv =
					pop.target === 'final'
						? app.weightsGlobal?.final_norm
						: pop.target === 'input'
							? app.weightsLayer?.input_layernorm
							: app.weightsLayer?.post_attention_layernorm}
				{@const outTv =
					pop.target === 'final'
						? app.globalTensors?.final_norm
						: pop.target === 'input'
							? lt?.attn_norm
							: lt?.mlp_norm}
				{@const outVec = row2D(outTv, app.tokenIdx)}
				{@const gammaVec = gammaTv?.data ?? new Float32Array(0)}
				{@const gStats = vecStats(gammaVec)}

				<div class="space-y-4 text-xs text-slate-700">
					<div class="rounded-xl bg-slate-50 p-3 text-center">
						<Katex
							displayMode={true}
							math={'\\text{RMSNorm}(x)_i = \\frac{x_i}{\\sqrt{\\frac{1}{d}\\sum_{j=1}^{d} x_j^2 + \\epsilon}} \\cdot \\gamma_i, \\qquad \\epsilon = 10^{-6}'}
						/>
					</div>

					<div class="grid grid-cols-1 gap-3 sm:grid-cols-2">
						<div class="rounded-xl border border-slate-200 p-3">
							<div class="mb-1.5 font-bold text-slate-900">当前层可学习缩放向量 γ ({d} 维)</div>
							{#if gammaVec.length}
								<VectorStrip vec={gammaVec} width={250} height={22} label="gamma" />
								<div class="mt-2 grid grid-cols-3 gap-2 font-mono text-[11px] text-slate-600">
									<div>均值: <strong>{fmtFloat(gStats.mean, 3)}</strong></div>
									<div>最小: <strong>{fmtFloat(gStats.min, 3)}</strong></div>
									<div>最大: <strong>{fmtFloat(gStats.max, 3)}</strong></div>
								</div>
							{/if}
						</div>

						<div class="rounded-xl border border-slate-200 p-3">
							<div class="mb-1.5 font-bold text-slate-900">
								Token #{app.tokenIdx}「{displayTokenText(app.promptTokens[app.tokenIdx]?.text ?? '')}」归一化输出
							</div>
							{#if outVec.length}
								{@const oStats = vecStats(outVec)}
								<VectorStrip vec={outVec} width={250} height={22} label="rmsnorm_out" />
								<div class="mt-2 grid grid-cols-3 gap-2 font-mono text-[11px] text-slate-600">
									<div>RMS: <strong>{fmtFloat(oStats.rms, 3)}</strong></div>
									<div>L2: <strong>{fmtFloat(oStats.l2, 2)}</strong></div>
									<div>极值: <strong>{fmtFloat(oStats.max, 2)}</strong></div>
								</div>
							{/if}
						</div>
					</div>

					<div class="rounded-xl border border-indigo-100 bg-indigo-50/50 p-3">
						<div class="mb-1 font-bold text-indigo-950">为什么 Qwen3 用 RMSNorm 替代 GPT-2 的 LayerNorm？</div>
						<ul class="list-disc space-y-1 pl-4 text-slate-700">
							<li>
								<strong>省去均值中心化</strong>：不再计算并减去均值 <Katex math={'\\mu = \\frac{1}{d}\\sum x_j'} />，也不再保留偏置参数 <Katex math={'\\beta'} />，每处归一化参数量减半（仅 {d} 个参数），GPU 访存减少约 30%。
							</li>
							<li>
								<strong>Pre-Norm 残差稳定性</strong>：归一化只放在每个子层<strong>入口</strong>（Pre-Norm），主残差通路保持完全线性的恒等映射，使梯度可以无衰减地穿过全部 28 层。
							</li>
						</ul>
					</div>
				</div>

			<!-- 2. QK-NORM POPOVER -->
			{:else if pop.type === 'qknorm'}
				{@const qGamma = app.weightsLayer?.q_norm?.data ?? new Float32Array(0)}
				{@const kGamma = app.weightsLayer?.k_norm?.data ?? new Float32Array(0)}
				<div class="space-y-4 text-xs text-slate-700">
					<div class="rounded-xl bg-violet-50/70 p-3">
						<p class="mb-2 text-violet-950">
							<strong>Qwen3 相比 Qwen2.5 的标志性升级：</strong>在 <code class="font-mono">q_proj</code> /
							<code class="font-mono">k_proj</code> 之后、<strong>RoPE 旋转之前</strong>，对<strong>每一个注意力头独立的 128 维向量</strong>做一次 RMSNorm（消除 Qwen2.5 的 QKV 偏置，改用 QK-Norm 抑制深层注意力 Logits 爆炸）：
						</p>
						<div class="text-center">
							<Katex
								displayMode={true}
								math={'\\tilde{q}_{t,h} = \\text{RMSNorm}_{128}(q_{t,h};\\, \\gamma_Q), \\qquad \\tilde{k}_{t,g} = \\text{RMSNorm}_{128}(k_{t,g};\\, \\gamma_K)'}
							/>
						</div>
					</div>

					<!-- Per-head L2 norm comparison bars -->
					<div class="rounded-xl border border-slate-200 p-3">
						<div class="mb-2 flex items-center justify-between">
							<span class="font-bold text-slate-900">
								Token #{app.tokenIdx} 在全部 16 个 Query 头归一化前后的 L2 范数对比
							</span>
							<span class="font-mono text-[10px] text-slate-500">浅灰 = 原始 ‖q‖ · 紫色 = ‖q_normed‖</span>
						</div>
						<div class="grid grid-cols-16 gap-1.5 pt-1">
							{#each Array.from({ length: nH }, (_, h) => h) as h (h)}
								{@const rawN = vecL2Norm(sliceTHd(lt?.q, app.tokenIdx, h))}
								{@const nrmN = vecL2Norm(sliceTHd(lt?.q_normed, app.tokenIdx, h))}
								{@const scaleMax = Math.max(25, rawN, nrmN)}
								<button
									type="button"
									onclick={() => app.setHead(h)}
									class="flex flex-col items-center rounded p-0.5 hover:bg-slate-50 {h === app.head
										? 'ring-1 ring-violet-500'
										: ''}"
									title="Q{h}: 原始 ‖q‖={fmtFloat(rawN, 2)} → 归一化后 ‖q_normed‖={fmtFloat(nrmN, 2)}"
								>
									<div class="flex h-20 items-end gap-0.5">
										<div
											class="w-2 rounded-t bg-slate-300"
											style="height: {Math.max(4, (rawN / scaleMax) * 100)}%;"
										></div>
										<div
											class="w-2 rounded-t bg-violet-600"
											style="height: {Math.max(4, (nrmN / scaleMax) * 100)}%;"
										></div>
									</div>
									<span class="mt-1 font-mono text-[9px] font-semibold text-slate-600">Q{h}</span>
								</button>
							{/each}
						</div>
					</div>

					<div class="grid grid-cols-1 gap-3 sm:grid-cols-2">
						<div class="rounded-xl border border-slate-200 p-3">
							<div class="mb-1 font-bold text-slate-800">q_norm.weight (128d 共享于本层 16 个 Q 头)</div>
							{#if qGamma.length}
								<VectorStrip vec={qGamma} width={240} height={18} label="q_norm.γ" showNorm={true} />
							{/if}
						</div>
						<div class="rounded-xl border border-slate-200 p-3">
							<div class="mb-1 font-bold text-slate-800">k_norm.weight (128d 共享于本层 8 个 K 头)</div>
							{#if kGamma.length}
								<VectorStrip vec={kGamma} width={240} height={18} label="k_norm.γ" showNorm={true} />
							{/if}
						</div>
					</div>
				</div>

			<!-- 3. ROPE POPOVER -->
			{:else if pop.type === 'rope'}
				{@const qN = sliceTHd(lt?.q_normed, app.tokenIdx, app.head)}
				{@const qR = sliceTHd(lt?.q_rope, app.tokenIdx, app.head)}
				{@const kIdxDemo = Math.max(0, app.tokenIdx - 1)}
				{@const kN = sliceTHd(lt?.k_normed, kIdxDemo, app.kvHead)}
				{@const half = hd / 2}
				{@const x1 = qN[ropePair] ?? 0.6}
				{@const x2 = qN[ropePair + half] ?? 0.4}
				{@const rx1 = qR[ropePair] ?? 0}
				{@const rx2 = qR[ropePair + half] ?? 0}
				{@const freq = ropeFrequency(ropePair, hd, app.cfg.rope_theta)}
				{@const angleDeg = ((app.tokenIdx * freq * 180) / Math.PI) % 360}
				{@const radMax = Math.max(0.05, Math.hypot(x1, x2) * 1.25)}

				<!-- Live verification of relative position invariance on real qN & kN -->
				{@const relCheck = (() => {
					if (!qN.length || !kN.length) return { d0: 0, dShift: 0 };
					const rotFull = (v: Float32Array, pos: number) => {
						const out = new Float32Array(hd);
						for (let i = 0; i < half; i++) {
							const r = rotateRopePair(v[i], v[i + half], pos, i, hd, app.cfg.rope_theta);
							out[i] = r.y1;
							out[i + half] = r.y2;
						}
						return out;
					};
					const d0 = vecDot(rotFull(qN, app.tokenIdx), rotFull(kN, kIdxDemo));
					const dShift = vecDot(
						rotFull(qN, app.tokenIdx + ropeDemoShift),
						rotFull(kN, kIdxDemo + ropeDemoShift)
					);
					return { d0, dShift };
				})()}

				<div class="space-y-4 text-xs text-slate-700">
					<div class="rounded-xl bg-amber-50/70 p-3 text-center">
						<Katex
							displayMode={true}
							math={'\\begin{pmatrix} q^{\\text{rope}}_i \\\\ q^{\\text{rope}}_{i+64} \\end{pmatrix} = \\begin{pmatrix} \\cos(m\\theta_i) & -\\sin(m\\theta_i) \\\\ \\sin(m\\theta_i) & \\cos(m\\theta_i) \\end{pmatrix} \\begin{pmatrix} q_i \\\\ q_{i+64} \\end{pmatrix}, \\quad \\theta_i = 1000000^{-2i/128}'}
						/>
					</div>

					<div class="grid grid-cols-1 gap-4 sm:grid-cols-[210px_1fr]">
						<!-- 2D Rotation Dial SVG -->
						<div class="flex flex-col items-center rounded-xl border border-slate-200 p-3">
							<div class="mb-1 font-mono text-[11px] font-bold text-slate-800">
								二维子空间 (dim {ropePair}, dim {ropePair + half})
							</div>
							<svg viewBox="-100 -100 200 200" class="h-40 w-40">
								<circle cx="0" cy="0" r="78" fill="none" stroke="#e2e8f0" stroke-dasharray="3 3" />
								<line x1="-90" y1="0" x2="90" y2="0" stroke="#cbd5e1" />
								<line x1="0" y1="-90" x2="0" y2="90" stroke="#cbd5e1" />
								<!-- Before RoPE (violet) -->
								<line
									x1="0"
									y1="0"
									x2={(x1 / radMax) * 78}
									y2={-(x2 / radMax) * 78}
									stroke="#7c3aed"
									stroke-width="2.5"
								/>
								<circle cx={(x1 / radMax) * 78} cy={-(x2 / radMax) * 78} r="4" fill="#7c3aed" />
								<!-- After RoPE (amber/rose) -->
								<line
									x1="0"
									y1="0"
									x2={(rx1 / radMax) * 78}
									y2={-(rx2 / radMax) * 78}
									stroke="#e11d48"
									stroke-width="2.5"
								/>
								<circle cx={(rx1 / radMax) * 78} cy={-(rx2 / radMax) * 78} r="4.5" fill="#e11d48" />
							</svg>
							<div class="mt-1 flex gap-3 font-mono text-[10px]">
								<span class="text-violet-700">● 旋转前 q_norm</span>
								<span class="text-rose-600">● 旋转后 q_rope</span>
							</div>
						</div>

						<!-- Controls + Frequency Spectrum + Relative Distance Proof -->
						<div class="space-y-3">
							<div class="rounded-xl border border-slate-200 p-3">
								<label
									for="rope-pair-range"
									class="flex items-center justify-between font-semibold text-slate-800"
								>
									<span>选择频率分量对 i ∈ [0, 63]（共 64 个二维旋转平面）</span>
									<span class="font-mono text-indigo-700">i = {ropePair}</span>
								</label>
								<input
									id="rope-pair-range"
									type="range"
									min="0"
									max="63"
									step="1"
									bind:value={ropePair}
									class="mt-1.5 w-full accent-indigo-600"
								/>
								<div class="mt-2 grid grid-cols-3 gap-2 font-mono text-[11px] text-slate-600">
									<div>位置 m = <strong>{app.tokenIdx}</strong></div>
									<div>角速度 θᵢ = <strong>{freq.toExponential(2)}</strong></div>
									<div>旋转角 = <strong>{fmtFloat(angleDeg, 1)}°</strong></div>
								</div>
								<div class="mt-1 font-mono text-[10.5px] text-slate-500">
									波长 λᵢ = 2π/θᵢ ≈ <strong>{fmtInt(Math.round((2 * Math.PI) / freq))}</strong> 个 Token（i=0 高频感知相邻词序，i=63 超低频支撑 40,960 长上下文）
								</div>
							</div>

							<!-- Live Relative Distance Invariance Proof -->
							<div class="rounded-xl border border-emerald-200 bg-emerald-50/60 p-3">
								<div class="mb-1 flex items-center justify-between">
									<span class="font-bold text-emerald-950">
										✓ 相对位置不变性现场验证：<Katex math={'\\langle R_m q, R_n k \\rangle = \\langle R_{m+\\Delta} q, R_{n+\\Delta} k \\rangle'} />
									</span>
									<label class="flex items-center gap-1 font-mono text-[10px]">
										平移 Δ={ropeDemoShift}
										<input
											type="range"
											min="1"
											max="500"
											bind:value={ropeDemoShift}
											class="w-16 accent-emerald-600"
										/>
									</label>
								</div>
								<p class="font-mono text-[11px] text-emerald-900">
									当前 (m={app.tokenIdx}, n={kIdxDemo}, 距离 {app.tokenIdx - kIdxDemo}): 点积 =
									<strong>{fmtFloat(relCheck.d0, 4)}</strong>
									<br />
									整体平移 +{ropeDemoShift} 个位置 (m'={app.tokenIdx + ropeDemoShift}, n'={kIdxDemo + ropeDemoShift}): 点积 =
									<strong>{fmtFloat(relCheck.dShift, 4)}</strong>（完全相等！）
								</p>
							</div>
						</div>
					</div>
				</div>

			<!-- 4. WEIGHT MATRIX POPOVER -->
			{:else if pop.type === 'weight'}
				{@const info = MATRIX_META[pop.matrix]}
				{@const fullShape = info.shapeFn()}
				{@const thumb =
					pop.matrix === 'embed'
						? app.weightsGlobal?.embed_thumb
						: app.weightsLayer?.[pop.matrix]}
				{@const wStats =
					pop.matrix === 'embed'
						? app.weightsMeta?.embed_stats
						: app.weightsMeta?.layers[app.layer]?.stats[pop.matrix]}
				{@const paramCount = fullShape[0] * fullShape[1]}
				{@const totalParams = app.modelMeta?.params.total ?? 1}

				<div class="space-y-4 text-xs text-slate-700">
					<div class="rounded-xl bg-slate-50 p-3 text-center">
						<Katex displayMode={true} math={info.formula} />
					</div>
					<p class="text-slate-600">{info.desc}</p>

					<div class="grid grid-cols-1 gap-4 sm:grid-cols-[190px_1fr]">
						<div class="flex flex-col items-center rounded-xl border border-slate-200 p-3">
							<div class="mb-1.5 font-mono text-[10px] font-semibold text-slate-500">
								128×128 跨步采样热图
							</div>
							{#if thumb}
								<MatrixCanvas
									data={thumb.data}
									rows={thumb.shape[0]}
									cols={thumb.shape[1]}
									width={156}
									height={156}
									absmax={thumb.absmax}
									{fullShape}
								/>
							{/if}
						</div>

						<div class="space-y-3">
							<div class="grid grid-cols-2 gap-2 sm:grid-cols-4">
								<div class="rounded-lg border border-slate-200 p-2">
									<div class="text-[10px] text-slate-400">真实形状</div>
									<div class="font-mono font-bold text-slate-800">
										[{fmtInt(fullShape[0])}, {fmtInt(fullShape[1])}]
									</div>
								</div>
								<div class="rounded-lg border border-slate-200 p-2">
									<div class="text-[10px] text-slate-400">单矩阵参数量</div>
									<div class="font-mono font-bold text-indigo-700">{fmtParams(paramCount)}</div>
								</div>
								<div class="rounded-lg border border-slate-200 p-2">
									<div class="text-[10px] text-slate-400">
										{pop.matrix === 'embed' ? '占全模型比例' : '28层合计占比'}
									</div>
									<div class="font-mono font-bold text-emerald-700">
										{fmtPct(
											((pop.matrix === 'embed' ? paramCount : paramCount * 28) / totalParams),
											1
										)}
									</div>
								</div>
								<div class="rounded-lg border border-slate-200 p-2">
									<div class="text-[10px] text-slate-400">标准差 σ</div>
									<div class="font-mono font-bold text-slate-800">
										{wStats ? fmtFloat(wStats.std, 4) : '—'}
									</div>
								</div>
							</div>

							{#if wStats?.hist}
								{@const maxC = Math.max(1, ...wStats.hist.counts)}
								<div class="rounded-xl border border-slate-200 p-3">
									<div class="mb-1.5 flex justify-between font-mono text-[10px] text-slate-500">
										<span>权重数值分布直方图 [{fmtFloat(wStats.hist.min, 3)}, {fmtFloat(wStats.hist.max, 3)}]</span>
										<span>mean={fmtFloat(wStats.mean, 5)} · max|W|={fmtFloat(wStats.absmax, 3)}</span>
									</div>
									<div class="flex h-20 items-end gap-0.5">
										{#each wStats.hist.counts as cnt, idx (idx)}
											<div
												class="flex-1 rounded-t bg-indigo-500/80"
												style="height: {Math.max(2, (cnt / maxC) * 100)}%;"
											></div>
										{/each}
									</div>
								</div>
							{/if}
						</div>
					</div>
				</div>

			<!-- 5. ATTENTION CELL DOT-PRODUCT & SOFTMAX POPOVER -->
			{:else if pop.type === 'attn-cell'}
				{@const qIdx = pop.qIdx}
				{@const kIdx = pop.kIdx}
				{@const qVec = sliceTHd(lt?.q_rope, qIdx, app.head)}
				{@const kVec = sliceTHd(lt?.k_rope, kIdx, app.kvHead)}
				{@const rawDot = vecDot(qVec, kVec)}
				{@const scaledScore = rawDot / Math.sqrt(hd)}
				{@const sMat = sliceHeadMatrix(lt?.scores, app.head).mat}
				{@const pMat = sliceHeadMatrix(lt?.probs, app.head).mat}
				{@const masked = kIdx > qIdx}

				<div class="space-y-4 text-xs text-slate-700">
					<div class="grid grid-cols-1 gap-3 sm:grid-cols-2">
						<div class="rounded-xl border border-slate-200 p-3">
							<div class="mb-1 font-bold text-indigo-900">
								Query #{qIdx}「{displayTokenText(app.promptTokens[qIdx]?.text ?? '')}」· Head Q{app.head}
							</div>
							<VectorStrip vec={qVec} width={250} height={18} label="q_rope" showNorm={true} />
						</div>
						<div class="rounded-xl border border-slate-200 p-3">
							<div class="mb-1 font-bold text-teal-900">
								Key #{kIdx}「{displayTokenText(app.promptTokens[kIdx]?.text ?? '')}」· 共享 Head KV{app.kvHead}
							</div>
							<VectorStrip vec={kVec} width={250} height={18} label="k_rope" showNorm={true} />
						</div>
					</div>

					<!-- 4-step exact numerical trace -->
					<div class="grid grid-cols-2 gap-2 sm:grid-cols-4">
						<div class="rounded-xl border border-slate-200 bg-slate-50 p-2.5">
							<div class="text-[10px] text-slate-500">① 128维点积 q·k</div>
							<div class="mt-0.5 font-mono text-sm font-bold text-slate-900">
								{fmtFloat(rawDot, 3)}
							</div>
						</div>
						<div class="rounded-xl border border-slate-200 bg-slate-50 p-2.5">
							<div class="text-[10px] text-slate-500">② 缩放 ÷√128 (11.314)</div>
							<div class="mt-0.5 font-mono text-sm font-bold text-slate-900">
								{fmtFloat(scaledScore, 4)}
							</div>
						</div>
						<div class="rounded-xl border border-slate-200 bg-slate-50 p-2.5">
							<div class="text-[10px] text-slate-500">③ 因果掩码 (k ≤ q?)</div>
							<div class="mt-0.5 font-mono text-sm font-bold {masked ? 'text-rose-600' : 'text-emerald-700'}">
								{masked ? '−∞ (未来被遮蔽)' : fmtFloat(sMat[qIdx * T + kIdx] ?? scaledScore, 4)}
							</div>
						</div>
						<div class="rounded-xl border border-indigo-200 bg-indigo-50 p-2.5">
							<div class="text-[10px] text-indigo-700">④ Softmax 注意力权重</div>
							<div class="mt-0.5 font-mono text-sm font-bold text-indigo-900">
								{masked ? '0.00%' : fmtPct(pMat[qIdx * T + kIdx] ?? 0, 2)}
							</div>
						</div>
					</div>

					<!-- Entire Query Row Softmax Distribution -->
					<div class="rounded-xl border border-slate-200 p-3">
						<div class="mb-2 font-bold text-slate-800">
							Query #{qIdx} 对全部可见历史位置 (0..{qIdx}) 的归一化分布
						</div>
						<div class="space-y-1">
							{#each app.promptTokens.slice(0, qIdx + 1) as tok, j (j)}
								{@const sc = sMat[qIdx * T + j] ?? 0}
								{@const pr = pMat[qIdx * T + j] ?? 0}
								<div
									class="grid grid-cols-[80px_70px_1fr_56px] items-center gap-2 rounded px-1.5 py-0.5 font-mono text-[11px] {j ===
									kIdx
										? 'bg-indigo-50 font-bold text-indigo-900 ring-1 ring-indigo-300'
										: ''}"
								>
									<span class="truncate">#{j} {displayTokenText(tok.text)}</span>
									<span class="text-right text-slate-500">s={fmtFloat(sc, 2)}</span>
									<div class="h-3 overflow-hidden rounded bg-slate-100">
										<div
											class="h-full rounded bg-indigo-600"
											style="width: {Math.min(100, pr * 100)}%;"
										></div>
									</div>
									<span class="text-right tabular-nums">{fmtPct(pr, 1)}</span>
								</div>
							{/each}
						</div>
					</div>
				</div>

			<!-- 6. SWIGLU POPOVER -->
			{:else if pop.type === 'swiglu'}
				{@const gateVec = row2D(lt?.gate, app.tokenIdx)}
				{@const upVec = row2D(lt?.up, app.tokenIdx)}
				{@const actVec = row2D(lt?.act, app.tokenIdx)}
				<div class="space-y-4 text-xs text-slate-700">
					<div class="rounded-xl bg-teal-50/70 p-3 text-center">
						<Katex
							displayMode={true}
							math={'\\text{SwiGLU}(h) = \\big(\\text{SiLU}(h W_{\\text{gate}}^\\top) \\odot (h W_{\\text{up}}^\\top)\\big) W_{\\text{down}}^\\top, \\qquad \\text{SiLU}(x) = \\frac{x}{1 + e^{-x}}'}
						/>
					</div>

					<p>
						GPT-2 使用单路两层 MLP（<code class="font-mono">GELU(xW₁ + b₁)W₂ + b₂</code>，扩展比 4×）。Qwen3 改用无偏置<strong>三矩阵门控线性单元 SwiGLU</strong>，中间维度为 <strong>3× hidden_size</strong>（0.6B 为 <code class="font-mono">3072</code>，1.7B 为 <code class="font-mono">6144</code>），使单层 MLP 参数量保持 <code class="font-mono">3 × d × 3d = 9d²</code>（与传统 4× MLP 的 <code class="font-mono">8d²</code> 同量级但表达能力显著更强）。
					</p>

					<div class="rounded-xl border border-slate-200 p-3">
						<div class="mb-2 font-bold text-slate-900">
							Token #{app.tokenIdx} 在 Layer {app.layer} 中激活绝对值最高的前 8 个 SwiGLU 神经元通道
						</div>
						<div class="grid grid-cols-1 gap-1.5 sm:grid-cols-2">
							{#each (() => {
								const arr = Array.from({ length: actVec.length }, (_, i) => ({
									i,
									g: gateVec[i] ?? 0,
									u: upVec[i] ?? 0,
									a: actVec[i] ?? 0
								}));
								arr.sort((x, y) => Math.abs(y.a) - Math.abs(x.a));
								return arr.slice(0, 8);
							})() as ch (ch.i)}
								<div class="flex items-center justify-between rounded-lg bg-slate-50 px-2.5 py-1.5 font-mono text-[11px]">
									<span class="font-bold text-slate-700">通道 #{ch.i}</span>
									<span>
										SiLU({fmtFloat(ch.g, 2)})={fmtFloat(SiLU(ch.g), 2)} × u({fmtFloat(ch.u, 2)}) =
										<strong class={ch.a >= 0 ? 'text-rose-700' : 'text-sky-700'}>
											{fmtFloat(ch.a, 2)}
										</strong>
									</span>
								</div>
							{/each}
						</div>
					</div>
				</div>
			{/if}
		</div>
	</div>
{/if}

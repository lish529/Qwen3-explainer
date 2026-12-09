<script lang="ts">
	import Katex from '#lib/components/common/Katex.svelte';
	import { app } from '#lib/state.svelte';

	function openPop(kind: NonNullable<typeof app.popover>) {
		app.popover = kind;
	}
</script>

<article class="mx-auto max-w-5xl px-4 pt-6 pb-16 text-slate-800">
	<div class="rounded-3xl border border-slate-200/90 bg-white p-6 shadow-xs sm:p-10">
		<div class="mb-6 border-b border-slate-100 pb-6">
			<span
				class="rounded-full bg-indigo-50 px-3 py-1 font-mono text-xs font-semibold text-indigo-700"
			>
				Architecture Deep Dive · 从 GPT-2 (2019) 到 Qwen3 (2025)
			</span>
			<h2 class="mt-3 text-2xl font-extrabold tracking-tight text-slate-900 sm:text-3xl">
				深入拆解 Qwen3-0.6B 与 1.7B：现代大语言模型的真实架构与数据流
			</h2>
			<p class="mt-2 text-sm leading-relaxed text-slate-600">
				Georgia Tech Polo Club 的 <em>Transformer Explainer</em> 用 2019 年的 GPT-2 Small（124M）展示了经典解码器架构。六年过去，从 LLaMA 到 Qwen3，现代大语言模型的主干虽然仍是由「自注意力 + 前馈网络」堆叠而成的自回归 Transformer，但<strong>内部的每一块积木几乎都经历了彻底的工程与数学换代</strong>。本文结合上方画布中的真实张量数据流，逐一拆解这七大核心演进。
			</p>
		</div>

		<!-- Section 1: GPT-2 vs Qwen3 Table -->
		<section class="mb-8">
			<h3 class="mb-3 text-lg font-bold text-slate-900">
				一、一张表看清 GPT-2 Small 与 Qwen3-0.6B / 1.7B 的七大架构代差
			</h3>
			<div class="thin-scroll overflow-x-auto rounded-xl border border-slate-200">
				<table class="w-full border-collapse text-xs">
					<thead class="bg-slate-50 text-left text-slate-600">
						<tr>
							<th class="px-3 py-2.5">架构模块</th>
							<th class="px-3 py-2.5">GPT-2 Small (2019)</th>
							<th class="px-3 py-2.5">Qwen3-0.6B (2025)</th>
							<th class="px-3 py-2.5">Qwen3-1.7B (2025)</th>
						</tr>
					</thead>
					<tbody class="divide-y divide-slate-100">
						<tr>
							<td class="px-3 py-2 font-semibold">词表与分词 (Tokenizer)</td>
							<td class="px-3 py-2">50,257 (英文为主 Byte-BPE)</td>
							<td class="px-3 py-2 font-semibold text-indigo-700">151,936 (多语言 Byte-BPE + 思考控制符)</td>
							<td class="px-3 py-2 font-semibold text-indigo-700">151,936 (完全同词表)</td>
						</tr>
						<tr>
							<td class="px-3 py-2 font-semibold">位置编码 (Position)</td>
							<td class="px-3 py-2">绝对可学习向量相加 (上限 1024)</td>
							<td class="px-3 py-2 font-semibold text-amber-800">RoPE 旋转编码 θ=10⁶ (上限 40,960)</td>
							<td class="px-3 py-2 font-semibold text-amber-800">RoPE 旋转编码 θ=10⁶ (上限 40,960)</td>
						</tr>
						<tr>
							<td class="px-3 py-2 font-semibold">归一化 (Normalization)</td>
							<td class="px-3 py-2">LayerNorm (减均值 + γ, β)</td>
							<td class="px-3 py-2">RMSNorm + <strong>逐头 QK-Norm</strong></td>
							<td class="px-3 py-2">RMSNorm + <strong>逐头 QK-Norm</strong></td>
						</tr>
						<tr>
							<td class="px-3 py-2 font-semibold">注意力机制 (Attention)</td>
							<td class="px-3 py-2">MHA: 12 Q / 12 KV · dₕ=64 (有 bias)</td>
							<td class="px-3 py-2 font-semibold text-teal-800">GQA: 16 Q / 8 KV · dₕ=128 (无 bias)</td>
							<td class="px-3 py-2 font-semibold text-teal-800">GQA: 16 Q / 8 KV · dₕ=128 (无 bias)</td>
						</tr>
						<tr>
							<td class="px-3 py-2 font-semibold">前馈网络 (FFN / MLP)</td>
							<td class="px-3 py-2">两层 GELU (768→3072→768)</td>
							<td class="px-3 py-2">三矩阵 <strong>SwiGLU</strong> (1024→3072→1024)</td>
							<td class="px-3 py-2">三矩阵 <strong>SwiGLU</strong> (2048→6144→2048)</td>
						</tr>
						<tr>
							<td class="px-3 py-2 font-semibold">层数 × 残差维度</td>
							<td class="px-3 py-2 font-mono">12 × 768</td>
							<td class="px-3 py-2 font-mono">28 × 1024</td>
							<td class="px-3 py-2 font-mono">28 × 2048</td>
						</tr>
						<tr>
							<td class="px-3 py-2 font-semibold">精确总参数量</td>
							<td class="px-3 py-2 font-mono">124.44M</td>
							<td class="px-3 py-2 font-mono font-bold">596.05M (非词表 440.47M)</td>
							<td class="px-3 py-2 font-mono font-bold">1,720.57M (非词表 1,409.41M)</td>
						</tr>
					</tbody>
				</table>
			</div>
		</section>

		<!-- Section 2: Mathematical Pipeline -->
		<div class="grid grid-cols-1 gap-6 md:grid-cols-2">
			<section class="rounded-2xl border border-slate-200/80 bg-slate-50/50 p-4">
				<div class="mb-2 flex items-center justify-between">
					<h4 class="text-sm font-bold text-slate-900">1. RMSNorm 与 Pre-Norm 残差高速公路</h4>
					<button
						type="button"
						onclick={() => openPop({ type: 'rmsnorm', target: 'input' })}
						class="font-mono text-[11px] font-semibold text-indigo-600 hover:underline"
					>
						查看真实 γ 向量 →
					</button>
				</div>
				<p class="text-xs leading-relaxed text-slate-600">
					传统 LayerNorm 需要先求均值 <Katex math={'\\mu'} /> 再求方差，而张彪与 Sennrich 提出的
					<strong>RMSNorm</strong> 证明了平移不变性并非必需，仅用均方根缩放即可达到同等收敛效果，减少约 30% 的归一化访存开销：
				</p>
				<div class="mt-2 overflow-x-auto rounded-lg bg-white p-2 text-center">
					<Katex
						math={'\\text{RMSNorm}(x) = \\frac{x}{\\sqrt{\\frac{1}{d}\\sum_{i=1}^d x_i^2 + 10^{-6}}} \\odot \\gamma'}
					/>
				</div>
			</section>

			<section class="rounded-2xl border border-slate-200/80 bg-slate-50/50 p-4">
				<div class="mb-2 flex items-center justify-between">
					<h4 class="text-sm font-bold text-slate-900">2. GQA 分组查询注意力与「超宽投影」细节</h4>
					<button
						type="button"
						onclick={() => openPop({ type: 'weight', matrix: 'q_proj' })}
						class="font-mono text-[11px] font-semibold text-indigo-600 hover:underline"
					>
						查看 W_Q 矩阵 →
					</button>
				</div>
				<p class="text-xs leading-relaxed text-slate-600">
					一个极易被忽略的真实细节：在 <strong>Qwen3-0.6B</strong> 中，<code class="font-mono">hidden_size = 1024</code>，但
					<code class="font-mono">num_attention_heads = 16</code> 且显式指定了 <code class="font-mono">head_dim = 128</code>！这意味着
					<code class="font-mono">q_proj</code> 的输出宽度是 <code class="font-mono">16 × 128 = 2048</code>（是残差维度的 2 倍！），而 8 个 KV 头的输出宽度为 <code class="font-mono">8 × 128 = 1024</code>。每个头因此拥有与 1.7B 模型完全相同的 128 维高分辨率注意力子空间。
				</p>
			</section>

			<section class="rounded-2xl border border-slate-200/80 bg-slate-50/50 p-4">
				<div class="mb-2 flex items-center justify-between">
					<h4 class="text-sm font-bold text-slate-900">3. QK-Norm + RoPE (θ = 1,000,000)</h4>
					<button
						type="button"
						onclick={() => openPop({ type: 'rope' })}
						class="font-mono text-[11px] font-semibold text-indigo-600 hover:underline"
					>
						打开旋转圆盘 →
					</button>
				</div>
				<p class="text-xs leading-relaxed text-slate-600">
					Qwen3 取消了 Qwen2/2.5 的 QKV 线性偏置，改为在每个头的 128 维向量上先执行 <code class="font-mono">q_norm</code> 与 <code class="font-mono">k_norm</code>，随后将第 <Katex math={'i'} /> 维与第 <Katex math={'i+64'} /> 维配对旋转 <Katex math={'m\\theta_i'} />。正交旋转矩阵保持向量模长完全不变（<Katex math={'\\|R_m q\\|_2 = \\|q\\|_2'} />），且内积自动退化为相对距离 <Katex math={'m-n'} /> 的函数。
				</p>
			</section>

			<section class="rounded-2xl border border-slate-200/80 bg-slate-50/50 p-4">
				<div class="mb-2 flex items-center justify-between">
					<h4 class="text-sm font-bold text-slate-900">4. SwiGLU 门控前馈网络与思考模式</h4>
					<button
						type="button"
						onclick={() => openPop({ type: 'swiglu' })}
						class="font-mono text-[11px] font-semibold text-indigo-600 hover:underline"
					>
						查看神经元激活 →
					</button>
				</div>
				<p class="text-xs leading-relaxed text-slate-600">
					SwiGLU 用两条并行线性投影 <code class="font-mono">gate_proj</code> 和 <code class="font-mono">up_proj</code> 的逐元素乘积替代传统单层激活，相当于为每个知识通道配备了一把输入相关的「软锁」。配合词表中原生预留的
					<code class="font-mono">&lt;think&gt;...&lt;/think&gt;</code> 标记，Qwen3 可以在同一个权重模型内无缝切换快思考（直接回答）与慢思考（长思维链推理）。
				</p>
			</section>
		</div>

		<!-- Verification & Reproducibility Note -->
		<div class="mt-8 rounded-2xl border border-indigo-100 bg-indigo-50/50 p-4 text-xs leading-relaxed text-slate-700">
			<div class="font-bold text-indigo-950">🔍 数据真实性与可复现管线说明</div>
			<p class="mt-1">
				本站的数据管线（<code class="font-mono">pipeline/qwen3_ref.py</code>）直接读取 Hugging Face 官方
				<code class="font-mono">Qwen/Qwen3-0.6B</code> 与 <code class="font-mono">Qwen/Qwen3-1.7B</code> 的
				<code class="font-mono">safetensors</code> 权重，用纯 PyTorch 逐步执行并导出每一层的 19 个中间张量、Logit Lens 分布与 8 步自回归解码状态。CI 自动化测试强制要求手写前向传播与官方
				<code class="font-mono">Qwen3ForCausalLM</code> 的最终 Logits 最大绝对误差 <code class="font-mono">&lt; 1e-3</code> 且贪心生成序列 100% 一致，校验通过后方才构建并部署至 GitHub Pages。
			</p>
		</div>
	</div>
</article>

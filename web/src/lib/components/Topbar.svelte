<script lang="ts">
	import { displayTokenText, fmtFloat, fmtParams } from '#lib/format';
	import { app } from '#lib/state.svelte';

	let maxDecodeSteps = $derived(Math.max(0, (app.manifest?.decode.steps.length ?? 1) - 1));
	let models = $derived(app.index?.models ?? []);
	let examples = $derived(app.modelMeta?.examples ?? app.index?.models[0]?.examples ?? []);

	function jumpToCompare() {
		app.deepDiveTab = 'model-compare';
		document.getElementById('deep-dive-section')?.scrollIntoView({ behavior: 'smooth' });
	}
</script>

<header id="tour-topbar" class="sticky top-0 z-30 border-b border-slate-200/90 bg-white/95 backdrop-blur">
	<!-- Top Brand + Model Switcher + Provenance Row -->
	<div class="mx-auto flex max-w-[1680px] flex-wrap items-center justify-between gap-3 px-4 py-2.5">
		<div class="flex flex-wrap items-center gap-3">
			<div class="flex items-center gap-2">
				<div
					class="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-indigo-600 to-violet-600 font-mono text-sm font-bold text-white shadow-sm"
				>
					Q3
				</div>
				<div>
					<div class="flex items-center gap-2">
						<h1 class="text-base font-bold tracking-tight text-slate-900">
							Qwen3 Explainer
						</h1>
						<span
							class="rounded-full bg-indigo-50 px-2 py-0.5 font-mono text-[11px] font-semibold text-indigo-700"
						>
							{app.cfg.num_hidden_layers}L · GQA {app.cfg.num_attention_heads}/{app.cfg.num_key_value_heads} · d={app.cfg.hidden_size}
						</span>
					</div>
					<p class="text-[11px] text-slate-500">
						交互式现代 Transformer 数据流图解（致敬 Polo Club Transformer Explainer）
					</p>
				</div>
			</div>

			<!-- Model Switcher Pills -->
			<div
				id="tour-model-switcher"
				class="flex items-center rounded-lg border border-slate-200 bg-slate-100/80 p-0.5"
			>
				{#each models as m (m.id)}
					{@const active = m.id === app.modelId}
					<button
						type="button"
						onclick={() => app.selectModel(m.id)}
						class="rounded-md px-2.5 py-1 text-xs font-semibold transition-all {active
							? 'bg-white text-indigo-700 shadow-xs'
							: 'text-slate-600 hover:text-slate-900'}"
					>
						{m.name.replace(' (FAKE)', '')}
						<span class="ml-1 font-mono text-[10px] text-slate-400">d={m.hidden_size}</span>
					</button>
				{/each}
				<button
					type="button"
					onclick={jumpToCompare}
					class="ml-1 rounded-md px-2 py-1 text-[11px] font-medium text-indigo-600 hover:bg-indigo-50"
					title="查看 0.6B 与 1.7B 详细架构与预测对比"
				>
					⇄ 对比
				</button>
			</div>
		</div>

		<!-- Data Provenance + Math Verification + Tour Toggle -->
		<div class="flex flex-wrap items-center gap-2">
			{#if app.index?.offlineDemo}
				<span
					class="inline-flex items-center gap-1.5 rounded-full border border-amber-300 bg-amber-50 px-2.5 py-1 text-[11px] font-medium text-amber-800"
					title="当前未检测到 static/data 真实导出包，已启用内置精确公式引擎（真实形状 + 真实 RoPE/RMSNorm/GQA/SwiGLU 计算）。推送 GitHub Actions 后自动替换为 HF 真实权重张量。"
				>
					<span class="h-1.5 w-1.5 rounded-full bg-amber-500"></span>
					架构公式引擎（CI 部署后自动加载 HF 真实权重）
				</span>
			{:else if app.index?.fake}
				<span
					class="inline-flex items-center gap-1.5 rounded-full border border-amber-300 bg-amber-50 px-2.5 py-1 text-[11px] font-medium text-amber-800"
				>
					<span class="h-1.5 w-1.5 rounded-full bg-amber-500"></span>
					开发测试权重（真实维度二进制包）
				</span>
			{:else}
				<span
					class="inline-flex items-center gap-1.5 rounded-full border border-emerald-300 bg-emerald-50 px-2.5 py-1 text-[11px] font-medium text-emerald-800"
					title="所有中间张量均由真实 HuggingFace Qwen3 权重前向传播导出，并通过与 Qwen3ForCausalLM 误差 < 1e-3 校验"
				>
					<span class="h-1.5 w-1.5 rounded-full bg-emerald-500"></span>
					真实权重激活 · {app.modelMeta ? fmtParams(app.modelMeta.params.total) : ''} 参数
				</span>
			{/if}

			{#if app.softmaxCheck}
				<span
					class="hidden items-center gap-1 rounded-full border px-2 py-1 font-mono text-[10px] sm:inline-flex {app.softmaxCheck.valid
						? 'border-slate-200 bg-slate-50 text-slate-600'
						: 'border-rose-200 bg-rose-50 text-rose-700'}"
					title="浏览器现场用导出的未掩码 QK^T/√128 重算因果 Softmax，与导出的注意力概率核对最大绝对误差"
				>
					✓ Softmax 验算 Δ={app.softmaxCheck.maxAbsDiff.toExponential(1)}
				</span>
			{/if}

			<button
				type="button"
				onclick={() => (app.tourOpen = !app.tourOpen)}
				class="rounded-lg border px-2.5 py-1 text-xs font-semibold transition-colors {app.tourOpen
					? 'border-indigo-200 bg-indigo-50 text-indigo-700'
					: 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50'}"
			>
				📖 分步导览 {app.tourOpen ? '收起' : '展开'}
			</button>
		</div>
	</div>

	<!-- Control Strip: Example Prompt + Autoregressive Step + Temperature / Top-k / Top-p -->
	<div class="border-t border-slate-100 bg-slate-50/90">
		<div
			class="mx-auto flex max-w-[1680px] flex-wrap items-center justify-between gap-3 px-4 py-2"
		>
			<!-- Left: Example Selector & Tokenized Prompt / Continuation -->
			<div id="tour-prompt-bar" class="flex min-w-0 flex-1 flex-wrap items-center gap-2">
				<label class="flex items-center gap-1.5 text-xs font-semibold text-slate-600">
					<span>示例</span>
					<select
						value={app.exampleId}
						onchange={(e) => app.selectExample((e.currentTarget as HTMLSelectElement).value)}
						class="rounded-md border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-900 shadow-2xs focus:border-indigo-500 focus:outline-none"
					>
						{#each examples as ex (ex.id)}
							<option value={ex.id}>{ex.title} — {ex.prompt.replace(/\n/g, '↵').slice(0, 26)}</option>
						{/each}
					</select>
				</label>

				<!-- Token Stream Pills -->
				<div
					class="flex max-w-full flex-wrap items-center gap-1 rounded-lg border border-slate-200 bg-white px-2 py-1 shadow-2xs"
				>
					<span class="mr-1 text-[10px] font-semibold tracking-wider text-slate-400 uppercase">
						Prompt
					</span>
					{#each app.promptTokens as tok, idx (idx)}
						{@const isSel = idx === app.tokenIdx}
						<button
							type="button"
							onclick={() => (app.tokenIdx = idx)}
							class="rounded px-1.5 py-0.5 font-mono text-xs transition-all {isSel
								? 'bg-indigo-600 font-semibold text-white shadow-2xs'
								: tok.special
									? 'bg-amber-50 text-amber-800 hover:bg-amber-100'
									: 'bg-slate-100 text-slate-800 hover:bg-indigo-50 hover:text-indigo-700'}"
							title="位置 #{idx} · token_id={tok.id} · UTF-8=[{tok.bytes}]（点击查看该位置向量与注意力行）"
						>
							{displayTokenText(tok.text)}
						</button>
					{/each}

					{#if app.manifest?.generated?.length}
						<span class="mx-1 text-slate-300">→</span>
						{#each app.manifest.generated as gtok, gIdx (gIdx)}
							{@const revealed = gIdx <= app.decodeStep}
							{@const isCurrentPred = gIdx === app.decodeStep}
							<button
								type="button"
								onclick={() => (app.decodeStep = gIdx)}
								class="rounded px-1.5 py-0.5 font-mono text-xs transition-all {isCurrentPred
									? 'border border-emerald-500 bg-emerald-50 font-bold text-emerald-800 ring-2 ring-emerald-400/30'
									: revealed
										? 'bg-emerald-50/70 text-emerald-700 hover:bg-emerald-100'
										: 'border border-dashed border-slate-200 text-slate-400 hover:border-slate-300 hover:text-slate-600'}"
								title="Decode 第 {gIdx + 1} 步贪心输出 token_id={gtok.id}（点击切换到该生成步）"
							>
								{displayTokenText(gtok.text)}
							</button>
						{/each}
					{/if}
				</div>

				<!-- Step Decode Buttons -->
				{#if maxDecodeSteps > 0}
					<div class="flex items-center gap-1">
						<button
							type="button"
							disabled={app.decodeStep <= 0}
							onclick={() => app.stepDecode(-1)}
							class="rounded border border-slate-300 bg-white px-2 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-40"
							title="回退一步生成"
						>
							−1
						</button>
						<button
							type="button"
							disabled={app.decodeStep >= maxDecodeSteps}
							onclick={() => app.stepDecode(1)}
							class="rounded bg-indigo-600 px-2.5 py-1 text-xs font-semibold text-white shadow-2xs hover:bg-indigo-700 disabled:opacity-40"
							title="推进一步自回归生成（观察 KV Cache 与输出分布变化）"
						>
							+1 生成步 ({app.decodeStep + 1}/{maxDecodeSteps + 1})
						</button>
						{#if app.decodeStep > 0}
							<button
								type="button"
								onclick={() => app.resetDecode()}
								class="rounded border border-slate-200 bg-white px-2 py-1 text-[11px] text-slate-600 hover:bg-slate-100"
							>
								重置
							</button>
						{/if}
					</div>
				{/if}
			</div>

			<!-- Right: Sampling Hyperparameters (Temperature, Top-k, Top-p) -->
			<div
				id="tour-sampling-controls"
				class="flex flex-wrap items-center gap-3 rounded-lg border border-slate-200 bg-white px-3 py-1.5 shadow-2xs"
			>
				<div class="flex items-center gap-1.5">
					<span class="text-[11px] font-semibold text-slate-600" title="Temperature 温度系数：缩放 logits z/T">
						Temp
					</span>
					<input
						type="range"
						min="0.05"
						max="2.0"
						step="0.05"
						bind:value={app.temperature}
						class="h-1.5 w-20 accent-indigo-600"
					/>
					<span class="w-8 font-mono text-xs font-semibold text-indigo-700 tabular-nums">
						{fmtFloat(app.temperature, 2)}
					</span>
				</div>

				<div class="h-4 w-px bg-slate-200"></div>

				<div class="flex items-center gap-1.5">
					<span class="text-[11px] font-semibold text-slate-600" title="Top-k 采样：仅保留概率最高的前 k 个候选词">
						Top-k
					</span>
					<input
						type="range"
						min="1"
						max="50"
						step="1"
						bind:value={app.topK}
						class="h-1.5 w-16 accent-indigo-600"
					/>
					<span class="w-6 font-mono text-xs font-semibold text-indigo-700 tabular-nums">
						{app.topK}
					</span>
				</div>

				<div class="h-4 w-px bg-slate-200"></div>

				<div class="flex items-center gap-1.5">
					<span class="text-[11px] font-semibold text-slate-600" title="Top-p 核采样：按概率累加直到达到阈值 p">
						Top-p
					</span>
					<input
						type="range"
						min="0.10"
						max="1.00"
						step="0.05"
						bind:value={app.topP}
						class="h-1.5 w-16 accent-indigo-600"
					/>
					<span class="w-8 font-mono text-xs font-semibold text-indigo-700 tabular-nums">
						{fmtFloat(app.topP, 2)}
					</span>
				</div>

				<button
					type="button"
					onclick={() => {
						app.temperature = 0.6;
						app.topK = 20;
						app.topP = 0.95;
					}}
					class="rounded bg-slate-100 px-1.5 py-0.5 text-[10px] font-medium text-slate-600 hover:bg-indigo-50 hover:text-indigo-700"
					title="应用 Qwen3 官方非思考模式推荐采样参数 (Temp=0.7/0.6, Top-p=0.95, Top-k=20)"
				>
					官方推荐
				</button>
			</div>
		</div>
	</div>
</header>

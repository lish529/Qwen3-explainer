<script lang="ts">
	import { displayTokenText, fmtFloat } from '#lib/format';
	import { app } from '#lib/state.svelte';

	let dropdownOpen = $state(false);
	let samplingDropdownOpen = $state(false);

	let models = $derived(app.index?.models ?? []);
	let examples = $derived(app.modelMeta?.examples ?? app.index?.models[0]?.examples ?? []);
	let maxDecodeSteps = $derived(Math.max(0, (app.manifest?.decode.steps.length ?? 1) - 1));

	// Prompt text + already appended generated tokens + current purple predicted next token
	let committedGeneratedText = $derived(
		(app.manifest?.generated ?? [])
			.slice(0, app.decodeStep)
			.map((t) => t.text)
			.join('')
	);
	let currentPromptDisplay = $derived(
		((app.manifest?.prompt ?? '') + committedGeneratedText).replace(/\n/g, '↵')
	);
	let nextPredictedDisplay = $derived(
		app.predictedToken ? displayTokenText(app.predictedToken.text) : ''
	);
</script>

<svelte:window
	onclick={() => {
		dropdownOpen = false;
		samplingDropdownOpen = false;
	}}
/>

<header
	id="tour-topbar"
	class="relative z-40 flex w-full items-center justify-between gap-5 bg-gradient-to-b from-white via-white/95 to-white/70 px-8 py-2.5 select-none"
>
	<!-- Left: Transformer-Explainer Style Brand + Compact 0.6B / 1.7B Switcher -->
	<div class="flex shrink-0 items-center gap-3">
		<div class="flex items-baseline tracking-tight whitespace-nowrap">
			<span
				class="bg-gradient-to-r from-blue-500 to-purple-600 bg-clip-text text-xl font-extrabold tracking-tight text-transparent"
			>
				QWEN3 EXPLAINER
			</span>
		</div>

		<div
			id="tour-model-switcher"
			class="flex items-center rounded-md border border-gray-200 bg-gray-50 p-0.5 text-xs"
		>
			{#each models as m (m.id)}
				{@const active = m.id === app.modelId}
				<button
					type="button"
					onclick={() => app.selectModel(m.id)}
					class="rounded px-2 py-0.5 font-medium transition {active
						? 'bg-white font-semibold text-purple-700 shadow-2xs'
						: 'text-gray-500 hover:text-gray-800'}"
					title="切换模型规模 ({m.name}, d={m.hidden_size})"
				>
					{m.id.includes('1.7') ? '1.7B' : '0.6B'}
				</button>
			{/each}
		</div>
	</div>

	<!-- Middle: Exact Original InputForm Style [Examples v | prompt + purple predicted ] [Generate] -->
	<div id="tour-input-form" class="flex max-w-3xl min-w-0 flex-1 items-center gap-2">
		<div class="relative flex min-w-0 flex-1 items-stretch">
			<!-- Examples Dropdown Button -->
			<button
				type="button"
				onclick={(e) => {
					e.stopPropagation();
					dropdownOpen = !dropdownOpen;
				}}
				class=" inline-flex shrink-0 items-center gap-1 rounded-s-lg border border-gray-300 bg-white px-3 py-1.5 text-xs font-medium text-gray-800 hover:bg-gray-50"
			>
				<span>Examples</span>
				<svg class="h-3.5 w-3.5 text-gray-500" viewBox="0 0 20 20" fill="currentColor">
					<path
						fill-rule="evenodd"
						d="M5.23 7.21a.75.75 0 011.06.02L10 11.168l3.71-3.938a.75.75 0 111.08 1.04l-4.25 4.5a.75.75 0 01-1.08 0l-4.25-4.5a.75.75 0 01.02-1.06z"
						clip-rule="evenodd"
					/>
				</svg>
			</button>

			{#if dropdownOpen}
				<!-- svelte-ignore a11y_click_events_have_key_events -->
				<!-- svelte-ignore a11y_no_static_element_interactions -->
				<div
					onclick={(e) => e.stopPropagation()}
					class="absolute top-full left-0 z-50 mt-1 w-80 rounded-lg border border-gray-200 bg-white py-1 shadow-lg"
				>
					{#each examples as ex (ex.id)}
						<button
							type="button"
							onclick={() => {
								dropdownOpen = false;
								app.selectExample(ex.id);
							}}
							class="flex w-full items-center justify-between px-3 py-1.5 text-left text-xs hover:bg-gray-50 {ex.id ===
							app.exampleId
								? 'bg-purple-50/70 font-semibold text-purple-700'
								: 'text-gray-700'}"
						>
							<span class="truncate">{ex.prompt.replace(/\n/g, '↵')}</span>
							<span class="ml-2 shrink-0 text-[10px] text-gray-400">{ex.title}</span>
						</button>
					{/each}
				</div>
			{/if}

			<!-- Prompt Box with Inline Purple Predicted Next Token -->
			<div
				class="flex min-w-0 flex-1 items-center overflow-hidden rounded-e-lg border border-l-0 border-gray-300 bg-white px-3 py-1.5 text-sm text-gray-900"
			>
				<div class="flex min-w-0 items-center overflow-x-auto whitespace-nowrap">
					<span class="text-gray-800">{currentPromptDisplay}</span>
					<span
						class="ml-0.5 font-semibold text-purple-600"
						title="当前预测的下一个 Token（点击右侧 Generate 追加入上下文）"
					>
						{nextPredictedDisplay}
					</span>
				</div>
			</div>
		</div>

		<!-- Generate Button (+ Reset when decodeStep > 0) -->
		<button
			type="button"
			disabled={app.decodeStep >= maxDecodeSteps}
			onclick={() => app.stepDecode(1)}
			class="relative shrink-0 rounded-lg border border-gray-300 bg-white px-3.5 py-1.5 text-sm font-medium text-gray-800 shadow-2xs transition hover:border-purple-600 hover:text-purple-600 disabled:cursor-not-allowed disabled:bg-gray-100 disabled:text-gray-400 {app.tourHighlightId ===
			'tour-generate-btn'
				? 'te-pointer-up border-purple-600 text-purple-600'
				: ''}"
		>
			Generate
		</button>

		{#if app.decodeStep > 0}
			<button
				type="button"
				onclick={() => app.resetDecode()}
				class="shrink-0 rounded-lg border border-gray-200 bg-white px-2 py-1.5 text-xs text-gray-500 hover:bg-gray-50 hover:text-gray-800"
				title="重置回初始 Prompt"
			>
				↺
			</button>
		{/if}
	</div>

	<!-- Right: Compact Temperature + Sampling (Top-k / Top-p) + Status Icons -->
	<div class="flex shrink-0 items-center gap-4">
		<!-- Temperature Control -->
		<div
			id="tour-temp-control"
			class="relative flex flex-col gap-0.5 {app.tourHighlightId === 'tour-temp-control'
				? 'te-highlight te-pointer-up px-1'
				: ''}"
		>
			<div class="flex items-center justify-between gap-2 text-[11px] text-gray-500">
				<span>Temperature</span>
				<span class="font-mono font-medium text-gray-800">{fmtFloat(app.temperature, 1)}</span>
			</div>
			<input
				type="range"
				min="0.1"
				max="2.0"
				step="0.1"
				bind:value={app.temperature}
				aria-label="Temperature"
				class="h-1 w-24 cursor-pointer accent-purple-600"
			/>
		</div>

		<!-- Sampling Control (Top-k / Top-p Toggle + Slider, exact original design) -->
		<div
			id="tour-sampling-control"
			class="relative flex flex-col gap-0.5 {app.tourHighlightId === 'tour-sampling-control'
				? 'te-highlight te-pointer-up px-1'
				: ''}"
		>
			<div class="flex items-center justify-between gap-2 text-[11px] text-gray-500">
				<button
					type="button"
					onclick={(e) => {
						e.stopPropagation();
						samplingDropdownOpen = !samplingDropdownOpen;
					}}
					class="inline-flex items-center gap-0.5 font-medium text-gray-600 hover:text-gray-900"
				>
					<span>{app.samplingMode === 'top-k' ? 'Top-k' : 'Top-p'}</span>
					<svg class="h-3 w-3" viewBox="0 0 20 20" fill="currentColor">
						<path
							fill-rule="evenodd"
							d="M5.23 7.21a.75.75 0 011.06.02L10 11.168l3.71-3.938a.75.75 0 111.08 1.04l-4.25 4.5a.75.75 0 01-1.08 0l-4.25-4.5a.75.75 0 01.02-1.06z"
							clip-rule="evenodd"
						/>
					</svg>
				</button>
				<span class="font-mono font-medium text-gray-800">
					{app.samplingMode === 'top-k' ? app.topK : fmtFloat(app.topP, 2)}
				</span>
			</div>

			{#if app.samplingMode === 'top-k'}
				<input
					type="range"
					min="1"
					max="30"
					step="1"
					bind:value={app.topK}
					aria-label="Top-k"
					class="h-1 w-24 cursor-pointer accent-purple-600"
				/>
			{:else}
				<input
					type="range"
					min="0.1"
					max="1.0"
					step="0.05"
					bind:value={app.topP}
					aria-label="Top-p"
					class="h-1 w-24 cursor-pointer accent-purple-600"
				/>
			{/if}

			{#if samplingDropdownOpen}
				<!-- svelte-ignore a11y_click_events_have_key_events -->
				<!-- svelte-ignore a11y_no_static_element_interactions -->
				<div
					onclick={(e) => e.stopPropagation()}
					class="absolute top-full right-0 z-50 mt-1 w-28 rounded-md border border-gray-200 bg-white py-1 text-xs shadow-md"
				>
					<button
						type="button"
						onclick={() => {
							app.samplingMode = 'top-k';
							samplingDropdownOpen = false;
						}}
						class="block w-full px-3 py-1 text-left hover:bg-gray-50 {app.samplingMode === 'top-k'
							? 'font-semibold text-purple-700'
							: 'text-gray-700'}"
					>
						Top-k
					</button>
					<button
						type="button"
						onclick={() => {
							app.samplingMode = 'top-p';
							samplingDropdownOpen = false;
						}}
						class="block w-full px-3 py-1 text-left hover:bg-gray-50 {app.samplingMode === 'top-p'
							? 'font-semibold text-purple-700'
							: 'text-gray-700'}"
					>
						Top-p
					</button>
				</div>
			{/if}
		</div>

		<!-- Subtle Real-Weight Indicator & GitHub Icon -->
		<div class="flex items-center gap-2.5 pl-1">
			<span
				class="inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[10px] {app.index
					?.offlineDemo
					? 'border-amber-200 bg-amber-50 text-amber-700'
					: 'border-emerald-200 bg-emerald-50 text-emerald-700'}"
				title={app.index?.offlineDemo
					? '本地公式演示引擎（CI 部署后自动加载 HF 真实权重）'
					: `已加载 ${app.modelMeta?.name ?? ''} 真实权重激活 · Softmax 验算 Δ=${app.softmaxCheck?.maxAbsDiff.toExponential(1) ?? '0'}`}
			>
				<span
					class="h-1.5 w-1.5 rounded-full {app.index?.offlineDemo
						? 'bg-amber-500'
						: 'bg-emerald-500'}"
				></span>
				{app.index?.offlineDemo ? '公式模式' : '真实权重'}
			</span>

			<a
				href="https://github.com/lish529/Qwen3-explainer"
				target="_blank"
				rel="noreferrer"
				class="text-gray-500 transition hover:text-gray-900"
				title="GitHub Repository"
			>
				<svg class="h-5 w-5" fill="currentColor" viewBox="0 0 24 24">
					<path
						fill-rule="evenodd"
						d="M12.006 2a9.847 9.847 0 0 0-6.484 2.44 10.32 10.32 0 0 0-3.393 6.17 10.48 10.48 0 0 0 1.317 6.955 10.045 10.045 0 0 0 5.4 4.418c.504.095.683-.223.683-.494 0-.245-.01-1.052-.014-1.908-2.78.62-3.366-1.21-3.366-1.21a2.711 2.711 0 0 0-1.11-1.5c-.907-.637.07-.621.07-.621.317.044.62.163.885.346.266.183.487.426.647.71.135.253.318.476.538.655a2.079 2.079 0 0 0 2.37.196c.045-.52.27-1.006.635-1.37-2.219-.259-4.554-1.138-4.554-5.07a4.022 4.022 0 0 1 1.031-2.75 3.77 3.77 0 0 1 .096-2.713s.839-.275 2.749 1.05a9.26 9.26 0 0 1 5.004 0c1.906-1.325 2.74-1.05 2.74-1.05.37.858.406 1.828.101 2.713a4.017 4.017 0 0 1 1.029 2.75c0 3.939-2.339 4.805-4.564 5.058a2.471 2.471 0 0 1 .679 1.897c0 1.372-.012 2.477-.012 2.814 0 .272.18.592.687.492a10.05 10.05 0 0 0 5.388-4.421 10.473 10.473 0 0 0 1.313-6.948 10.32 10.32 0 0 0-3.39-6.165A9.847 9.847 0 0 0 12.007 2Z"
						clip-rule="evenodd"
					/>
				</svg>
			</a>
		</div>
	</div>
</header>

<script lang="ts">
	import { app } from '#lib/state.svelte';

	type OpType = 'rmsnorm' | 'residual-start' | 'residual-end' | 'swiglu-act';

	let {
		type,
		residualGroup = 'attn',
		tall = false,
		label = '',
		highlightId = '',
		onclick
	}: {
		type: OpType;
		residualGroup?: 'attn' | 'mlp';
		tall?: boolean;
		label?: string;
		highlightId?: string;
		onclick?: () => void;
	} = $props();

	let hovered = $state(false);
	let isTourActive = $derived(Boolean(highlightId && app.tourHighlightId === highlightId));
	let active = $derived(
		hovered ||
			isTourActive ||
			((type === 'residual-start' || type === 'residual-end') &&
				app.activeResidual === residualGroup)
	);

	function onEnter() {
		hovered = true;
		if (type === 'residual-start' || type === 'residual-end') {
			app.activeResidual = residualGroup;
		}
	}

	function onLeave() {
		hovered = false;
		if (type === 'residual-start' || type === 'residual-end') {
			app.activeResidual = null;
		}
	}
</script>

<!-- svelte-ignore a11y_click_events_have_key_events -->
<!-- svelte-ignore a11y_no_static_element_interactions -->
<div
	id={highlightId || undefined}
	onmouseenter={onEnter}
	onmouseleave={onLeave}
	onclick={(e) => {
		if (onclick) {
			e.stopPropagation();
			onclick();
		}
	}}
	class="relative z-20 flex w-3.5 shrink-0 flex-col gap-[var(--vector-gap,8px)] select-none {onclick
		? 'cursor-pointer'
		: 'cursor-help'}"
>
	{#each app.promptTokens as _, idx (idx)}
		<div
			class="relative flex w-full items-center justify-center {tall
				? 'h-[calc(var(--vector-height,22px)*3)]'
				: 'h-[var(--vector-height,22px)]'}"
		>
			{#if type === 'residual-start' || type === 'residual-end'}
				{#if idx === 0 && type === 'residual-start'}
					<div
						class="pointer-events-none absolute -top-7 left-6 font-sans text-xs whitespace-nowrap transition-opacity {active
							? 'font-medium text-blue-600 opacity-100'
							: 'text-gray-400 opacity-0'}"
					>
						Residual +
					</div>
				{/if}
				<svg class="h-full w-full overflow-visible">
					{#if idx === 0 && active && type === 'residual-start'}
						<path
							d="M 7 0 Q 7 -14 28 -14"
							fill="none"
							stroke="#3b82f6"
							stroke-width="1.5"
						/>
					{:else if idx === 0 && active && type === 'residual-end'}
						<path
							d="M 7 0 Q 7 -14 -28 -14"
							fill="none"
							stroke="#3b82f6"
							stroke-width="1.5"
						/>
					{/if}
					<line
						x1="7"
						y1="0"
						x2="7"
						y2="100%"
						stroke={active ? '#3b82f6' : '#cbd5e1'}
						stroke-width={active ? 1.5 : 1}
						opacity={active ? 1 : 0.55}
					/>
				</svg>
			{:else if type === 'rmsnorm'}
				<svg viewBox="0 0 14 24" class="h-full w-full overflow-visible">
					{#if !active}
						<circle cx="7" cy="12" r="2.3" fill="#cbd5e1" />
					{:else}
						<path
							d="M 7 1 C 7 6, 11 6, 11 12 C 11 18, 7 18, 7 23"
							fill="none"
							stroke="#2563eb"
							stroke-width="1.5"
						/>
					{/if}
				</svg>
				{#if idx === app.seqLen - 1 && active}
					<div
						class="pointer-events-none absolute top-full left-1/2 z-40 mt-2 -translate-x-1/2 rounded bg-white/95 px-1.5 py-0.5 text-xs font-medium whitespace-nowrap text-blue-600 shadow-xs ring-1 ring-blue-100"
					>
						{label || 'RMSNorm'}
					</div>
				{/if}
			{:else if type === 'swiglu-act'}
				<svg class="h-full w-full overflow-visible">
					{#if !active}
						<circle cx="7" cy="50%" r="2.6" fill="#cbd5e1" />
					{:else}
						<line
							x1="7"
							y1="2"
							x2="7"
							y2="98%"
							stroke="#4f46e5"
							stroke-width="1.8"
							stroke-dasharray="2 3"
						/>
					{/if}
				</svg>
				{#if idx === 0 && active}
					<div
						class="pointer-events-none absolute -top-6 left-1/2 z-40 -translate-x-1/2 rounded bg-white/95 px-1.5 py-0.5 text-xs font-medium whitespace-nowrap text-indigo-600 shadow-xs ring-1 ring-indigo-100"
					>
						{label || 'SiLU ⊙'}
					</div>
				{/if}
			{/if}
		</div>
	{/each}
</div>

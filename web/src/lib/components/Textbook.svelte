<script lang="ts">
	import { onMount } from 'svelte';
	import { app } from '#lib/state.svelte';
	import { TOUR_PAGES } from '#lib/textbookPages';

	let pos = $state({ x: 0, y: 0 });
	let hasDragged = $state(false);
	let dragging = $state(false);
	let dragOffset = $state({ x: 0, y: 0 });
	let cardEl = $state<HTMLElement | null>(null);
	let chapterMenuOpen = $state(false);
	let progressEl = $state<HTMLElement | null>(null);

	const CARD_W = 440;
	const CARD_H = 224;

	let cur = $derived(TOUR_PAGES[app.tourStep] ?? TOUR_PAGES[0]);

	onMount(() => {
		const onResize = () => {
			if (!hasDragged) return;
			pos = {
				x: Math.max(16, Math.min(pos.x, window.innerWidth - CARD_W - 16)),
				y: Math.max(64, Math.min(pos.y, window.innerHeight - CARD_H - 16))
			};
		};
		window.addEventListener('resize', onResize);
		return () => window.removeEventListener('resize', onResize);
	});

	function goToPage(idx: number) {
		const clamped = ((idx % TOUR_PAGES.length) + TOUR_PAGES.length) % TOUR_PAGES.length;
		app.tourStep = clamped;
		const page = TOUR_PAGES[clamped];
		app.tourHighlightId = page.highlightId ?? null;
		page.onEnter?.();
		chapterMenuOpen = false;
	}

	function closeTour() {
		app.tourOpen = false;
		app.tourHighlightId = null;
	}

	function openTour() {
		app.tourOpen = true;
		const page = TOUR_PAGES[app.tourStep];
		app.tourHighlightId = page?.highlightId ?? null;
	}

	function startDrag(e: MouseEvent) {
		if ((e.target as HTMLElement).closest('button')) return;
		if (!hasDragged && cardEl) {
			const r = cardEl.getBoundingClientRect();
			pos = { x: r.left, y: r.top };
			hasDragged = true;
		}
		dragging = true;
		dragOffset = { x: e.clientX - pos.x, y: e.clientY - pos.y };
	}

	function onWindowMove(e: MouseEvent) {
		if (!dragging) return;
		pos = {
			x: Math.max(12, Math.min(window.innerWidth - CARD_W - 12, e.clientX - dragOffset.x)),
			y: Math.max(56, Math.min(window.innerHeight - CARD_H - 12, e.clientY - dragOffset.y))
		};
	}

	function stopDrag() {
		dragging = false;
	}

	function onProgressClick(e: MouseEvent) {
		e.stopPropagation();
		if (!progressEl) return;
		const rect = progressEl.getBoundingClientRect();
		const ratio = Math.max(0, Math.min(0.999, (e.clientX - rect.left) / rect.width));
		goToPage(Math.floor(ratio * TOUR_PAGES.length));
	}
</script>

<svelte:window onmousemove={onWindowMove} onmouseup={stopDrag} />

{#if !app.tourOpen}
	<!-- Floating Book Button at Bottom-Right (exact original Textbook.svelte button!) -->
	<div class="fixed right-7 bottom-7 z-50">
		<button
			type="button"
			onclick={openTour}
			title="打开交互式分步讲解卡片 (Textbook)"
			class="flex h-13 w-13 items-center justify-center rounded-full bg-gradient-to-br from-purple-600 to-blue-500 text-white shadow-lg transition hover:-translate-y-0.5 hover:shadow-xl"
		>
			<svg class="h-6 w-6" fill="currentColor" viewBox="0 0 24 24">
				<path
					d="M11.25 4.533A9.707 9.707 0 006 3a9.735 9.735 0 00-3.25.555.75.75 0 00-.5.707v14.25a.75.75 0 001 .707A8.237 8.237 0 016 18.75c1.995 0 3.823.707 5.25 1.886V4.533zM12.75 20.636A8.214 8.214 0 0118 18.75c.966 0 1.89.166 2.75.47a.75.75 0 001-.708V4.262a.75.75 0 00-.5-.707A9.735 9.735 0 0018 3a9.707 9.707 0 00-5.25 1.533v16.103z"
				/>
			</svg>
		</button>
	</div>
{:else}
	<!-- Floating Draggable Glassmorphism Textbook Card (exact original TextbookCard.svelte!) -->
	<!-- svelte-ignore a11y_no_noninteractive_element_interactions -->
	<div
		bind:this={cardEl}
		role="dialog"
		tabindex="-1"
		aria-label="Interactive Textbook"
		onmousedown={startDrag}
		style={hasDragged
			? `left: ${pos.x}px; top: ${pos.y}px; width: ${CARD_W}px; min-height: ${CARD_H}px;`
			: `right: 28px; bottom: 24px; width: ${CARD_W}px; min-height: ${CARD_H}px;`}
		class="fixed z-50 flex flex-col justify-between rounded-xl border border-gray-200/80 bg-white/82 p-4 shadow-2xl backdrop-blur-md select-none {dragging
			? 'cursor-grabbing'
			: 'cursor-grab'}"
	>
		<!-- Card Header -->
		<div class="flex items-center justify-between gap-2 pb-1.5">
			<div class="relative flex items-center gap-2">
				<button
					type="button"
					onclick={(e) => {
						e.stopPropagation();
						chapterMenuOpen = !chapterMenuOpen;
					}}
					class="rounded bg-blue-50 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-blue-600 hover:bg-blue-100"
					title="点击展开全部章节目录"
				>
					{app.tourStep + 1}/{TOUR_PAGES.length} ▾
				</button>
				<h3 class="text-[15px] font-semibold text-gray-900">{cur.title}</h3>

				{#if chapterMenuOpen}
					<!-- svelte-ignore a11y_click_events_have_key_events -->
					<!-- svelte-ignore a11y_no_static_element_interactions -->
					<div
						onclick={(e) => e.stopPropagation()}
						class="thin-scroll absolute bottom-full left-0 z-50 mb-2 max-h-64 w-72 overflow-y-auto rounded-lg border border-gray-200 bg-white py-1 shadow-xl"
					>
						{#each TOUR_PAGES as p, i (p.id)}
							<button
								type="button"
								onclick={() => goToPage(i)}
								class="flex w-full items-center gap-2 px-3 py-1.5 text-left text-xs hover:bg-gray-50 {i ===
								app.tourStep
									? 'bg-blue-50/70 font-semibold text-blue-700'
									: 'text-gray-700'}"
							>
								<span class="w-4 font-mono text-[10px] text-gray-400">{i + 1}.</span>
								<span class="truncate">{p.title}</span>
							</button>
						{/each}
					</div>
				{/if}
			</div>

			<button
				type="button"
				onclick={closeTour}
				class="rounded-md border border-gray-200 bg-white/80 px-2 py-0.5 text-xs text-gray-500 hover:bg-gray-100 hover:text-gray-800"
				title="最小化为右下角书本按钮"
			>
				✕
			</button>
		</div>

		<!-- Card Body -->
		<div class="tb-body my-1 flex-1 cursor-default text-[13.5px] leading-relaxed text-gray-700">
			{@html cur.content}
		</div>

		<!-- Card Footer Navigation: (<)  [===== progress bar =====]  (>) -->
		<div class="mt-2.5 flex items-center justify-between gap-3 pt-1">
			<button
				type="button"
				onclick={() => goToPage(app.tourStep - 1)}
				aria-label="Previous chapter"
				class="flex h-7 w-7 shrink-0 items-center justify-center rounded-full border border-gray-200 bg-white text-gray-600 shadow-2xs transition hover:border-blue-400 hover:text-blue-600"
			>
				‹
			</button>

			<!-- svelte-ignore a11y_click_events_have_key_events -->
			<!-- svelte-ignore a11y_no_static_element_interactions -->
			<div
				bind:this={progressEl}
				onclick={onProgressClick}
				class="h-1.5 flex-1 cursor-pointer overflow-hidden rounded-full bg-gray-200/90"
				title="点击进度条任意位置跳转章节"
			>
				<div
					style="width: {((app.tourStep + 1) / TOUR_PAGES.length) * 100}%;"
					class="h-full rounded-full bg-gradient-to-r from-blue-500 to-purple-600 transition-all duration-200"
				></div>
			</div>

			<button
				type="button"
				onclick={() => goToPage(app.tourStep + 1)}
				aria-label="Next chapter"
				class="flex h-7 w-7 shrink-0 items-center justify-center rounded-full border border-gray-200 bg-white text-gray-600 shadow-2xs transition hover:border-blue-400 hover:text-blue-600"
			>
				›
			</button>
		</div>
	</div>
{/if}

<style>
	.tb-body :global(p) {
		margin: 0 0 0.45rem 0;
	}
	.tb-body :global(strong) {
		color: #2563eb;
		font-weight: 600;
	}
	.tb-body :global(blockquote) {
		margin: 0.35rem 0;
		font-style: italic;
		color: #2563eb;
		font-size: 0.88rem;
	}
	.tb-body :global(code) {
		background: rgba(241, 245, 249, 0.9);
		padding: 0.08rem 0.3rem;
		border-radius: 4px;
		font-size: 0.8rem;
	}
	.tb-body :global(span.blue) {
		color: #2563eb;
		font-weight: 600;
	}
	.tb-body :global(span.red) {
		color: #dc2626;
		font-weight: 600;
	}
	.tb-body :global(span.green) {
		color: #16a34a;
		font-weight: 600;
	}
	.tb-body :global(.numbered-list) {
		display: flex;
		flex-direction: column;
		gap: 0.3rem;
		margin-top: 0.25rem;
	}
	.tb-body :global(.numbered-item) {
		display: flex;
		align-items: flex-start;
		gap: 0.5rem;
		font-size: 0.82rem;
		line-height: 1.35;
	}
	.tb-body :global(.number-circle) {
		display: inline-flex;
		align-items: center;
		justify-content: center;
		width: 1.05rem;
		height: 1.05rem;
		margin-top: 0.1rem;
		border-radius: 9999px;
		background: linear-gradient(135deg, #3b82f6, #2563eb);
		color: white;
		font-size: 0.68rem;
		font-weight: 700;
		flex-shrink: 0;
	}
</style>

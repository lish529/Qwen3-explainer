<script lang="ts">
	import Katex from '#lib/components/common/Katex.svelte';
	import { app } from '#lib/state.svelte';
	import { TOUR_PAGES } from '#lib/textbookPages';

	let cur = $derived(TOUR_PAGES[app.tourStep] ?? TOUR_PAGES[0]);

	function go(idx: number) {
		const next = Math.max(0, Math.min(TOUR_PAGES.length - 1, idx));
		app.tourStep = next;
		TOUR_PAGES[next]?.onEnter?.();
	}

	// Highlight the target DOM element of the active Textbook chapter
	$effect(() => {
		if (typeof document === 'undefined') return;
		const prev = document.querySelectorAll('.tour-highlight');
		prev.forEach((el) => el.classList.remove('tour-highlight'));

		if (!app.tourOpen) return;
		const tid = cur?.targetId;
		if (!tid) return;
		const el = document.getElementById(tid);
		if (el) {
			el.classList.add('tour-highlight');
		}
		return () => {
			el?.classList.remove('tour-highlight');
		};
	});
</script>

{#if app.tourOpen}
	<section class="mx-auto max-w-[1680px] px-4 pt-3">
		<div
			class="rounded-2xl border border-indigo-200/90 bg-gradient-to-r from-indigo-50/80 via-white to-violet-50/70 p-3.5 shadow-xs"
		>
			<!-- Chapter Pills -->
			<div class="thin-scroll mb-2.5 flex items-center gap-1 overflow-x-auto pb-1">
				{#each TOUR_PAGES as p, idx (p.id)}
					{@const active = idx === app.tourStep}
					<button
						type="button"
						onclick={() => go(idx)}
						class="shrink-0 rounded-full px-2.5 py-0.5 text-[11px] font-semibold transition {active
							? 'bg-indigo-600 text-white shadow-2xs'
							: 'bg-white/90 text-slate-600 hover:bg-indigo-100 hover:text-indigo-800'}"
					>
						{p.short}
					</button>
				{/each}
			</div>

			<!-- Active Chapter Body + Formula + Prev/Next -->
			<div class="flex flex-col justify-between gap-3 lg:flex-row lg:items-center">
				<div class="min-w-0 flex-1">
					<div class="flex items-center gap-2">
						<span
							class="rounded bg-indigo-100 px-1.5 py-0.5 font-mono text-[10px] font-bold text-indigo-800"
						>
							导览 {app.tourStep + 1} / {TOUR_PAGES.length}
						</span>
						<h2 class="text-sm font-bold text-slate-900">{cur.title}</h2>
					</div>
					<p class="mt-1 text-xs leading-relaxed text-slate-700">
						{@html cur.body}
					</p>
				</div>

				{#if cur.formula}
					<div
						class="shrink-0 rounded-xl border border-indigo-100 bg-white px-3.5 py-2 shadow-2xs"
					>
						<Katex math={cur.formula} class="text-xs" />
					</div>
				{/if}

				<div class="flex shrink-0 items-center gap-1.5">
					<button
						type="button"
						disabled={app.tourStep <= 0}
						onclick={() => go(app.tourStep - 1)}
						class="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50 disabled:opacity-40"
					>
						← 上一页
					</button>
					<button
						type="button"
						disabled={app.tourStep >= TOUR_PAGES.length - 1}
						onclick={() => go(app.tourStep + 1)}
						class="rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white shadow-2xs hover:bg-indigo-700 disabled:opacity-40"
					>
						下一页 →
					</button>
				</div>
			</div>
		</div>
	</section>
{/if}

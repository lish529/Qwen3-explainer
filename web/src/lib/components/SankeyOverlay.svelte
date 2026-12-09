<script lang="ts">
	import { onMount, tick } from 'svelte';
	import { app } from '#lib/state.svelte';
	import type { PopoverKind } from '#lib/types';

	let { hostEl }: { hostEl: HTMLElement | null } = $props();

	interface RibbonItem {
		id: string;
		d: string;
		gradient: string;
		opacity: number;
		hoverOpacity?: number;
		stroke?: boolean;
		tip?: string;
		popover?: PopoverKind;
	}

	let backPaths = $state<RibbonItem[]>([]);
	let frontPaths = $state<RibbonItem[]>([]);
	let residualLines = $state<{ d: string; active: boolean }[]>([]);
	let hoveredId = $state<string | null>(null);

	function relRect(el: Element, hostRect: DOMRect) {
		const r = el.getBoundingClientRect();
		return {
			left: r.left - hostRect.left,
			right: r.right - hostRect.left,
			top: r.top - hostRect.top,
			bottom: r.bottom - hostRect.top,
			width: r.width,
			height: r.height
		};
	}

	function ribbonD(
		s: ReturnType<typeof relRect>,
		t: ReturnType<typeof relRect>,
		leadRight = 0,
		leadLeft = 0
	): string {
		const x0 = s.right + leadRight;
		const x1 = t.left - leadLeft;
		const span = Math.max(16, Math.abs(x1 - x0) * 0.46);
		let d = '';
		if (leadRight > 0) {
			d += `M ${s.right} ${s.top} L ${x0} ${s.top} `;
		} else {
			d += `M ${s.right} ${s.top} `;
		}
		d += `C ${x0 + span} ${s.top}, ${x1 - span} ${t.top}, ${x1} ${t.top} `;
		if (leadLeft > 0) d += `L ${t.left} ${t.top} `;
		d += `L ${t.left} ${t.bottom} `;
		if (leadLeft > 0) d += `L ${x1} ${t.bottom} `;
		d += `C ${x1 - span} ${t.bottom}, ${x0 + span} ${s.bottom}, ${x0} ${s.bottom} `;
		if (leadRight > 0) d += `L ${s.right} ${s.bottom} `;
		d += 'Z';
		return d;
	}

	function recompute() {
		if (!hostEl) return;
		const hr = hostEl.getBoundingClientRect();
		if (hr.width === 0 || hr.height === 0) return;

		const qAll = (key: string) =>
			Array.from(hostEl!.querySelectorAll(`[data-sankey="${key}"]`)).map((el) =>
				relRect(el, hr)
			);
		const qOne = (key: string) => {
			const el = hostEl!.querySelector(`[data-sankey="${key}"]`);
			return el ? relRect(el, hr) : null;
		};

		const nextBack: RibbonItem[] = [];
		const nextFront: RibbonItem[] = [];

		// 1. Embedding -> Block QKV input
		const embOut = qAll('emb-out');
		const qkvIn = qAll('qkv-in');
		for (let i = 0; i < Math.min(embOut.length, qkvIn.length); i++) {
			nextFront.push({
				id: `emb-${i}`,
				d: ribbonD(embOut[i], qkvIn[i]),
				gradient: 'grad-gray-white-blue',
				opacity: 0.42
			});
		}

		// 2. Block QKV input -> QKV x3 stack (clickable: opens W_Q / W_K / W_V calculation)
		const qkvStack = qAll('qkv-stack');
		for (let i = 0; i < Math.min(qkvIn.length, qkvStack.length); i++) {
			nextFront.push({
				id: `qkv-proj-${i}`,
				d: ribbonD(qkvIn[i], qkvStack[i], 22, 0),
				gradient: app.layer === 0 ? 'grad-gray-blue' : 'grad-trans-blue',
				opacity: 0.34,
				hoverOpacity: 0.82,
				tip: '点击查看 GQA Q/K/V 线性投影矩阵乘法',
				popover: { type: 'weight', matrix: 'q_proj' }
			});
		}

		// 3. Background faint Q/K/V full sub-vectors -> Head Card Key/Query/Value
		const qFull = qAll('qkv-q-full');
		const kFull = qAll('qkv-k-full');
		const vFull = qAll('qkv-v-full');
		const hKey = qAll('head-key');
		const hQuery = qAll('head-query');
		const hVal = qAll('head-val');

		for (let i = 0; i < Math.min(qFull.length, hQuery.length); i++) {
			nextBack.push({
				id: `bg-q-${i}`,
				d: ribbonD(qFull[i], hQuery[i]),
				gradient: 'grad-blue-soft',
				opacity: 0.16
			});
		}
		for (let i = 0; i < Math.min(kFull.length, hKey.length); i++) {
			nextBack.push({
				id: `bg-k-${i}`,
				d: ribbonD(kFull[i], hKey[i]),
				gradient: 'grad-red-soft',
				opacity: 0.16
			});
		}
		for (let i = 0; i < Math.min(vFull.length, hVal.length); i++) {
			nextBack.push({
				id: `bg-v-${i}`,
				d: ribbonD(vFull[i], hVal[i]),
				gradient: 'grad-green-soft',
				opacity: 0.16
			});
		}

		// 3b. Foreground bright active head slice -> Head Card Key/Query/Value
		const qSlice = qAll('qkv-q-slice');
		const kSlice = qAll('qkv-k-slice');
		const vSlice = qAll('qkv-v-slice');
		for (let i = 0; i < Math.min(qSlice.length, hQuery.length); i++) {
			nextFront.push({
				id: `fg-q-${i}`,
				d: ribbonD(qSlice[i], hQuery[i]),
				gradient: 'grad-blue-solid',
				opacity: 0.55
			});
		}
		for (let i = 0; i < Math.min(kSlice.length, hKey.length); i++) {
			nextFront.push({
				id: `fg-k-${i}`,
				d: ribbonD(kSlice[i], hKey[i]),
				gradient: 'grad-red-solid',
				opacity: 0.55
			});
		}
		for (let i = 0; i < Math.min(vSlice.length, hVal.length); i++) {
			nextFront.push({
				id: `fg-v-${i}`,
				d: ribbonD(vSlice[i], hVal[i]),
				gradient: 'grad-green-solid',
				opacity: 0.55
			});
		}

		// 4. Inside Head Card: Key -> Matrix columns (orthogonal rounded stroke) & Query -> Matrix rows
		for (let i = 0; i < hKey.length; i++) {
			const colTarget = qOne(`attn-col-${i}`);
			if (colTarget) {
				const sy = hKey[i].top + hKey[i].height / 2;
				const tx = colTarget.left + colTarget.width / 2;
				const r = Math.min(14, Math.max(4, Math.abs(tx - hKey[i].right) * 0.25));
				const d =
					sy < colTarget.top
						? `M ${hKey[i].right} ${sy} L ${tx - r} ${sy} Q ${tx} ${sy} ${tx} ${sy + r} L ${tx} ${colTarget.bottom}`
						: `M ${hKey[i].right} ${sy} L ${tx} ${colTarget.bottom}`;
				nextFront.push({
					id: `k-mat-${i}`,
					d,
					gradient: 'grad-red-purple',
					opacity: 0.55,
					stroke: true
				});
			}
		}
		for (let i = 0; i < hQuery.length; i++) {
			const rowTarget = qOne(`attn-row-${i}`);
			if (rowTarget) {
				const sy = hQuery[i].top + hQuery[i].height / 2;
				const ty = rowTarget.top + rowTarget.height / 2;
				const span = Math.max(14, (rowTarget.left - hQuery[i].right) * 0.45);
				const d = `M ${hQuery[i].right} ${sy} C ${hQuery[i].right + span} ${sy}, ${rowTarget.left - span} ${ty}, ${rowTarget.left} ${ty} L ${rowTarget.right} ${ty}`;
				nextFront.push({
					id: `q-mat-${i}`,
					d,
					gradient: 'grad-blue-purple',
					opacity: 0.55,
					stroke: true
				});
			}
		}

		// 5. Matrix Out + Value Group -> Head Out Group (clickable -> W_O)
		const matOut = qOne('attn-matrix-out');
		const valBox = qOne('head-val-box');
		const outBox = qOne('head-out-box');
		if (valBox && outBox) {
			nextFront.push({
				id: 'val-to-out',
				d: ribbonD(valBox, outBox),
				gradient: 'grad-green-purple',
				opacity: 0.28,
				hoverOpacity: 0.75,
				tip: '点击查看多头拼接与 W_O 输出投影计算',
				popover: { type: 'weight', matrix: 'o_proj' }
			});
		}
		if (matOut && outBox) {
			nextFront.push({
				id: 'mat-to-out',
				d: ribbonD(matOut, outBox),
				gradient: 'grad-trans-purple',
				opacity: 0.34,
				hoverOpacity: 0.78,
				tip: '点击查看多头拼接与 W_O 输出投影计算',
				popover: { type: 'weight', matrix: 'o_proj' }
			});
		}

		// 6. Head Out -> MLP Initial
		const hOut = qAll('head-out');
		const mlpIn = qAll('mlp-in');
		const mlpInSlice = qAll('mlp-in-slice');
		for (let i = 0; i < Math.min(hOut.length, mlpIn.length); i++) {
			nextBack.push({
				id: `bg-hout-${i}`,
				d: ribbonD(hOut[i], mlpIn[i]),
				gradient: 'grad-trans-purple',
				opacity: 0.22
			});
		}
		for (let i = 0; i < Math.min(hOut.length, mlpInSlice.length); i++) {
			nextFront.push({
				id: `fg-hout-${i}`,
				d: ribbonD(hOut[i], mlpInSlice[i]),
				gradient: 'grad-purple-solid',
				opacity: 0.65
			});
		}

		// 7. MLP Initial -> SwiGLU 3x Mid (clickable -> gate_proj / up_proj)
		const mlpMid = qAll('mlp-mid');
		for (let i = 0; i < Math.min(mlpIn.length, mlpMid.length); i++) {
			nextFront.push({
				id: `mlp-up-${i}`,
				d: ribbonD(mlpIn[i], mlpMid[i], 28, 0),
				gradient: 'grad-purple-indigo',
				opacity: 0.32,
				hoverOpacity: 0.75,
				tip: '点击查看 SwiGLU 双分支 (W_gate / W_up) 升维与 SiLU 门控',
				popover: { type: 'swiglu' }
			});
		}

		// 8. SwiGLU 3x Mid -> MLP Out (clickable -> down_proj)
		const mlpOut = qAll('mlp-out');
		for (let i = 0; i < Math.min(mlpMid.length, mlpOut.length); i++) {
			nextFront.push({
				id: `mlp-down-${i}`,
				d: ribbonD(mlpMid[i], mlpOut[i], 14, 16),
				gradient: 'grad-indigo-blue',
				opacity: 0.32,
				hoverOpacity: 0.75,
				tip: '点击查看 SwiGLU W_down 下投影矩阵乘法',
				popover: { type: 'weight', matrix: 'down_proj' }
			});
		}

		// 9. MLP Out -> Subsequent Blocks Final
		const finalVecs = qAll('blocks-final');
		const isLastLayer = app.layer === app.cfg.num_hidden_layers - 1;
		for (let i = 0; i < Math.min(mlpOut.length, finalVecs.length); i++) {
			nextFront.push({
				id: `to-final-${i}`,
				d: ribbonD(mlpOut[i], finalVecs[i]),
				gradient: isLastLayer ? 'grad-blue-solid-soft' : 'grad-blue-white-blue',
				opacity: isLastLayer ? 0.45 : 0.55
			});
		}

		// 10. Last Token Final Vector -> Probabilities Vocab Column (clickable -> Tied LM Head)
		const lastTok = finalVecs[finalVecs.length - 1];
		const probAnchor = qOne('prob-vocab-anchor');
		if (lastTok && probAnchor) {
			nextFront.push({
				id: 'final-to-logits',
				d: ribbonD(lastTok, probAnchor),
				gradient: 'grad-blue-gray',
				opacity: 0.42,
				hoverOpacity: 0.88,
				tip: '点击查看共享权重 LM Head (W_embedᵀ) Logits 计算',
				popover: { type: 'weight', matrix: 'embed' }
			});
		}

		// Overhead Residual Connector Lines (when hovered or highlighted)
		const nextRes: { d: string; active: boolean }[] = [];
		const rAttnS = hostEl.querySelector('#op-attn-res-start');
		const rAttnE = hostEl.querySelector('#op-attn-res-end');
		if (rAttnS && rAttnE) {
			const rs = relRect(rAttnS, hr);
			const re = relRect(rAttnE, hr);
			nextRes.push({
				d: `M ${rs.left + 35} ${rs.top - 14} L ${re.left - 21} ${re.top - 14}`,
				active: app.activeResidual === 'attn' || app.tourHighlightId === 'op-attn-res-start'
			});
		}
		const rMlpS = hostEl.querySelector('#op-mlp-res-start');
		const rMlpE = hostEl.querySelector('#op-mlp-res-end');
		if (rMlpS && rMlpE) {
			const rs = relRect(rMlpS, hr);
			const re = relRect(rMlpE, hr);
			nextRes.push({
				d: `M ${rs.left + 35} ${rs.top - 14} L ${re.left - 21} ${re.top - 14}`,
				active: app.activeResidual === 'mlp'
			});
		}

		backPaths = nextBack;
		frontPaths = nextFront;
		residualLines = nextRes;
	}

	onMount(() => {
		if (!hostEl) return;
		const ro = new ResizeObserver(() => recompute());
		ro.observe(hostEl);
		window.addEventListener('resize', recompute);
		recompute();
		return () => {
			ro.disconnect();
			window.removeEventListener('resize', recompute);
		};
	});

	$effect(() => {
		// Re-run whenever layoutRevision, layer, head, expandedBlock, or seqLen changes
		const _rev = [
			app.layoutRevision,
			app.layer,
			app.head,
			app.expandedBlock,
			app.seqLen,
			app.activeResidual,
			app.tourHighlightId
		];
		void _rev;
		tick().then(() => {
			recompute();
			setTimeout(recompute, 60);
			setTimeout(recompute, 260);
		});
	});
</script>

<!-- Background Sankey Layer (behind HeadStack cards) -->
<svg class="pointer-events-none absolute inset-0 z-[2] h-full w-full overflow-visible">
	<defs>
		<linearGradient id="grad-blue-soft" x1="0%" y1="0%" x2="100%" y2="0%">
			<stop offset="0%" stop-color="#bfdbfe" />
			<stop offset="100%" stop-color="#bfdbfe" />
		</linearGradient>
		<linearGradient id="grad-red-soft" x1="0%" y1="0%" x2="100%" y2="0%">
			<stop offset="0%" stop-color="#fecaca" />
			<stop offset="100%" stop-color="#fecaca" />
		</linearGradient>
		<linearGradient id="grad-green-soft" x1="0%" y1="0%" x2="100%" y2="0%">
			<stop offset="0%" stop-color="#bbf7d0" />
			<stop offset="100%" stop-color="#bbf7d0" />
		</linearGradient>
		<linearGradient id="grad-trans-purple" x1="0%" y1="0%" x2="100%" y2="0%">
			<stop offset="0%" stop-color="#e9d5ff" stop-opacity="0.05" />
			<stop offset="100%" stop-color="#e9d5ff" stop-opacity="0.95" />
		</linearGradient>
	</defs>
	{#each backPaths as p (p.id)}
		<path d={p.d} fill="url(#{p.gradient})" opacity={p.opacity} />
	{/each}
</svg>

<!-- Foreground Sankey Layer (renders ABOVE white HeadCard surface z-[8], BELOW interactive vectors/buttons z-[25]) -->
<svg class="pointer-events-none absolute inset-0 z-[15] h-full w-full overflow-visible">
	<defs>
		<linearGradient id="grad-gray-white-blue" x1="0%" y1="0%" x2="100%" y2="0%">
			<stop offset="0%" stop-color="#e5e7eb" />
			<stop offset="50%" stop-color="#ffffff" />
			<stop offset="100%" stop-color="#bfdbfe" stop-opacity="0.8" />
		</linearGradient>
		<linearGradient id="grad-gray-blue" x1="0%" y1="0%" x2="100%" y2="0%">
			<stop offset="0%" stop-color="#e5e7eb" />
			<stop offset="100%" stop-color="#bfdbfe" />
		</linearGradient>
		<linearGradient id="grad-trans-blue" x1="0%" y1="0%" x2="100%" y2="0%">
			<stop offset="0%" stop-color="#bfdbfe" stop-opacity="0.5" />
			<stop offset="100%" stop-color="#bfdbfe" />
		</linearGradient>
		<linearGradient id="grad-blue-solid" x1="0%" y1="0%" x2="100%" y2="0%">
			<stop offset="0%" stop-color="#93c5fd" />
			<stop offset="100%" stop-color="#93c5fd" />
		</linearGradient>
		<linearGradient id="grad-red-solid" x1="0%" y1="0%" x2="100%" y2="0%">
			<stop offset="0%" stop-color="#fca5a5" />
			<stop offset="100%" stop-color="#fca5a5" />
		</linearGradient>
		<linearGradient id="grad-green-solid" x1="0%" y1="0%" x2="100%" y2="0%">
			<stop offset="0%" stop-color="#86efac" />
			<stop offset="100%" stop-color="#86efac" />
		</linearGradient>
		<linearGradient id="grad-red-purple" x1="0%" y1="0%" x2="100%" y2="0%">
			<stop offset="0%" stop-color="#fca5a5" />
			<stop offset="100%" stop-color="#d8b4fe" />
		</linearGradient>
		<linearGradient id="grad-blue-purple" x1="0%" y1="0%" x2="100%" y2="0%">
			<stop offset="0%" stop-color="#93c5fd" />
			<stop offset="100%" stop-color="#d8b4fe" />
		</linearGradient>
		<linearGradient id="grad-green-purple" x1="0%" y1="0%" x2="100%" y2="0%">
			<stop offset="0%" stop-color="#bbf7d0" />
			<stop offset="100%" stop-color="#e9d5ff" />
		</linearGradient>
		<linearGradient id="grad-purple-solid" x1="0%" y1="0%" x2="100%" y2="0%">
			<stop offset="0%" stop-color="#c084fc" />
			<stop offset="100%" stop-color="#c084fc" />
		</linearGradient>
		<linearGradient id="grad-purple-indigo" x1="0%" y1="0%" x2="100%" y2="0%">
			<stop offset="0%" stop-color="#e9d5ff" />
			<stop offset="100%" stop-color="#c7d2fe" />
		</linearGradient>
		<linearGradient id="grad-indigo-blue" x1="0%" y1="0%" x2="100%" y2="0%">
			<stop offset="0%" stop-color="#c7d2fe" />
			<stop offset="100%" stop-color="#bfdbfe" />
		</linearGradient>
		<linearGradient id="grad-blue-white-blue" x1="0%" y1="0%" x2="100%" y2="0%">
			<stop offset="0%" stop-color="#93c5fd" />
			<stop offset="40%" stop-color="#dbeafe" stop-opacity="0.32" />
			<stop offset="60%" stop-color="#dbeafe" stop-opacity="0.32" />
			<stop offset="100%" stop-color="#93c5fd" />
		</linearGradient>
		<linearGradient id="grad-blue-solid-soft" x1="0%" y1="0%" x2="100%" y2="0%">
			<stop offset="0%" stop-color="#bfdbfe" />
			<stop offset="100%" stop-color="#bfdbfe" />
		</linearGradient>
		<linearGradient id="grad-blue-gray" x1="0%" y1="0%" x2="100%" y2="0%">
			<stop offset="0%" stop-color="#bfdbfe" />
			<stop offset="65%" stop-color="#e5e7eb" />
			<stop offset="100%" stop-color="#f3f4f6" stop-opacity="0.3" />
		</linearGradient>
	</defs>

	{#each frontPaths as p (p.id)}
		{@const isGroupHover =
			hoveredId &&
			p.tip &&
			frontPaths.find((x) => x.id === hoveredId)?.tip === p.tip}
		<!-- svelte-ignore a11y_click_events_have_key_events -->
		<!-- svelte-ignore a11y_no_static_element_interactions -->
		<path
			d={p.d}
			fill={p.stroke ? 'none' : `url(#${p.gradient})`}
			stroke={p.stroke ? `url(#${p.gradient})` : 'none'}
			stroke-width={p.stroke ? 1.8 : 0}
			opacity={isGroupHover ? (p.hoverOpacity ?? 0.85) : p.opacity}
			class="transition-opacity duration-150 {p.popover
				? 'pointer-events-auto cursor-pointer'
				: 'pointer-events-none'}"
			onmouseenter={(e) => {
				if (p.tip) {
					hoveredId = p.id;
					app.cursorTooltip = { text: p.tip, x: e.clientX, y: e.clientY };
				}
			}}
			onmousemove={(e) => {
				if (p.tip && app.cursorTooltip) {
					app.cursorTooltip = { text: p.tip, x: e.clientX, y: e.clientY };
				}
			}}
			onmouseleave={() => {
				if (hoveredId === p.id) {
					hoveredId = null;
					app.cursorTooltip = null;
				}
			}}
			onclick={(e) => {
				if (p.popover) {
					e.stopPropagation();
					app.cursorTooltip = null;
					app.popover = p.popover;
				}
			}}
		/>
	{/each}

	{#each residualLines as rl, idx (idx)}
		{#if rl.active}
			<path
				d={rl.d}
				fill="none"
				stroke="#3b82f6"
				stroke-width="1.5"
				stroke-dasharray="4 3"
			/>
		{/if}
	{/each}
</svg>

{#if app.cursorTooltip}
	<div
		style="left: {app.cursorTooltip.x + 12}px; top: {app.cursorTooltip.y + 12}px;"
		class="pointer-events-none fixed z-[140] flex items-center gap-1.5 rounded-md border border-gray-200 bg-white px-2.5 py-1 text-xs font-light whitespace-nowrap text-gray-600 shadow-lg"
	>
		<span>{app.cursorTooltip.text}</span>
		<span class="text-gray-400">⤢</span>
	</div>
{/if}

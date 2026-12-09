<script lang="ts">
	import katex from 'katex';

	let {
		math,
		displayMode = false,
		class: className = ''
	}: {
		math: string;
		displayMode?: boolean;
		class?: string;
	} = $props();

	let html = $derived(
		katex.renderToString(math, {
			displayMode,
			throwOnError: false,
			strict: false
		})
	);
</script>

<span class={className}>{@html html}</span>

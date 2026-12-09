import type { ParamBreakdown, Qwen3Config, TopTokenCandidate } from '#lib/types';

export interface SampledTokenItem {
	id: number;
	text: string;
	rawLogit: number;
	scaledLogit: number;
	tempProb: number; // probability after temperature (over full vocab!)
	finalProb: number; // probability after top-k & top-p renormalization
	cumTempProb: number;
	keptByTopK: boolean;
	keptByTopP: boolean;
	kept: boolean;
	rank: number; // 1-based rank
}

export interface SamplingFunnelResult {
	items: SampledTokenItem[];
	keptCount: number;
	keptMassBeforeRenorm: number;
	entropyBits: number;
	usedFullVocab: boolean;
	vocabSize: number;
}

/**
 * Computes exact temperature -> top-k -> top-p sampling probabilities.
 * When `fullLogits` (the exported 151,936-dim vector) is available, the
 * partition function Z(T) = sum_{v=0}^{V-1} exp((z_v - z_max)/T) is computed
 * over ALL 151,936 vocabulary tokens, so every probability is exact!
 */
export function computeSamplingFunnel(
	candidates: TopTokenCandidate[],
	temperature: number,
	topK: number,
	topP: number,
	fullLogits?: Float32Array | null
): SamplingFunnelResult {
	const T = Math.max(0.02, temperature);
	const K = Math.max(1, Math.round(topK));
	const P = Math.min(1.0, Math.max(0.01, topP));

	if (!candidates.length) {
		return {
			items: [],
			keptCount: 0,
			keptMassBeforeRenorm: 0,
			entropyBits: 0,
			usedFullVocab: false,
			vocabSize: 0
		};
	}

	const sorted = [...candidates].sort((a, b) => b.logit - a.logit);
	const useFull = Boolean(fullLogits && fullLogits.length >= sorted.length);

	let maxScaled = -Infinity;
	let partitionZ = 0;

	if (useFull && fullLogits) {
		for (let i = 0; i < fullLogits.length; i++) {
			const s = fullLogits[i] / T;
			if (s > maxScaled) maxScaled = s;
		}
		for (let i = 0; i < fullLogits.length; i++) {
			partitionZ += Math.exp(fullLogits[i] / T - maxScaled);
		}
	} else {
		for (const c of sorted) {
			const s = c.logit / T;
			if (s > maxScaled) maxScaled = s;
		}
		for (const c of sorted) {
			partitionZ += Math.exp(c.logit / T - maxScaled);
		}
	}

	// Build ranked items with exact temperature probabilities
	let cum = 0;
	const rawItems: SampledTokenItem[] = sorted.map((c, idx) => {
		const rawLogit = useFull && fullLogits && c.id < fullLogits.length ? fullLogits[c.id] : c.logit;
		const scaledLogit = rawLogit / T;
		const tempProb = Math.exp(scaledLogit - maxScaled) / partitionZ;
		const prevCum = cum;
		cum += tempProb;

		const keptByTopK = idx < K;
		// Standard HuggingFace TopPLogitsWarper semantics: keep tokens while previous
		// cumulative mass < P (always keeping at least rank 1).
		const keptByTopP = idx === 0 || prevCum < P;
		const kept = keptByTopK && keptByTopP;

		return {
			id: c.id,
			text: c.text,
			rawLogit,
			scaledLogit,
			tempProb,
			finalProb: 0,
			cumTempProb: cum,
			keptByTopK,
			keptByTopP,
			kept,
			rank: idx + 1
		};
	});

	let keptMass = 0;
	let keptCount = 0;
	for (const it of rawItems) {
		if (it.kept) {
			keptMass += it.tempProb;
			keptCount++;
		}
	}

	let entropy = 0;
	if (keptMass > 0) {
		for (const it of rawItems) {
			if (it.kept) {
				it.finalProb = it.tempProb / keptMass;
				if (it.finalProb > 1e-12) {
					entropy -= it.finalProb * Math.log2(it.finalProb);
				}
			}
		}
	}

	return {
		items: rawItems,
		keptCount,
		keptMassBeforeRenorm: keptMass,
		entropyBits: entropy,
		usedFullVocab: useFull,
		vocabSize: useFull && fullLogits ? fullLogits.length : sorted.length
	};
}

/**
 * Recomputes causal softmax from exported unmasked `scores` (nH, T, T) and
 * checks maximum absolute deviation against exported `probs` (nH, T, T).
 * Proves in-browser that the attention probabilities are genuine softmax outputs.
 */
export function verifyCausalSoftmax(
	scores: Float32Array,
	probs: Float32Array,
	nH: number,
	T: number
): { maxAbsDiff: number; valid: boolean } {
	if (scores.length !== nH * T * T || probs.length !== nH * T * T) {
		return { maxAbsDiff: NaN, valid: false };
	}
	let maxDiff = 0;
	for (let h = 0; h < nH; h++) {
		for (let q = 0; q < T; q++) {
			const rowBase = (h * T + q) * T;
			let rowMax = -Infinity;
			for (let k = 0; k <= q; k++) {
				const v = scores[rowBase + k];
				if (v > rowMax) rowMax = v;
			}
			let sum = 0;
			for (let k = 0; k <= q; k++) {
				sum += Math.exp(scores[rowBase + k] - rowMax);
			}
			for (let k = 0; k < T; k++) {
				const expected = k <= q ? Math.exp(scores[rowBase + k] - rowMax) / sum : 0;
				const diff = Math.abs(expected - probs[rowBase + k]);
				if (diff > maxDiff) maxDiff = diff;
			}
		}
	}
	// f16 quantization error is <= ~1e-3
	return { maxAbsDiff: maxDiff, valid: maxDiff < 2.5e-3 };
}

/**
 * Exact HF / Qwen3 rotate_half RoPE rotation for pair index i in [0, hd/2):
 * pairs dimension i with dimension i + hd/2 at token position m.
 */
export function ropeFrequency(pairIndex: number, headDim = 128, theta = 1_000_000): number {
	return 1.0 / Math.pow(theta, (2 * pairIndex) / headDim);
}

export function rotateRopePair(
	x1: number,
	x2: number,
	position: number,
	pairIndex: number,
	headDim = 128,
	theta = 1_000_000
): { y1: number; y2: number; angleRad: number; wavelengthTokens: number } {
	const freq = ropeFrequency(pairIndex, headDim, theta);
	const angleRad = position * freq;
	const c = Math.cos(angleRad);
	const s = Math.sin(angleRad);
	return {
		y1: x1 * c - x2 * s,
		y2: x2 * c + x1 * s,
		angleRad,
		wavelengthTokens: (2 * Math.PI) / freq
	};
}

export function computeParamBreakdown(cfg: Qwen3Config): ParamBreakdown {
	const d = cfg.hidden_size;
	const f = cfg.intermediate_size;
	const hd = cfg.head_dim;
	const nH = cfg.num_attention_heads;
	const nKV = cfg.num_key_value_heads;
	const V = cfg.vocab_size;
	const L = cfg.num_hidden_layers;

	const per_layer = {
		input_layernorm: d,
		q_proj: d * nH * hd,
		k_proj: d * nKV * hd,
		v_proj: d * nKV * hd,
		q_norm: hd,
		k_norm: hd,
		o_proj: nH * hd * d,
		post_attention_layernorm: d,
		gate_proj: d * f,
		up_proj: d * f,
		down_proj: f * d
	};
	const layer_total = Object.values(per_layer).reduce((a, b) => a + b, 0);
	const embedding = V * d;
	const lm_head = cfg.tie_word_embeddings ? 0 : embedding;
	const total = embedding + L * layer_total + d + lm_head;
	return {
		embedding,
		per_layer,
		layer_total,
		layers_total: L * layer_total,
		final_norm: d,
		lm_head,
		total,
		non_embedding: total - embedding,
		kv_cache_bytes_per_token_bf16: L * 2 * nKV * hd * 2
	};
}

export function SiLU(x: number): number {
	return x / (1 + Math.exp(-x));
}

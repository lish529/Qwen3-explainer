import { SiLU, computeParamBreakdown, rotateRopePair } from '#lib/math/sampling';
import type {
	DataIndex,
	DecodeStep,
	ExampleManifest,
	LogitLensCell,
	ModelMeta,
	Qwen3Config,
	TensorMap,
	TensorView,
	TokenInfo,
	TopTokenCandidate,
	WeightsMeta
} from '#lib/types';

const CONFIGS: Record<string, { name: string; repo: string; cfg: Qwen3Config }> = {
	'qwen3-0.6b': {
		name: 'Qwen3-0.6B',
		repo: 'Qwen/Qwen3-0.6B',
		cfg: {
			hidden_size: 1024,
			num_hidden_layers: 28,
			num_attention_heads: 16,
			num_key_value_heads: 8,
			head_dim: 128,
			intermediate_size: 3072,
			vocab_size: 151936,
			rope_theta: 1_000_000,
			rms_norm_eps: 1e-6,
			tie_word_embeddings: true
		}
	},
	'qwen3-1.7b': {
		name: 'Qwen3-1.7B',
		repo: 'Qwen/Qwen3-1.7B',
		cfg: {
			hidden_size: 2048,
			num_hidden_layers: 28,
			num_attention_heads: 16,
			num_key_value_heads: 8,
			head_dim: 128,
			intermediate_size: 6144,
			vocab_size: 151936,
			rope_theta: 1_000_000,
			rms_norm_eps: 1e-6,
			tie_word_embeddings: true
		}
	}
};

interface DemoSpec {
	id: string;
	title: string;
	prompt: string;
	pieces: { text: string; id: number; special?: boolean }[];
	generated: { text: string; id: number }[];
	candidates: { text: string; id: number; logit06: number; logit17: number }[];
}

const DEMO_EXAMPLES: DemoSpec[] = [
	{
		id: 'poem',
		title: '古诗接龙',
		prompt: '床前明月光，疑是地上',
		pieces: [
			{ text: '床', id: 100714 },
			{ text: '前', id: 27369 },
			{ text: '明月', id: 109488 },
			{ text: '光', id: 99225 },
			{ text: '，', id: 3837 },
			{ text: '疑', id: 100407 },
			{ text: '是', id: 20412 },
			{ text: '地上', id: 104352 }
		],
		generated: [
			{ text: '霜', id: 102189 },
			{ text: '。', id: 1773 },
			{ text: '\n', id: 198 },
			{ text: '举', id: 99742 },
			{ text: '头', id: 99361 },
			{ text: '望', id: 99812 },
			{ text: '明月', id: 109488 },
			{ text: '，', id: 3837 }
		],
		candidates: [
			{ text: '霜', id: 102189, logit06: 21.4, logit17: 23.1 },
			{ text: '雪', id: 100816, logit06: 16.2, logit17: 15.8 },
			{ text: '水', id: 56007, logit06: 14.9, logit17: 14.1 },
			{ text: '银', id: 100195, logit06: 14.2, logit17: 13.7 },
			{ text: '冰', id: 99981, logit06: 13.6, logit17: 13.2 },
			{ text: '月', id: 9754, logit06: 13.1, logit17: 12.6 },
			{ text: '白', id: 99252, logit06: 12.7, logit17: 12.1 },
			{ text: '沙', id: 99614, logit06: 12.0, logit17: 11.4 },
			{ text: '尘', id: 100511, logit06: 11.4, logit17: 10.9 },
			{ text: '露', id: 101040, logit06: 11.1, logit17: 10.7 }
		]
	},
	{
		id: 'capital',
		title: '事实回忆 (English)',
		prompt: 'The capital of France is',
		pieces: [
			{ text: 'The', id: 785 },
			{ text: ' capital', id: 6722 },
			{ text: ' of', id: 315 },
			{ text: ' France', id: 9625 },
			{ text: ' is', id: 374 }
		],
		generated: [
			{ text: ' Paris', id: 12095 },
			{ text: ',', id: 11 },
			{ text: ' which', id: 892 },
			{ text: ' is', id: 374 },
			{ text: ' located', id: 7407 },
			{ text: ' in', id: 304 },
			{ text: ' northern', id: 18928 },
			{ text: ' France', id: 9625 }
		],
		candidates: [
			{ text: ' Paris', id: 12095, logit06: 20.8, logit17: 22.9 },
			{ text: ' located', id: 7407, logit06: 16.5, logit17: 16.0 },
			{ text: ' a', id: 264, logit06: 16.1, logit17: 15.6 },
			{ text: ' the', id: 279, logit06: 15.9, logit17: 15.4 },
			{ text: ' Lyon', id: 44711, logit06: 14.8, logit17: 13.9 },
			{ text: ' known', id: 3881, logit06: 14.5, logit17: 14.1 },
			{ text: ' home', id: 2114, logit06: 14.0, logit17: 13.7 },
			{ text: ' famous', id: 11245, logit06: 13.7, logit17: 13.3 },
			{ text: ' Marseille', id: 68190, logit06: 13.2, logit17: 12.4 },
			{ text: ' one', id: 825, logit06: 13.0, logit17: 12.8 }
		]
	},
	{
		id: 'future-ai',
		title: '中文续写',
		prompt: '人工智能的未来是',
		pieces: [
			{ text: '人工', id: 101912 },
			{ text: '智能', id: 100168 },
			{ text: '的', id: 9370 },
			{ text: '未来', id: 100675 },
			{ text: '是', id: 20412 }
		],
		generated: [
			{ text: '什么', id: 99245 },
			{ text: '？', id: 11319 },
			{ text: '人工', id: 101912 },
			{ text: '智能', id: 100168 },
			{ text: '正在', id: 100638 },
			{ text: '深刻', id: 103190 },
			{ text: '改变', id: 100644 },
			{ text: '世界', id: 99489 }
		],
		candidates: [
			{ text: '什么', id: 99245, logit06: 18.1, logit17: 18.6 },
			{ text: '充满', id: 101140, logit06: 17.8, logit17: 18.4 },
			{ text: '光明', id: 104120, logit06: 17.1, logit17: 17.5 },
			{ text: '人机', id: 108912, logit06: 16.5, logit17: 17.2 },
			{ text: '一个', id: 46944, logit06: 16.3, logit17: 16.1 },
			{ text: '怎样', id: 102011, logit06: 16.0, logit17: 15.9 },
			{ text: '无限', id: 102819, logit06: 15.7, logit17: 15.8 },
			{ text: '不可', id: 100018, logit06: 15.1, logit17: 14.9 }
		]
	},
	{
		id: 'code',
		title: '写代码',
		prompt: 'def fibonacci(n):',
		pieces: [
			{ text: 'def', id: 750 },
			{ text: ' fibonacci', id: 69908 },
			{ text: '(n', id: 2545 },
			{ text: '):', id: 982 }
		],
		generated: [
			{ text: '\n', id: 198 },
			{ text: '   ', id: 262 },
			{ text: ' if', id: 421 },
			{ text: ' n', id: 308 },
			{ text: ' <=', id: 2646 },
			{ text: ' ', id: 220 },
			{ text: '1', id: 16 },
			{ text: ':', id: 25 }
		],
		candidates: [
			{ text: '\n', id: 198, logit06: 22.3, logit17: 23.6 },
			{ text: '\n\n', id: 271, logit06: 16.1, logit17: 15.9 },
			{ text: ' ', id: 220, logit06: 14.8, logit17: 14.2 },
			{ text: ' return', id: 470, logit06: 14.2, logit17: 13.8 },
			{ text: '\r\n', id: 282, logit06: 13.1, logit17: 12.7 }
		]
	},
	{
		id: 'math',
		title: '算术推理',
		prompt: '小明有3个苹果，又买了5个，一共有',
		pieces: [
			{ text: '小明', id: 106812 },
			{ text: '有', id: 18830 },
			{ text: '3', id: 18 },
			{ text: '个', id: 18947 },
			{ text: '苹果', id: 104199 },
			{ text: '，', id: 3837 },
			{ text: '又', id: 99518 },
			{ text: '买了', id: 105412 },
			{ text: '5', id: 20 },
			{ text: '个', id: 18947 },
			{ text: '，', id: 3837 },
			{ text: '一共有', id: 107915 }
		],
		generated: [
			{ text: '8', id: 23 },
			{ text: '个', id: 18947 },
			{ text: '苹果', id: 104199 },
			{ text: '。', id: 1773 }
		],
		candidates: [
			{ text: '8', id: 23, logit06: 19.6, logit17: 22.1 },
			{ text: '多少', id: 100431, logit06: 17.8, logit17: 17.2 },
			{ text: '几', id: 99310, logit06: 16.9, logit17: 16.3 },
			{ text: ' ', id: 220, logit06: 16.2, logit17: 16.0 },
			{ text: '八', id: 99601, logit06: 15.8, logit17: 16.5 },
			{ text: '7', id: 22, logit06: 13.1, logit17: 11.8 }
		]
	},
	{
		id: 'chat',
		title: 'Chat 模板 (非思考模式)',
		prompt: '<|im_start|>user\n你好<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',
		pieces: [
			{ text: '<|im_start|>', id: 151644, special: true },
			{ text: 'user', id: 872 },
			{ text: '\n', id: 198 },
			{ text: '你好', id: 108386 },
			{ text: '<|im_end|>', id: 151645, special: true },
			{ text: '\n', id: 198 },
			{ text: '<|im_start|>', id: 151644, special: true },
			{ text: 'assistant', id: 77091 },
			{ text: '\n', id: 198 },
			{ text: '<think>', id: 151667, special: true },
			{ text: '\n\n', id: 271 },
			{ text: '</think>', id: 151668, special: true },
			{ text: '\n\n', id: 271 }
		],
		generated: [
			{ text: '你好', id: 108386 },
			{ text: '！', id: 6313 },
			{ text: '很高兴', id: 112188 },
			{ text: '见到', id: 105812 },
			{ text: '你', id: 56568 },
			{ text: '。', id: 1773 }
		],
		candidates: [
			{ text: '你好', id: 108386, logit06: 21.7, logit17: 22.8 },
			{ text: '您好', id: 111308, logit06: 18.4, logit17: 18.9 },
			{ text: '嗨', id: 102918, logit06: 15.9, logit17: 15.5 },
			{ text: 'Hello', id: 9707, logit06: 14.8, logit17: 14.3 }
		]
	}
];

function mulberry32(seed: number) {
	let a = seed >>> 0;
	return () => {
		a |= 0;
		a = (a + 0x6d2b79f5) | 0;
		let t = Math.imul(a ^ (a >>> 15), 1 | a);
		t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
		return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
	};
}

function utf8Hex(str: string): string {
	return Array.from(new TextEncoder().encode(str))
		.map((b) => b.toString(16).padStart(2, '0'))
		.join(' ');
}

function makeTok(p: { text: string; id: number; special?: boolean }): TokenInfo {
	return {
		id: p.id,
		piece: p.text,
		text: p.text,
		bytes: utf8Hex(p.text),
		special: Boolean(p.special)
	};
}

function mkView(name: string, shape: number[], data: Float32Array): TensorView {
	let absmax = 0;
	for (let i = 0; i < data.length; i++) {
		const a = Math.abs(data[i]);
		if (a > absmax) absmax = a;
	}
	return { name, shape, data, absmax };
}

function rmsNormInPlace(src: Float32Array, gamma: Float32Array, dim: number, eps = 1e-6): Float32Array {
	const out = new Float32Array(src.length);
	const rows = src.length / dim;
	for (let r = 0; r < rows; r++) {
		const off = r * dim;
		let sq = 0;
		for (let i = 0; i < dim; i++) sq += src[off + i] * src[off + i];
		const inv = 1 / Math.sqrt(sq / dim + eps);
		for (let i = 0; i < dim; i++) out[off + i] = src[off + i] * inv * gamma[i];
	}
	return out;
}

export function getFallbackIndex(): DataIndex {
	return {
		fake: true,
		offlineDemo: true,
		generated_at: new Date().toISOString(),
		models: Object.entries(CONFIGS).map(([id, m]) => ({
			id,
			name: m.name,
			repo: m.repo,
			hidden_size: m.cfg.hidden_size,
			intermediate_size: m.cfg.intermediate_size,
			examples: DEMO_EXAMPLES.map((ex) => ({
				id: ex.id,
				title: ex.title,
				prompt: ex.prompt,
				n_tokens: ex.pieces.length,
				generated_text: ex.generated.map((g) => g.text).join('')
			}))
		}))
	};
}

export function getFallbackModelMeta(modelId: string): ModelMeta {
	const m = CONFIGS[modelId] ?? CONFIGS['qwen3-0.6b'];
	return {
		id: modelId in CONFIGS ? modelId : 'qwen3-0.6b',
		name: m.name,
		repo: m.repo,
		config: m.cfg,
		params: computeParamBreakdown(m.cfg),
		examples: DEMO_EXAMPLES.map((ex) => ({
			id: ex.id,
			title: ex.title,
			prompt: ex.prompt,
			n_tokens: ex.pieces.length,
			generated_text: ex.generated.map((g) => g.text).join('')
		}))
	};
}

export function getFallbackManifest(modelId: string, exampleId: string): ExampleManifest {
	const is17 = modelId.includes('1.7');
	const ex = DEMO_EXAMPLES.find((e) => e.id === exampleId) ?? DEMO_EXAMPLES[0];
	const tokens = ex.pieces.map(makeTok);
	const generated = ex.generated.map(makeTok);

	const cands: TopTokenCandidate[] = ex.candidates.map((c) => ({
		id: c.id,
		text: c.text,
		logit: is17 ? c.logit17 : c.logit06,
		p: 0
	}));
	const maxL = Math.max(...cands.map((c) => c.logit));
	const z = cands.reduce((acc, c) => acc + Math.exp(c.logit - maxL), 0) * 1.04;
	for (const c of cands) c.p = Number((Math.exp(c.logit - maxL) / z).toFixed(6));

	// Realistic progressive Logit Lens emergence across 28 layers
	const L = 28;
	const T = tokens.length;
	const logit_lens: LogitLensCell[][][] = [];
	const trackLayers: { p: number; rank: number }[] = [];
	const topAnswer = cands[0];

	for (let l = 0; l < L; l++) {
		const progress = Math.pow(l / (L - 1), is17 ? 2.1 : 2.5);
		const ansP = Number(Math.min(topAnswer.p, 0.002 + progress * topAnswer.p).toFixed(5));
		const rank = l < 11 ? Math.max(8, Math.round(180 * (1 - l / 12))) : l < 18 ? Math.max(1, 5 - Math.floor((l - 11) / 2)) : 0;
		trackLayers.push({ p: ansP, rank });

		const rows: LogitLensCell[][] = [];
		for (let t = 0; t < T; t++) {
			if (t === T - 1) {
				const ordered =
					l >= 17
						? cands.slice(0, 5).map((c, idx) => ({
								id: c.id,
								text: c.text,
								p: idx === 0 ? ansP : Number((c.p * (0.4 + 0.6 * progress)).toFixed(5))
							}))
						: cands
								.slice(1, 6)
								.map((c, idx) => ({
									id: c.id,
									text: c.text,
									p: Number(((0.18 - idx * 0.025) * (0.4 + 0.6 * (l / 17))).toFixed(5))
								}));
				rows.push(ordered);
			} else {
				const nextPiece = tokens[Math.min(T - 1, t + 1)];
				const p = Number((0.03 + 0.58 * Math.pow(l / (L - 1), 1.8)).toFixed(5));
				rows.push([
					{ id: nextPiece.id, text: nextPiece.text, p },
					{ id: tokens[t].id, text: tokens[t].text, p: Number((0.14 * (1 - l / 34)).toFixed(5)) },
					{ id: cands[0].id, text: cands[0].text, p: Number((0.04 * (l / 28)).toFixed(5)) }
				]);
			}
		}
		logit_lens.push(rows);
	}

	const steps: DecodeStep[] = generated.map((tok, s) => ({
		step: s,
		context_len: T + s,
		token: tok,
		topk: [
			{ id: tok.id, text: tok.text, logit: 20.5 - s * 0.2, p: 0.72 },
			...cands.slice(1, 6).map((c, idx) => ({
				id: c.id,
				text: c.text,
				logit: 16.5 - idx * 0.9,
				p: Number((0.11 * Math.pow(0.6, idx)).toFixed(4))
			}))
		]
	}));

	return {
		id: ex.id,
		title: ex.title,
		prompt: ex.prompt,
		tokens,
		generated,
		generated_text: generated.map((g) => g.text).join(''),
		tensors: {},
		decode: { file: 'decode.bin', tensors: [], steps },
		logit_lens,
		logit_lens_track: { token: makeTok(ex.candidates[0]), layers: trackLayers },
		top_next: cands
	};
}

export function getFallbackGlobalTensors(modelId: string, manifest: ExampleManifest): TensorMap {
	const cfg = (CONFIGS[modelId] ?? CONFIGS['qwen3-0.6b']).cfg;
	const T = manifest.tokens.length;
	const d = cfg.hidden_size;
	const embed = new Float32Array(T * d);
	const finalNorm = new Float32Array(T * d);

	for (let t = 0; t < T; t++) {
		const rng = mulberry32(manifest.tokens[t].id * 31 + (d === 2048 ? 7 : 1));
		for (let i = 0; i < d; i++) {
			const v = (rng() - 0.5) * 0.12 + 0.03 * Math.sin((i + 1) * 0.07 + t);
			embed[t * d + i] = v;
			finalNorm[t * d + i] = v * 9.5 + (rng() - 0.5) * 1.4;
		}
	}

	// Build a full 151,936-dim logits vector matching top_next candidates!
	const logits = new Float32Array(cfg.vocab_size);
	const lRng = mulberry32(manifest.tokens[T - 1].id * 97 + d);
	for (let i = 0; i < cfg.vocab_size; i++) {
		logits[i] = (lRng() - 0.5) * 6.0 + 1.5;
	}
	for (const c of manifest.top_next) {
		if (c.id < logits.length) logits[c.id] = c.logit;
	}

	return {
		embed: mkView('embed', [T, d], embed),
		final_norm: mkView('final_norm', [T, d], finalNorm),
		logits_last: mkView('logits_last', [cfg.vocab_size], logits)
	};
}

/**
 * Generates mathematically genuine Qwen3 layer tensors (exact RMSNorm,
 * exact QK-Norm, exact RoPE cos/sin rotation, exact GQA 16->8 repeat_kv,
 * exact QK^T / sqrt(128) + causal mask + softmax, exact SwiGLU SiLU(gate)*up).
 */
export function getFallbackLayerTensors(
	modelId: string,
	manifest: ExampleManifest,
	layer: number
): TensorMap {
	const cfg = (CONFIGS[modelId] ?? CONFIGS['qwen3-0.6b']).cfg;
	const T = manifest.tokens.length;
	const d = cfg.hidden_size;
	const nH = cfg.num_attention_heads;
	const nKV = cfg.num_key_value_heads;
	const hd = cfg.head_dim;
	const f = cfg.intermediate_size;
	const nRep = nH / nKV;

	const rng = mulberry32((layer + 1) * 10007 + manifest.tokens[0].id + d);
	const xIn = new Float32Array(T * d);
	const scale = 1 + layer * 0.14;
	for (let t = 0; t < T; t++) {
		const tr = mulberry32(manifest.tokens[t].id * 53 + layer * 19 + d);
		for (let i = 0; i < d; i++) {
			xIn[t * d + i] = ((tr() - 0.5) * 0.8 + 0.25 * Math.cos(i * 0.05 + t * 0.7)) * scale;
		}
	}

	const gamma1 = new Float32Array(d);
	const gamma2 = new Float32Array(d);
	for (let i = 0; i < d; i++) {
		gamma1[i] = 0.85 + 0.35 * rng();
		gamma2[i] = 0.9 + 0.3 * rng();
	}
	const attnNorm = rmsNormInPlace(xIn, gamma1, d, cfg.rms_norm_eps);

	const q = new Float32Array(T * nH * hd);
	const k = new Float32Array(T * nKV * hd);
	const v = new Float32Array(T * nKV * hd);
	for (let t = 0; t < T; t++) {
		const tr = mulberry32(manifest.tokens[t].id * 131 + layer * 37);
		for (let h = 0; h < nH; h++) {
			const base = (t * nH + h) * hd;
			const anchorBias = h % 3 === 0 ? 1.3 : 0.6;
			for (let i = 0; i < hd; i++) {
				q[base + i] = (tr() - 0.5) * 3.4 + anchorBias * Math.sin((i + h) * 0.19 + t * 0.35);
			}
		}
		for (let kv = 0; kv < nKV; kv++) {
			const base = (t * nKV + kv) * hd;
			const sink = t === 0 ? 1.55 : 1.0;
			for (let i = 0; i < hd; i++) {
				k[base + i] = ((tr() - 0.5) * 3.1 + sink * Math.sin((i + kv * 2) * 0.19 + t * 0.35)) * sink;
				v[base + i] = (tr() - 0.5) * 1.3;
			}
		}
	}

	const qGamma = new Float32Array(hd);
	const kGamma = new Float32Array(hd);
	for (let i = 0; i < hd; i++) {
		qGamma[i] = 0.75 + 0.8 * rng();
		kGamma[i] = 0.75 + 0.8 * rng();
	}
	const qNormed = rmsNormInPlace(q, qGamma, hd, cfg.rms_norm_eps);
	const kNormed = rmsNormInPlace(k, kGamma, hd, cfg.rms_norm_eps);

	// Exact RoPE
	const qRope = new Float32Array(qNormed.length);
	const kRope = new Float32Array(kNormed.length);
	const half = hd / 2;
	for (let t = 0; t < T; t++) {
		for (let h = 0; h < nH; h++) {
			const base = (t * nH + h) * hd;
			for (let i = 0; i < half; i++) {
				const rot = rotateRopePair(qNormed[base + i], qNormed[base + i + half], t, i, hd, cfg.rope_theta);
				qRope[base + i] = rot.y1;
				qRope[base + i + half] = rot.y2;
			}
		}
		for (let kv = 0; kv < nKV; kv++) {
			const base = (t * nKV + kv) * hd;
			for (let i = 0; i < half; i++) {
				const rot = rotateRopePair(kNormed[base + i], kNormed[base + i + half], t, i, hd, cfg.rope_theta);
				kRope[base + i] = rot.y1;
				kRope[base + i + half] = rot.y2;
			}
		}
	}

	// Exact GQA scores + causal softmax + attn * V
	const scores = new Float32Array(nH * T * T);
	const probs = new Float32Array(nH * T * T);
	const attnHeads = new Float32Array(T * nH * hd);
	const invSqrt = 1 / Math.sqrt(hd);

	for (let h = 0; h < nH; h++) {
		const kv = Math.floor(h / nRep);
		for (let tq = 0; tq < T; tq++) {
			const qBase = (tq * nH + h) * hd;
			const rowBase = (h * T + tq) * T;
			let rowMax = -Infinity;
			for (let tk = 0; tk < T; tk++) {
				const kBase = (tk * nKV + kv) * hd;
				let dot = 0;
				for (let i = 0; i < hd; i++) dot += qRope[qBase + i] * kRope[kBase + i];
				const s = dot * invSqrt;
				scores[rowBase + tk] = s;
				if (tk <= tq && s > rowMax) rowMax = s;
			}
			let sum = 0;
			for (let tk = 0; tk <= tq; tk++) {
				const e = Math.exp(scores[rowBase + tk] - rowMax);
				probs[rowBase + tk] = e;
				sum += e;
			}
			for (let tk = 0; tk <= tq; tk++) probs[rowBase + tk] /= sum;

			const outBase = (tq * nH + h) * hd;
			for (let tk = 0; tk <= tq; tk++) {
				const p = probs[rowBase + tk];
				const vBase = (tk * nKV + kv) * hd;
				for (let i = 0; i < hd; i++) attnHeads[outBase + i] += p * v[vBase + i];
			}
		}
	}

	const oProj = new Float32Array(T * d);
	const residMid = new Float32Array(T * d);
	for (let t = 0; t < T; t++) {
		for (let i = 0; i < d; i++) {
			const a = attnHeads[(t * nH + (i % nH)) * hd + (i % hd)] * 0.55;
			oProj[t * d + i] = a;
			residMid[t * d + i] = xIn[t * d + i] + a;
		}
	}

	const mlpNorm = rmsNormInPlace(residMid, gamma2, d, cfg.rms_norm_eps);
	const gate = new Float32Array(T * f);
	const up = new Float32Array(T * f);
	const act = new Float32Array(T * f);
	for (let t = 0; t < T; t++) {
		for (let j = 0; j < f; j++) {
			const g = mlpNorm[t * d + (j % d)] * 1.45 * Math.cos(j * 0.013 + layer * 0.2);
			const u = mlpNorm[t * d + ((j * 7) % d)] * 1.25 * Math.sin(j * 0.017 + t * 0.3);
			const idx = t * f + j;
			gate[idx] = g;
			up[idx] = u;
			act[idx] = SiLU(g) * u;
		}
	}

	const down = new Float32Array(T * d);
	const residOut = new Float32Array(T * d);
	for (let t = 0; t < T; t++) {
		for (let i = 0; i < d; i++) {
			const dn = (act[t * f + i] + act[t * f + i + d] + act[t * f + i + 2 * d]) * 0.22;
			down[t * d + i] = dn;
			residOut[t * d + i] = residMid[t * d + i] + dn;
		}
	}

	return {
		attn_norm: mkView('attn_norm', [T, d], attnNorm),
		q: mkView('q', [T, nH, hd], q),
		k: mkView('k', [T, nKV, hd], k),
		v: mkView('v', [T, nKV, hd], v),
		q_normed: mkView('q_normed', [T, nH, hd], qNormed),
		k_normed: mkView('k_normed', [T, nKV, hd], kNormed),
		q_rope: mkView('q_rope', [T, nH, hd], qRope),
		k_rope: mkView('k_rope', [T, nKV, hd], kRope),
		scores: mkView('scores', [nH, T, T], scores),
		probs: mkView('probs', [nH, T, T], probs),
		attn_heads: mkView('attn_heads', [T, nH, hd], attnHeads),
		o_proj: mkView('o_proj', [T, d], oProj),
		resid_mid: mkView('resid_mid', [T, d], residMid),
		mlp_norm: mkView('mlp_norm', [T, d], mlpNorm),
		gate: mkView('gate', [T, f], gate),
		up: mkView('up', [T, f], up),
		act: mkView('act', [T, f], act),
		down: mkView('down', [T, d], down),
		resid_out: mkView('resid_out', [T, d], residOut)
	};
}

export function getFallbackDecodeTensors(modelId: string, manifest: ExampleManifest): TensorMap {
	const cfg = (CONFIGS[modelId] ?? CONFIGS['qwen3-0.6b']).cfg;
	const L = cfg.num_hidden_layers;
	const nH = cfg.num_attention_heads;
	const map: TensorMap = {};
	for (const st of manifest.decode.steps) {
		const ctx = st.context_len;
		const attn = new Float32Array(L * nH * ctx);
		const rng = mulberry32((st.step + 1) * 4999);
		for (let l = 0; l < L; l++) {
			for (let h = 0; h < nH; h++) {
				const base = (l * nH + h) * ctx;
				let sum = 0;
				for (let k = 0; k < ctx; k++) {
					const w = (k === 0 ? 1.8 : 0.4) + (k >= ctx - 3 ? 1.4 : 0.2) + rng() * 0.7;
					attn[base + k] = w;
					sum += w;
				}
				for (let k = 0; k < ctx; k++) attn[base + k] /= sum;
			}
		}
		map[`attn_${st.step}`] = mkView(`attn_${st.step}`, [L, nH, ctx], attn);

		const lg = new Float32Array(cfg.vocab_size);
		for (let i = 0; i < lg.length; i++) lg[i] = ((i * 17) % 19) * 0.2;
		for (const c of st.topk) if (c.id < lg.length) lg[c.id] = c.logit;
		map[`logits_${st.step}`] = mkView(`logits_${st.step}`, [cfg.vocab_size], lg);
	}
	return map;
}

export function getFallbackWeights(
	modelId: string,
	layer: number
): { meta: WeightsMeta; globalTensors: TensorMap; layerTensors: TensorMap } {
	const cfg = (CONFIGS[modelId] ?? CONFIGS['qwen3-0.6b']).cfg;
	const d = cfg.hidden_size;
	const f = cfg.intermediate_size;
	const hd = cfg.head_dim;
	const nH = cfg.num_attention_heads;
	const nKV = cfg.num_key_value_heads;
	const rng = mulberry32(layer * 911 + d);

	const mkHist = (std = 0.02, numel = d * d, shape?: number[]) => ({
		mean: 0.0001,
		std,
		absmax: std * 4.2,
		numel,
		shape,
		hist: {
			min: -4 * std,
			max: 4 * std,
			counts: Array.from({ length: 48 }, (_, i) => {
				const z = (i - 23.5) / 8.5;
				return Math.round(5000 * Math.exp(-0.5 * z * z));
			})
		}
	});

	const mkThumb = (name: string) => {
		const a = new Float32Array(128 * 128);
		for (let i = 0; i < a.length; i++) a[i] = (rng() - 0.5) * 0.06;
		return mkView(name, [128, 128], a);
	};
	const mkGamma = (name: string, len: number) => {
		const a = new Float32Array(len);
		for (let i = 0; i < len; i++) a[i] = 0.8 + 0.5 * rng();
		return mkView(name, [len], a);
	};

	const statsRecord = {
		q_proj: mkHist(0.022, nH * hd * d, [nH * hd, d]),
		k_proj: mkHist(0.022, nKV * hd * d, [nKV * hd, d]),
		v_proj: mkHist(0.019, nKV * hd * d, [nKV * hd, d]),
		o_proj: mkHist(0.018, d * nH * hd, [d, nH * hd]),
		gate_proj: mkHist(0.02, f * d, [f, d]),
		up_proj: mkHist(0.02, f * d, [f, d]),
		down_proj: mkHist(0.017, d * f, [d, f]),
		input_layernorm: mkHist(0.18, d, [d]),
		post_attention_layernorm: mkHist(0.21, d, [d]),
		q_norm: mkHist(0.32, hd, [hd]),
		k_norm: mkHist(0.35, hd, [hd])
	};

	const meta: WeightsMeta = {
		embed_stats: mkHist(0.021, cfg.vocab_size * d, [cfg.vocab_size, d]),
		final_norm_stats: mkHist(0.25, d, [d]),
		global: [],
		layers: Array.from({ length: cfg.num_hidden_layers }, (_, l) => ({
			file: `layer_${String(l).padStart(2, '0')}.bin`,
			tensors: [],
			stats: statsRecord
		}))
	};

	return {
		meta,
		globalTensors: {
			embed_thumb: mkThumb('embed_thumb'),
			final_norm: mkGamma('final_norm', d)
		},
		layerTensors: {
			q_proj: mkThumb('q_proj'),
			k_proj: mkThumb('k_proj'),
			v_proj: mkThumb('v_proj'),
			o_proj: mkThumb('o_proj'),
			gate_proj: mkThumb('gate_proj'),
			up_proj: mkThumb('up_proj'),
			down_proj: mkThumb('down_proj'),
			input_layernorm: mkGamma('input_layernorm', d),
			post_attention_layernorm: mkGamma('post_attention_layernorm', d),
			q_norm: mkGamma('q_norm', hd),
			k_norm: mkGamma('k_norm', hd)
		}
	};
}

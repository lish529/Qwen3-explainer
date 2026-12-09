export interface Qwen3Config {
	hidden_size: number;
	num_hidden_layers: number;
	num_attention_heads: number;
	num_key_value_heads: number;
	head_dim: number;
	intermediate_size: number;
	vocab_size: number;
	rope_theta: number;
	rms_norm_eps: number;
	tie_word_embeddings: boolean;
}

export interface ParamBreakdown {
	embedding: number;
	per_layer: {
		input_layernorm: number;
		q_proj: number;
		k_proj: number;
		v_proj: number;
		q_norm: number;
		k_norm: number;
		o_proj: number;
		post_attention_layernorm: number;
		gate_proj: number;
		up_proj: number;
		down_proj: number;
	};
	layer_total: number;
	layers_total: number;
	final_norm: number;
	lm_head: number;
	total: number;
	non_embedding: number;
	kv_cache_bytes_per_token_bf16: number;
}

export interface ExampleSummary {
	id: string;
	title: string;
	prompt: string;
	n_tokens: number;
	generated_text: string;
}

export interface IndexModelEntry {
	id: string;
	name: string;
	repo: string | null;
	examples: ExampleSummary[];
	hidden_size: number;
	intermediate_size: number;
}

export interface DataIndex {
	fake: boolean;
	offlineDemo?: boolean;
	generated_at: string;
	models: IndexModelEntry[];
}

export interface ModelMeta {
	id: string;
	name: string;
	repo: string | null;
	config: Qwen3Config;
	hf_config?: Record<string, unknown>;
	params: ParamBreakdown;
	examples: ExampleSummary[];
}

export interface TokenInfo {
	id: number;
	piece: string;
	text: string;
	bytes: string;
	special: boolean;
}

export interface TensorEntry {
	name: string;
	shape: number[];
	dtype: 'f16' | 'f32';
	offset: number;
	absmax: number;
}

export interface TensorView {
	name: string;
	shape: number[];
	data: Float32Array;
	absmax: number;
}

export type TensorMap = Record<string, TensorView>;

export interface TopTokenCandidate {
	id: number;
	text: string;
	p: number;
	logit: number;
}

export interface DecodeStep {
	step: number;
	context_len: number;
	token: TokenInfo;
	topk: TopTokenCandidate[];
}

export interface LogitLensCell {
	id: number;
	text: string;
	p: number;
}

export interface LogitLensTrackLayer {
	p: number;
	rank: number;
}

export interface ExampleManifest {
	id: string;
	title: string;
	prompt: string;
	tokens: TokenInfo[];
	generated: TokenInfo[];
	generated_text: string;
	tensors: Record<string, TensorEntry[]>;
	decode: {
		file: string;
		tensors: TensorEntry[];
		steps: DecodeStep[];
	};
	logit_lens: LogitLensCell[][][];
	logit_lens_track: {
		token: TokenInfo;
		layers: LogitLensTrackLayer[];
	};
	top_next: TopTokenCandidate[];
}

export interface WeightStats {
	mean: number;
	std: number;
	absmax: number;
	numel: number;
	shape?: number[];
	hist: {
		min: number;
		max: number;
		counts: number[];
	};
}

export interface WeightsMeta {
	embed_stats: WeightStats;
	final_norm_stats: WeightStats;
	global: TensorEntry[];
	layers: {
		file: string;
		tensors: TensorEntry[];
		stats: Record<string, WeightStats>;
	}[];
}

export type AttentionStage = 'raw' | 'scaled' | 'masked' | 'probs';

export type ExpandedBlockId = 'embedding' | 'attention' | 'softmax' | null;

export type SamplingMode = 'top-k' | 'top-p';

export type DeepDiveTab = 'logit-lens' | 'kv-cache' | 'model-compare' | 'params';

export type PopoverKind =
	| { type: 'rmsnorm'; target: 'input' | 'post_attn' | 'final' }
	| { type: 'qknorm' }
	| { type: 'rope' }
	| {
			type: 'weight';
			matrix:
				| 'embed'
				| 'q_proj'
				| 'k_proj'
				| 'v_proj'
				| 'o_proj'
				| 'gate_proj'
				| 'up_proj'
				| 'down_proj';
	  }
	| { type: 'attn-cell'; qIdx: number; kIdx: number }
	| { type: 'swiglu' }
	| null;

import {
	loadDecodeTensors,
	loadGlobalTensors,
	loadIndex,
	loadLayerTensors,
	loadManifest,
	loadModelMeta,
	loadWeightsForLayer
} from '#lib/data/loader';
import { computeSamplingFunnel, verifyCausalSoftmax } from '#lib/math/sampling';
import type {
	AttentionStage,
	DataIndex,
	DeepDiveTab,
	ExampleManifest,
	ExpandedBlockId,
	ModelMeta,
	PopoverKind,
	Qwen3Config,
	SamplingMode,
	TensorMap,
	WeightsMeta
} from '#lib/types';

const DEFAULT_CFG: Qwen3Config = {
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
};

class AppStore {
	index = $state<DataIndex | null>(null);
	modelId = $state<string>('qwen3-0.6b');
	exampleId = $state<string>('poem');

	modelMeta = $state<ModelMeta | null>(null);
	otherModelMeta = $state<ModelMeta | null>(null);
	otherManifest = $state<ExampleManifest | null>(null);

	manifest = $state<ExampleManifest | null>(null);
	globalTensors = $state<TensorMap | null>(null);
	layerTensors = $state<TensorMap | null>(null);
	decodeTensors = $state<TensorMap | null>(null);

	weightsMeta = $state<WeightsMeta | null>(null);
	weightsGlobal = $state<TensorMap | null>(null);
	weightsLayer = $state<TensorMap | null>(null);

	// Transformer Explainer core visual states
	layer = $state<number>(0); // Starts at Block 1 of 28 (layer 0), just like original!
	head = $state<number>(0); // Head 1 of 16
	tokenIdx = $state<number>(0);
	expandedBlock = $state<ExpandedBlockId>(null); // Collapsed by default!

	hoveredMatrixCell = $state<{ row: number | null; col: number | null }>({
		row: null,
		col: null
	});
	hoveredKeyIdx = $state<number | null>(null);
	hoveredQueryIdx = $state<number | null>(null);
	hoveredProbIdx = $state<number | null>(null);
	activeResidual = $state<'attn' | 'mlp' | null>(null);
	isBlockBoundingActive = $state<boolean>(false);
	cursorTooltip = $state<{ text: string; x: number; y: number } | null>(null);

	attnStage = $state<AttentionStage>('probs');
	decodeStep = $state<number>(0);

	temperature = $state<number>(0.8);
	samplingMode = $state<SamplingMode>('top-k');
	topK = $state<number>(5);
	topP = $state<number>(0.9);

	popover = $state<PopoverKind>(null);
	deepDiveTab = $state<DeepDiveTab>('logit-lens');

	tourOpen = $state<boolean>(true);
	tourStep = $state<number>(0);
	tourHighlightId = $state<string | null>(null);

	layoutRevision = $state<number>(0);

	loading = $state<boolean>(true);
	layerLoading = $state<boolean>(false);
	error = $state<string | null>(null);

	private reqCounter = 0;
	private layerReqCounter = 0;

	cfg = $derived<Qwen3Config>(this.modelMeta?.config ?? DEFAULT_CFG);
	nRep = $derived<number>(
		Math.max(1, Math.floor(this.cfg.num_attention_heads / this.cfg.num_key_value_heads))
	);
	kvHead = $derived<number>(Math.floor(this.head / this.nRep));
	siblingHead = $derived<number>(this.head ^ 1);

	promptTokens = $derived(this.manifest?.tokens ?? []);
	seqLen = $derived(this.promptTokens.length);

	activeCandidates = $derived.by(() => {
		if (!this.manifest) return [];
		if (this.decodeStep === 0) return this.manifest.top_next;
		const st = this.manifest.decode.steps[this.decodeStep];
		return st ? st.topk : this.manifest.top_next;
	});

	activeFullLogits = $derived.by(() => {
		if (this.decodeStep === 0) {
			return this.globalTensors?.logits_last?.data ?? null;
		}
		return this.decodeTensors?.[`logits_${this.decodeStep}`]?.data ?? null;
	});

	sampling = $derived(
		computeSamplingFunnel(
			this.activeCandidates,
			this.temperature,
			this.samplingMode === 'top-k' ? this.topK : 50,
			this.samplingMode === 'top-p' ? this.topP : 1.0,
			this.activeFullLogits
		)
	);

	predictedToken = $derived(this.sampling.items[0] ?? null);

	softmaxCheck = $derived.by(() => {
		const scores = this.layerTensors?.scores;
		const probs = this.layerTensors?.probs;
		if (!scores || !probs || !this.seqLen) return null;
		return verifyCausalSoftmax(
			scores.data,
			probs.data,
			this.cfg.num_attention_heads,
			this.seqLen
		);
	});

	bumpLayout() {
		this.layoutRevision += 1;
	}

	toggleExpand(id: Exclude<ExpandedBlockId, null>) {
		this.expandedBlock = this.expandedBlock === id ? null : id;
		this.bumpLayout();
	}

	setExpanded(id: ExpandedBlockId) {
		if (this.expandedBlock !== id) {
			this.expandedBlock = id;
			this.bumpLayout();
		}
	}

	async init() {
		this.loading = true;
		this.error = null;
		try {
			const idx = await loadIndex();
			this.index = idx;
			const firstModel = idx.models[0]?.id ?? 'qwen3-0.6b';
			this.modelId = firstModel;
			const exList = idx.models[0]?.examples ?? [];
			const preferred =
				exList.find((e) => e.id === 'capital') ??
				exList.find((e) => e.id === 'poem') ??
				exList[0];
			if (preferred) this.exampleId = preferred.id;
			await this.reloadModelAndExample(true);
		} catch (e) {
			this.error = e instanceof Error ? e.message : String(e);
		} finally {
			this.loading = false;
			this.bumpLayout();
		}
	}

	async selectModel(newModelId: string) {
		if (newModelId === this.modelId && this.modelMeta) return;
		this.modelId = newModelId;
		await this.reloadModelAndExample(false);
		this.bumpLayout();
	}

	async selectExample(newExampleId: string) {
		if (newExampleId === this.exampleId && this.manifest) return;
		this.exampleId = newExampleId;
		this.decodeStep = 0;
		await this.reloadModelAndExample(true);
		this.bumpLayout();
	}

	private async reloadModelAndExample(resetTokenToLast: boolean) {
		const req = ++this.reqCounter;
		this.loading = true;
		this.error = null;
		try {
			const meta = await loadModelMeta(this.modelId);
			const validEx =
				meta.examples.find((e) => e.id === this.exampleId)?.id ??
				meta.examples[0]?.id ??
				this.exampleId;
			this.exampleId = validEx;

			const manifest = await loadManifest(this.modelId, validEx);
			const clampedLayer = Math.max(0, Math.min(this.layer, meta.config.num_hidden_layers - 1));

			const [glob, lay, dec, wts] = await Promise.all([
				loadGlobalTensors(this.modelId, manifest),
				loadLayerTensors(this.modelId, manifest, clampedLayer),
				loadDecodeTensors(this.modelId, manifest),
				loadWeightsForLayer(this.modelId, clampedLayer)
			]);

			if (req !== this.reqCounter) return;
			this.modelMeta = meta;
			this.manifest = manifest;
			this.layer = clampedLayer;
			this.globalTensors = glob;
			this.layerTensors = lay;
			this.decodeTensors = dec;
			this.weightsMeta = wts.meta;
			this.weightsGlobal = wts.globalTensors;
			this.weightsLayer = wts.layerTensors;

			if (resetTokenToLast || this.tokenIdx >= manifest.tokens.length) {
				this.tokenIdx = Math.max(0, manifest.tokens.length - 1);
			}
			if (this.decodeStep >= manifest.decode.steps.length) {
				this.decodeStep = 0;
			}

			const sibling = this.index?.models.find((m) => m.id !== this.modelId);
			if (sibling) {
				Promise.all([
					loadModelMeta(sibling.id),
					loadManifest(sibling.id, validEx).catch(() => null)
				])
					.then(([om, oMan]) => {
						if (req === this.reqCounter) {
							this.otherModelMeta = om;
							this.otherManifest = oMan;
						}
					})
					.catch(() => {});
			} else {
				this.otherModelMeta = null;
				this.otherManifest = null;
			}
		} catch (e) {
			if (req === this.reqCounter) {
				this.error = e instanceof Error ? e.message : String(e);
			}
		} finally {
			if (req === this.reqCounter) {
				this.loading = false;
			}
		}
	}

	async setLayer(nextLayer: number) {
		const total = this.cfg.num_hidden_layers ?? 28;
		const wrapped = ((Math.round(nextLayer) % total) + total) % total;
		if (wrapped === this.layer && this.layerTensors) return;
		this.layer = wrapped;
		this.bumpLayout();
		if (!this.manifest) return;

		const lreq = ++this.layerReqCounter;
		this.layerLoading = true;
		try {
			const [lay, wts] = await Promise.all([
				loadLayerTensors(this.modelId, this.manifest, wrapped),
				loadWeightsForLayer(this.modelId, wrapped)
			]);
			if (lreq === this.layerReqCounter) {
				this.layerTensors = lay;
				this.weightsMeta = wts.meta;
				this.weightsGlobal = wts.globalTensors;
				this.weightsLayer = wts.layerTensors;
				this.bumpLayout();
			}
		} finally {
			if (lreq === this.layerReqCounter) {
				this.layerLoading = false;
			}
		}
	}

	setHead(h: number) {
		const total = this.cfg.num_attention_heads;
		this.head = ((h % total) + total) % total;
		this.bumpLayout();
	}

	setKvGroup(kv: number) {
		const target = Math.max(0, Math.min(this.cfg.num_key_value_heads - 1, kv)) * this.nRep;
		this.setHead(target);
	}

	stepDecode(delta = 1) {
		const maxSteps = Math.max(0, (this.manifest?.decode.steps.length ?? 1) - 1);
		this.decodeStep = Math.max(0, Math.min(maxSteps, this.decodeStep + delta));
		this.bumpLayout();
	}

	resetDecode() {
		this.decodeStep = 0;
		this.bumpLayout();
	}
}

export const app = new AppStore();

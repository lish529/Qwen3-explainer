import { resolve } from '$app/paths';
import {
	getFallbackDecodeTensors,
	getFallbackGlobalTensors,
	getFallbackIndex,
	getFallbackLayerTensors,
	getFallbackManifest,
	getFallbackModelMeta,
	getFallbackWeights
} from '#lib/data/fallback';
import { unpackBinBuffer } from '#lib/math/fp16';
import type {
	DataIndex,
	ExampleManifest,
	ModelMeta,
	TensorEntry,
	TensorMap,
	WeightsMeta
} from '#lib/types';

let offlineFallbackActive = false;

const jsonCache = new Map<string, Promise<unknown>>();
const binCache = new Map<string, Promise<TensorMap>>();

export function getDataBaseUrl(): string {
	const envBase = import.meta.env.VITE_DATA_BASE as string | undefined;
	if (envBase && envBase.trim()) {
		return envBase.replace(/\/+$/, '');
	}
	const root = resolve('/').replace(/\/+$/, '');
	return `${root}/data`;
}

function dataUrl(relPath: string): string {
	return `${getDataBaseUrl()}/${relPath.replace(/^\/+/, '')}`;
}

async function fetchJsonCached<T>(relPath: string): Promise<T> {
	const url = dataUrl(relPath);
	let p = jsonCache.get(url) as Promise<T> | undefined;
	if (!p) {
		p = fetch(url).then((res) => {
			if (!res.ok) throw new Error(`HTTP ${res.status} for ${url}`);
			return res.json() as Promise<T>;
		});
		jsonCache.set(url, p);
	}
	return p;
}

async function fetchBinCached(relPath: string, entries: TensorEntry[]): Promise<TensorMap> {
	const url = dataUrl(relPath);
	let p = binCache.get(url);
	if (!p) {
		p = fetch(url)
			.then((res) => {
				if (!res.ok) throw new Error(`HTTP ${res.status} for ${url}`);
				return res.arrayBuffer();
			})
			.then((buf) => unpackBinBuffer(buf, entries));
		binCache.set(url, p);
	}
	return p;
}

export async function loadIndex(): Promise<DataIndex> {
	try {
		const idx = await fetchJsonCached<DataIndex>('index.json');
		offlineFallbackActive = false;
		return idx;
	} catch {
		offlineFallbackActive = true;
		return getFallbackIndex();
	}
}

export function isOfflineFallback(): boolean {
	return offlineFallbackActive;
}

export async function loadModelMeta(modelId: string): Promise<ModelMeta> {
	if (offlineFallbackActive) return getFallbackModelMeta(modelId);
	return fetchJsonCached<ModelMeta>(`${modelId}/model.json`);
}

export async function loadManifest(modelId: string, exampleId: string): Promise<ExampleManifest> {
	if (offlineFallbackActive) return getFallbackManifest(modelId, exampleId);
	return fetchJsonCached<ExampleManifest>(`${modelId}/${exampleId}/manifest.json`);
}

export async function loadGlobalTensors(
	modelId: string,
	manifest: ExampleManifest
): Promise<TensorMap> {
	if (offlineFallbackActive) return getFallbackGlobalTensors(modelId, manifest);
	const entries = manifest.tensors['global.bin'] ?? [];
	return fetchBinCached(`${modelId}/${manifest.id}/global.bin`, entries);
}

export async function loadLayerTensors(
	modelId: string,
	manifest: ExampleManifest,
	layer: number
): Promise<TensorMap> {
	if (offlineFallbackActive) return getFallbackLayerTensors(modelId, manifest, layer);
	const fn = `layer_${String(layer).padStart(2, '0')}.bin`;
	const entries = manifest.tensors[fn] ?? [];
	return fetchBinCached(`${modelId}/${manifest.id}/${fn}`, entries);
}

export async function loadDecodeTensors(
	modelId: string,
	manifest: ExampleManifest
): Promise<TensorMap> {
	if (offlineFallbackActive) return getFallbackDecodeTensors(modelId, manifest);
	return fetchBinCached(
		`${modelId}/${manifest.id}/${manifest.decode.file}`,
		manifest.decode.tensors
	);
}

export async function loadWeightsForLayer(
	modelId: string,
	layer: number
): Promise<{ meta: WeightsMeta; globalTensors: TensorMap; layerTensors: TensorMap }> {
	if (offlineFallbackActive) return getFallbackWeights(modelId, layer);
	const meta = await fetchJsonCached<WeightsMeta>(`${modelId}/weights/weights.json`);
	const layerEntry = meta.layers[layer] ?? meta.layers[0];
	const [globalTensors, layerTensors] = await Promise.all([
		fetchBinCached(`${modelId}/weights/global.bin`, meta.global),
		fetchBinCached(`${modelId}/weights/${layerEntry.file}`, layerEntry.tensors)
	]);
	return { meta, globalTensors, layerTensors };
}

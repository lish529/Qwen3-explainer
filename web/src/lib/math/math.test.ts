import { describe, expect, it } from 'vitest';
import { decodeFloat16, encodeFloat16, unpackBinBuffer, vecDot } from '#lib/math/fp16';
import {
	computeParamBreakdown,
	computeSamplingFunnel,
	rotateRopePair,
	verifyCausalSoftmax
} from '#lib/math/sampling';
import { getFallbackLayerTensors, getFallbackManifest, getFallbackModelMeta } from '#lib/data/fallback';

describe('fp16 codec & binary tensor unpacker', () => {
	it('round-trips normal, negative, zero, and small values accurately', () => {
		const vals = new Float32Array([0, -0, 1, -1, 3.14159, -0.00042, 128.5, -2048]);
		const u16 = encodeFloat16(vals);
		const out = decodeFloat16(u16.buffer, 0, vals.length);
		for (let i = 0; i < vals.length; i++) {
			expect(out[i]).toBeCloseTo(vals[i], 2);
		}
	});

	it('unpacks mixed f16 and f32 tensors at 4-byte aligned offsets', () => {
		const a = encodeFloat16(new Float32Array([1.5, -2.25, 0.5, 4.0])); // 8 bytes
		const b = new Float32Array([100000.5, -99999.25]); // 8 bytes
		const buf = new ArrayBuffer(16);
		new Uint16Array(buf, 0, 4).set(a);
		new Float32Array(buf, 8, 2).set(b);

		const map = unpackBinBuffer(buf, [
			{ name: 'a', shape: [2, 2], dtype: 'f16', offset: 0, absmax: 4 },
			{ name: 'b', shape: [2], dtype: 'f32', offset: 8, absmax: 100000.5 }
		]);
		expect(map.a.shape).toEqual([2, 2]);
		expect(map.a.data[0]).toBeCloseTo(1.5, 4);
		expect(map.a.data[1]).toBeCloseTo(-2.25, 4);
		expect(map.b.data[0]).toBeCloseTo(100000.5, 2);
	});
});

describe('Qwen3 parameter breakdown & architecture math', () => {
	it('matches exact parameter counts of Qwen3-0.6B and Qwen3-1.7B', () => {
		const m06 = getFallbackModelMeta('qwen3-0.6b');
		const m17 = getFallbackModelMeta('qwen3-1.7b');
		const p06 = computeParamBreakdown(m06.config);
		const p17 = computeParamBreakdown(m17.config);

		// Qwen3-0.6B: 596,049,920 total, 440,467,456 non-embedding, 112 KB/tok KV cache
		expect(p06.total).toBe(596_049_920);
		expect(p06.non_embedding).toBe(440_467_456);
		expect(p06.kv_cache_bytes_per_token_bf16).toBe(114_688); // 112 * 1024

		// Qwen3-1.7B: 1,720,574,976 total, 1,409,410,048 non-embedding, SAME 112 KB/tok KV cache!
		expect(p17.total).toBe(1_720_574_976);
		expect(p17.non_embedding).toBe(1_409_410_048);
		expect(p17.kv_cache_bytes_per_token_bf16).toBe(114_688);
	});

	it('preserves RoPE relative-distance dot-product invariance', () => {
		const hd = 128;
		const q = new Float32Array(hd).map((_, i) => Math.sin(i * 0.37));
		const k = new Float32Array(hd).map((_, i) => Math.cos(i * 0.23));

		const rotVec = (v: Float32Array, pos: number) => {
			const out = new Float32Array(hd);
			const half = hd / 2;
			for (let i = 0; i < half; i++) {
				const r = rotateRopePair(v[i], v[i + half], pos, i, hd, 1_000_000);
				out[i] = r.y1;
				out[i + half] = r.y2;
			}
			return out;
		};

		const dot_5_2 = vecDot(rotVec(q, 5), rotVec(k, 2));
		const dot_19_16 = vecDot(rotVec(q, 19), rotVec(k, 16));
		const dot_7_7 = vecDot(rotVec(q, 7), rotVec(k, 7));

		expect(dot_5_2).toBeCloseTo(dot_19_16, 4);
		expect(dot_7_7).toBeCloseTo(vecDot(q, k), 4);
	});

	it('passes causal softmax cross-verification on generated layer tensors', () => {
		const manifest = getFallbackManifest('qwen3-0.6b', 'poem');
		const tensors = getFallbackLayerTensors('qwen3-0.6b', manifest, 5);
		const T = manifest.tokens.length;
		const check = verifyCausalSoftmax(tensors.scores.data, tensors.probs.data, 16, T);
		expect(check.valid).toBe(true);
		expect(check.maxAbsDiff).toBeLessThan(1e-5);
	});
});

describe('Temperature, Top-k, and Top-p sampling funnel', () => {
	it('computes exact full-vocab softmax, top-k, and nucleus top-p renormalization', () => {
		const full = new Float32Array([10, 9, 8, 7, 1, 0]);
		const cands = [
			{ id: 0, text: 'A', logit: 10, p: 0 },
			{ id: 1, text: 'B', logit: 9, p: 0 },
			{ id: 2, text: 'C', logit: 8, p: 0 },
			{ id: 3, text: 'D', logit: 7, p: 0 }
		];

		// Top-k = 2 keeps only A and B
		const r1 = computeSamplingFunnel(cands, 1.0, 2, 1.0, full);
		expect(r1.keptCount).toBe(2);
		expect(r1.items[0].kept).toBe(true);
		expect(r1.items[1].kept).toBe(true);
		expect(r1.items[2].kept).toBe(false);
		expect(r1.items[0].finalProb + r1.items[1].finalProb).toBeCloseTo(1.0, 6);
		expect(r1.items[0].finalProb / r1.items[1].finalProb).toBeCloseTo(Math.E, 5);

		// Very low temperature approaches greedy argmax
		const rGreedy = computeSamplingFunnel(cands, 0.05, 50, 0.95, full);
		expect(rGreedy.keptCount).toBe(1);
		expect(rGreedy.items[0].finalProb).toBeCloseTo(1.0, 6);
	});
});

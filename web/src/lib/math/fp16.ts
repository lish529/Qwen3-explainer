import type { TensorEntry, TensorMap, TensorView } from '#lib/types';

/**
 * Precomputed lookup table converting every 16-bit IEEE 754 half-precision
 * bit pattern (0..65535) to its exact IEEE 754 float32 value.
 * Decoding 1 MB of fp16 takes < 2 ms and has zero browser compatibility risk.
 */
const F16_TABLE = (() => {
	const tbl = new Float32Array(65536);
	const buf = new ArrayBuffer(4);
	const u32 = new Uint32Array(buf);
	const f32 = new Float32Array(buf);

	for (let h = 0; h < 65536; h++) {
		const sign = (h & 0x8000) << 16;
		const exp = (h >> 10) & 0x1f;
		const mant = h & 0x03ff;

		if (exp === 0) {
			if (mant === 0) {
				u32[0] = sign;
				tbl[h] = f32[0];
			} else {
				// Subnormal fp16: (-1)^s * 2^-14 * (mant / 1024)
				const val = Math.pow(2, -24) * mant;
				tbl[h] = sign ? -val : val;
			}
		} else if (exp === 0x1f) {
			u32[0] = sign | 0x7f800000 | (mant << 13);
			tbl[h] = f32[0];
		} else {
			u32[0] = sign | ((exp + 112) << 23) | (mant << 13);
			tbl[h] = f32[0];
		}
	}
	return tbl;
})();

export function decodeFloat16(
	buffer: ArrayBufferLike,
	byteOffset: number,
	length: number
): Float32Array {
	const out = new Float32Array(length);
	if (byteOffset % 2 === 0) {
		const u16 = new Uint16Array(buffer, byteOffset, length);
		for (let i = 0; i < length; i++) {
			out[i] = F16_TABLE[u16[i]];
		}
	} else {
		const dv = new DataView(buffer, byteOffset, length * 2);
		for (let i = 0; i < length; i++) {
			out[i] = F16_TABLE[dv.getUint16(i * 2, true)];
		}
	}
	return out;
}

export function encodeFloat16(src: Float32Array): Uint16Array {
	const out = new Uint16Array(src.length);
	const buf = new ArrayBuffer(4);
	const f32 = new Float32Array(buf);
	const u32 = new Uint32Array(buf);
	for (let i = 0; i < src.length; i++) {
		f32[0] = src[i];
		const x = u32[0];
		const sign = (x >>> 16) & 0x8000;
		let exp = ((x >>> 23) & 0xff) - 127 + 15;
		let mant = x & 0x7fffff;
		if (exp <= 0) {
			if (exp < -10) {
				out[i] = sign;
			} else {
				mant = (mant | 0x800000) >>> (1 - exp);
				out[i] = sign | ((mant + 0x1000) >>> 13);
			}
		} else if (exp >= 0x1f) {
			out[i] = sign | 0x7c00 | (mant && ((x >>> 23) & 0xff) === 0xff ? 1 : 0);
		} else {
			out[i] = sign | (exp << 10) | ((mant + 0x1000) >>> 13);
		}
	}
	return out;
}

export function unpackBinBuffer(buffer: ArrayBuffer, entries: TensorEntry[]): TensorMap {
	const map: TensorMap = {};
	for (const e of entries) {
		const numel = e.shape.reduce((a, b) => a * b, 1);
		let data: Float32Array;
		if (e.dtype === 'f16') {
			data = decodeFloat16(buffer, e.offset, numel);
		} else {
			if (e.offset % 4 === 0) {
				data = new Float32Array(buffer.slice(e.offset, e.offset + numel * 4));
			} else {
				const dv = new DataView(buffer, e.offset, numel * 4);
				data = new Float32Array(numel);
				for (let i = 0; i < numel; i++) data[i] = dv.getFloat32(i * 4, true);
			}
		}
		map[e.name] = {
			name: e.name,
			shape: e.shape,
			data,
			absmax: e.absmax
		};
	}
	return map;
}

/** Extract 1D row from a 2D (T, D) tensor */
export function row2D(tv: TensorView | undefined, r: number): Float32Array {
	if (!tv || tv.shape.length < 2) return new Float32Array(0);
	const D = tv.shape[1];
	const clamped = Math.max(0, Math.min(r, tv.shape[0] - 1));
	return tv.data.subarray(clamped * D, (clamped + 1) * D);
}

/** Extract 1D head slice (hd) from a 3D (T, H, hd) tensor */
export function sliceTHd(tv: TensorView | undefined, t: number, h: number): Float32Array {
	if (!tv || tv.shape.length !== 3) return new Float32Array(0);
	const [T, H, hd] = tv.shape;
	const ct = Math.max(0, Math.min(t, T - 1));
	const ch = Math.max(0, Math.min(h, H - 1));
	const start = (ct * H + ch) * hd;
	return tv.data.subarray(start, start + hd);
}

/** Extract 2D (T, T) matrix for head h from a 3D (H, T, T) tensor */
export function sliceHeadMatrix(tv: TensorView | undefined, h: number): { T: number; mat: Float32Array } {
	if (!tv || tv.shape.length !== 3) return { T: 0, mat: new Float32Array(0) };
	const [H, T] = tv.shape;
	const ch = Math.max(0, Math.min(h, H - 1));
	const stride = T * T;
	return { T, mat: tv.data.subarray(ch * stride, (ch + 1) * stride) };
}

export function vecL2Norm(v: Float32Array): number {
	if (!v.length) return 0;
	let s = 0;
	for (let i = 0; i < v.length; i++) s += v[i] * v[i];
	return Math.sqrt(s);
}

export function vecRms(v: Float32Array, eps = 1e-6): number {
	if (!v.length) return 0;
	let s = 0;
	for (let i = 0; i < v.length; i++) s += v[i] * v[i];
	return Math.sqrt(s / v.length + eps);
}

export function vecDot(a: Float32Array, b: Float32Array): number {
	const n = Math.min(a.length, b.length);
	let s = 0;
	for (let i = 0; i < n; i++) s += a[i] * b[i];
	return s;
}

export function vecStats(v: Float32Array): { min: number; max: number; mean: number; rms: number; l2: number } {
	if (!v.length) return { min: 0, max: 0, mean: 0, rms: 0, l2: 0 };
	let min = Infinity;
	let max = -Infinity;
	let sum = 0;
	let sq = 0;
	for (let i = 0; i < v.length; i++) {
		const x = v[i];
		if (x < min) min = x;
		if (x > max) max = x;
		sum += x;
		sq += x * x;
	}
	return {
		min,
		max,
		mean: sum / v.length,
		rms: Math.sqrt(sq / v.length),
		l2: Math.sqrt(sq)
	};
}

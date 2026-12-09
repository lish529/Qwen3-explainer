import { format } from 'd3-format';

export const fmtFloat = (v: number, digits = 3): string => {
	if (!Number.isFinite(v)) return '—';
	if (Math.abs(v) > 0 && Math.abs(v) < 0.0005) return v.toExponential(1);
	return v.toFixed(digits);
};

export const fmtPct = (p: number, digits = 1): string => {
	if (!Number.isFinite(p)) return '—';
	if (p * 100 > 0 && p * 100 < 0.05) return '<0.1%';
	return `${(p * 100).toFixed(digits)}%`;
};

export const fmtInt = format(',');

export function fmtParams(n: number): string {
	if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
	if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
	if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K`;
	return String(n);
}

export function fmtBytes(bytes: number): string {
	if (bytes >= 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
	if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
	if (bytes >= 1024) return `${(bytes / 1024).toFixed(0)} KB`;
	return `${bytes} B`;
}

/** Readable display label for whitespace/control tokens like '\n' or ' Paris' */
export function displayTokenText(text: string): string {
	if (text === '\n') return '↵\\n';
	if (text === '\n\n') return '↵\\n\\n';
	if (text === '\r\n') return '↵\\r\\n';
	if (text === '\t') return '⇥\\t';
	if (/^ +$/.test(text)) return '␣'.repeat(text.length);
	let out = text.replace(/\n/g, '↵');
	if (out.startsWith(' ')) out = '␣' + out.slice(1);
	return out;
}

/** Diverging blue–white–rose color for signed activation values u in [-1, 1] */
export function divergingRgb(u: number): [number, number, number] {
	const c = Math.max(-1, Math.min(1, u));
	if (c >= 0) {
		// white (248, 250, 252) -> rose/red (225, 29, 72)
		const t = Math.pow(c, 0.72);
		return [
			Math.round(248 + (225 - 248) * t),
			Math.round(250 + (29 - 250) * t),
			Math.round(252 + (72 - 252) * t)
		];
	} else {
		// white (248, 250, 252) -> royal blue (37, 99, 235)
		const t = Math.pow(-c, 0.72);
		return [
			Math.round(248 + (37 - 248) * t),
			Math.round(250 + (99 - 250) * t),
			Math.round(252 + (235 - 252) * t)
		];
	}
}

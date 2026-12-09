import { app } from '#lib/state.svelte';

export interface TourPage {
	id: string;
	short: string;
	title: string;
	body: string;
	formula?: string;
	targetId?: string;
	onEnter?: () => void;
}

export const TOUR_PAGES: TourPage[] = [
	{
		id: 'intro',
		short: '1. 总览',
		title: '什么是 Qwen3？现代 Transformer 怎么一步步生成文字？',
		body: '与原版 Transformer Explainer 展示的 2019 年 GPT-2 (124M) 不同，<strong>Qwen3-0.6B / 1.7B</strong> 代表了 2025 年现代开源大模型的主流标准架构：<strong>Byte-level BPE + RMSNorm + GQA 分组查询注意力 + QK-Norm + RoPE (θ=10⁶) + SwiGLU + 共享词表权重</strong>。它的本质目标依然只有一个：给定上下文，预测下一个最可能出现的 Token。',
		targetId: 'tour-topbar'
	},
	{
		id: 'prompt-bpe',
		short: '2. 分词',
		title: '字节级 BPE 分词（Byte-level BPE）与特殊控制符',
		body: '输入文本首先被切分为 <strong>151,936</strong> 词表中的子词 ID。常见双字词（如「明月」「地上」「智能」）会被合并成单个 Token，生僻字则退化为 UTF-8 字节组合，永不出现未知词 <code>[UNK]</code>。切换到「Chat 模板」示例还能看到 <code>&lt;|im_start|&gt;</code> 与控制思考模式的 <code>&lt;think&gt;&lt;/think&gt;</code> 特殊 Token。',
		targetId: 'tour-prompt-bar'
	},
	{
		id: 'embedding',
		short: '3. 词嵌入',
		title: '词嵌入查表 — 注意：此处不加位置向量！',
		body: '每个 Token ID 直接从形状为 <code>[151936, d]</code> 的嵌入矩阵中取出对应的第 ID 行向量（0.6B 为 <strong>1024 维</strong>，1.7B 为 <strong>2048 维</strong>）。<strong>与 GPT-2 的第一个重大区别</strong>：Qwen3 完全取消了绝对位置嵌入相加，位置信息推迟到每个注意力层内部用旋转矩阵注入。',
		formula: 'x_0[t] = W_{\\text{embed}}[\\text{id}_t] \\in \\mathbb{R}^d',
		targetId: 'tour-embedding'
	},
	{
		id: 'rmsnorm',
		short: '4. RMSNorm',
		title: 'Pre-Norm 残差主干与 RMSNorm 均方根归一化',
		body: '进入每一层注意力或 MLP 之前，先做 <strong>RMSNorm</strong>（只除以均方根，不减均值、无偏置项 β）。主干残差通路保持纯粹的加法直通，避免 28 层深网络出现梯度消失。点击「① RMSNorm」按钮可查看当前层真实的 γ 缩放向量。',
		formula: '\\text{RMSNorm}(x) = \\frac{x}{\\sqrt{\\frac{1}{d}\\sum_{i=1}^d x_i^2 + 10^{-6}}} \\odot \\gamma',
		targetId: 'tour-transformer-block'
	},
	{
		id: 'gqa',
		short: '5. GQA 分组注意力',
		title: 'GQA：16 个 Query 头共享 8 个 KV 头（非对称投影）',
		body: '标准多头注意力（MHA）为每个 Q 头都配备独立的 K、V 头，导致生成时 KV Cache 极度占显存。Qwen3 采用 <strong>2:1 分组查询注意力（GQA）</strong>：投影出 <strong>16 个 Q 头</strong>（共 2048 维——注意在 0.6B 中比残差 1024 维还宽一倍！），但只投影 <strong>8 个 K 头和 8 个 V 头</strong>（共 1024 维），每两个相邻 Q 头（如 Q0 与 Q1）共享同一组 KV0。',
		targetId: 'tour-gqa-heads'
	},
	{
		id: 'qknorm',
		short: '6. QK-Norm',
		title: 'QK-Norm：Qwen3 相比 Qwen2.5 的关键架构升级',
		body: 'Qwen2.5 在 QKV 投影中保留了 bias，而 <strong>Qwen3 去掉了全部线性层偏置</strong>，改为在每个头的 128 维 Q 和 K 向量上各加一个独立的 <strong>128 维 RMSNorm</strong>（<code>q_norm</code> / <code>k_norm</code>）。这能严格限制点积规模，防止深层注意力分数失控饱和。点击「② QK-Norm」可对比全部 16 个头归一化前后的范数。',
		formula: '\\tilde{q}_{t,h} = \\text{RMSNorm}_{128}(q_{t,h}), \\quad \\tilde{k}_{t,g} = \\text{RMSNorm}_{128}(k_{t,g})',
		targetId: 'tour-qknorm-pill'
	},
	{
		id: 'rope',
		short: '7. RoPE 旋转编码',
		title: 'RoPE 旋转位置编码（基频 θ = 1,000,000）',
		body: '把 128 维单头向量配对成 <strong>64 个二维平面</strong> <code>(i, i+64)</code>，在位置 <i>m</i> 处按不同角速度旋转 <code>m·θᵢ</code>。由于两个旋转后向量的点积只取决于它们的<strong>夹角差 (m − n)·θᵢ</strong>，模型天然获得了相对位置感知！基频高达 10⁶，支撑长达 40,960 的上下文窗口。',
		formula: '\\langle R_m \\tilde{q},\\, R_n \\tilde{k} \\rangle = f(\\tilde{q}, \\tilde{k},\\, m - n)',
		targetId: 'tour-rope-pill'
	},
	{
		id: 'attn-matrix',
		short: '8. 因果注意力矩阵',
		title: '四步看懂注意力矩阵：点积 → ÷√128 → 因果掩码 → Softmax',
		body: '在注意力矩阵右上角切换 <strong>1. QKᵀ → 2. ÷√128 → 3. +因果掩码 → 4. Softmax</strong> 四个按钮，可以看到原始点积如何缩放、未来位置 (k &gt; q) 如何被置为 −∞，最后每一行变成和为 100% 的概率权重。点击任意单元格可查看 128 维点积的完整计算过程！',
		formula: 'A_h = \\text{softmax}\\!\\left(\\frac{Q_{\\text{rope},h} K_{\\text{rope},\\lfloor h/2\\rfloor}^\\top}{\\sqrt{128}} + M_{\\text{causal}}\\right)',
		targetId: 'tour-attn-matrix'
	},
	{
		id: 'swiglu',
		short: '9. SwiGLU 前馈层',
		title: 'SwiGLU 门控 MLP：双路乘积特征筛选器',
		body: '注意力负责在<strong>不同 Token 之间交换上下文信息</strong>；紧随其后的 SwiGLU MLP 则在<strong>每个 Token 自身内部</strong>做 3 倍维度的非线性知识提取（0.6B 为 1024→3072→1024；1.7B 为 2048→6144→2048）。<code>gate</code> 分支经过平滑的 SiLU 激活后与 <code>up</code> 分支逐元素相乘，充当动态门控开关。',
		formula: '\\text{SwiGLU}(h) = \\big(\\text{SiLU}(h W_{\\text{gate}}^\\top) \\odot (h W_{\\text{up}}^\\top)\\big) W_{\\text{down}}^\\top',
		targetId: 'tour-swiglu'
	},
	{
		id: 'layers-lens',
		short: '10. 28层与Logit Lens',
		title: '28 层残差演化与 Logit Lens「透视镜」',
		body: '上方层导航栏展示了全部 <strong>0..27 共 28 层</strong>，每个按钮底部的绿色柱高代表最终预测词在该层就已经浮现出的概率（Logit Lens）。试试从 L0 切到 L14 再切到 L27：浅层主要关注局部语法和前一个词，中深层开始在最后一个位置汇聚语义并「锁定」最终答案！',
		targetId: 'tour-layer-bar',
		onEnter: () => {
			app.deepDiveTab = 'logit-lens';
		}
	},
	{
		id: 'output-sampling',
		short: '11. 权重共享与采样',
		title: '共享权重 LM Head 与 Temperature / Top-k / Top-p 采样漏斗',
		body: '第 27 层输出经过 Final RMSNorm 后，直接乘以词嵌入矩阵的转置 <code>W_embedᵀ</code> 得到 <strong>151,936 个候选词的 Logits</strong>（省去 1.56 亿～3.11 亿独立分类头参数！）。拖动顶栏的 <strong>Temp、Top-k、Top-p</strong> 滑块，右侧漏斗会基于全词表精确重算被保留和被截断剔除的候选词。',
		targetId: 'tour-output'
	},
	{
		id: 'kv-cache-compare',
		short: '12. KV Cache与规模对比',
		title: '为什么 0.6B 与 1.7B 的 KV Cache 完全一样大？',
		body: '向下滚动到深度专题区：切换「<strong>KV Cache 与自回归</strong>」和「<strong>0.6B vs 1.7B 对比</strong>」标签页。你会发现一个精妙的工程设计——Qwen3-1.7B 把残差和 MLP 宽度翻了一倍（1024→2048），但<strong>层数（28）、KV 头数（8）和单头维度（128）完全没变</strong>！因此两者每生成一个 Token 的 KV Cache 都是整整 <strong>112 KB</strong>。',
		targetId: 'tour-model-switcher',
		onEnter: () => {
			app.deepDiveTab = 'model-compare';
		}
	}
];

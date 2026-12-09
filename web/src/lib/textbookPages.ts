import { app } from '#lib/state.svelte';

export interface TourPage {
	id: string;
	title: string;
	content: string;
	highlightId?: string | null;
	onEnter?: () => void;
}

export const TOUR_PAGES: TourPage[] = [
	{
		id: 'what-is-qwen3',
		title: '什么是 Qwen3 Transformer？',
		content: `<p><strong>Transformer</strong> 是现代大语言模型的核心架构。原版 Transformer Explainer 展示的是 2019 年的 GPT-2（1.24 亿参数），而这里我们完整复刻同样的交互图解方式，带你透视现代主流架构 <strong>Qwen3-0.6B / 1.7B</strong> 的真实权重与逐层激活。</p>`,
		highlightId: null,
		onEnter: () => {
			app.setExpanded(null);
		}
	},
	{
		id: 'how-it-works',
		title: '大模型是怎么逐词生成的？',
		content: `<p>它并不是一次性写出整段话，而是每一步只回答一个问题：</p><blockquote>“紧接在当前输入后面，最可能出现的下一个词（Token）是什么？”</blockquote><p>在顶栏切换不同 <strong>Examples</strong>，或点击 <strong>Generate</strong> 把紫色预测词追加入输入，观察整张数据流图的实时变化。</p>`,
		highlightId: 'tour-generate-btn',
		onEnter: () => {
			app.setExpanded(null);
		}
	},
	{
		id: 'three-parts',
		title: '整体架构的三大阶段',
		content: `<p>从左到右，Qwen3 由三个核心部分组成：</p><div class="numbered-list"><div class="numbered-item"><span class="number-circle">1</span><div><strong>Embedding（词嵌入）</strong>：把文字切分为 Token 并查表变成数字向量。</div></div><div class="numbered-item"><span class="number-circle">2</span><div><strong>Transformer Blocks（×28 层）</strong>：用 GQA 自注意力交换上下文，再用 SwiGLU MLP 提炼特征。</div></div><div class="numbered-item"><span class="number-circle">3</span><div><strong>Probabilities（输出概率）</strong>：预测 151,936 词表中每个候选词的概率。</div></div></div>`,
		highlightId: 'tour-arch-overview',
		onEnter: () => {
			app.setExpanded(null);
		}
	},
	{
		id: 'embedding-intro',
		title: '点击展开：Embedding 词嵌入',
		content: `<p>模型不能直接读汉字或英文字母，必须先把文本拆成小单元（Token），再映射为一条长向量（0.6B 为 <strong>1024 维</strong>，1.7B 为 <strong>2048 维</strong>）。</p><p>图中每个小竖条代表一条真实向量——试试点击左上角的 <strong>Embedding 🔍</strong> 展开内部细节！</p>`,
		highlightId: 'tour-embedding-title',
		onEnter: () => {
			app.setExpanded(null);
		}
	},
	{
		id: 'token-embedding',
		title: '字节级 BPE 分词与词表查表',
		content: `<p>Qwen3 拥有 <strong>151,936</strong> 个词表项（是 GPT-2 的 3 倍）。常见词如「明月」「France」直接对应单个 ID；每个 ID 从嵌入矩阵中取出对应的那一行数字向量。</p>`,
		highlightId: 'tour-token-embed',
		onEnter: () => {
			app.setExpanded('embedding');
		}
	},
	{
		id: 'no-pos-add-rope',
		title: '与 GPT-2 的第一处代差：此处不加位置向量！',
		content: `<p>在 GPT-2 中，词嵌入后面会直接加上一个固定的位置向量；而 <strong>Qwen3 在这里加的是 0</strong>！</p><p>现代大模型把位置编码移到了每一层注意力内部，通过旋转向量的角度（<strong>RoPE</strong>）来表达词序。</p>`,
		highlightId: 'tour-pos-rope',
		onEnter: () => {
			app.setExpanded('embedding');
		}
	},
	{
		id: 'repetitive-blocks',
		title: '28 层重复堆叠的 Transformer Block',
		content: `<p>每个 <strong>Transformer Block</strong> 包含两步：<strong>GQA 自注意力</strong>（让不同位置的词互相传递信息）与 <strong>SwiGLU MLP</strong>（对每个词单独做深层非线性加工）。</p><p>Qwen3-0.6B 与 1.7B 都堆叠了整整 <strong>28 层</strong>——点击左上角 <code>‹ ›</code> 可在 28 层真实激活间切换！</p>`,
		highlightId: 'tour-blocks',
		onEnter: () => {
			app.setExpanded(null);
		}
	},
	{
		id: 'rmsnorm-residual',
		title: 'RMSNorm 与残差连接（Residual）',
		content: `<p>把鼠标悬停在输入竖条右侧的小圆点上：<strong>RMSNorm</strong> 只用均方根缩放向量（省去 LayerNorm 减均值的开销）；<strong>Residual +</strong> 则像高架桥一样把输入直接跨过子层相加，保证梯度顺畅穿过 28 层。</p>`,
		highlightId: 'op-attn-res-start',
		onEnter: () => {
			app.setExpanded(null);
		}
	},
	{
		id: 'gqa-qkv',
		title: 'GQA 非对称投影：Query、Key、Value',
		content: `<p>每个输入向量被投影成三组角色：<span class="blue">Query（查询）</span>、<span class="red">Key（键）</span>、<span class="green">Value（值）</span>。</p><p>仔细看竖条的高度比例：Qwen3 采用 <strong>分组查询注意力（GQA）</strong>，<span class="blue">Q</span> 有 <strong>16 个头</strong>（占一半高度），而 <span class="red">K</span> 和 <span class="green">V</span> 只有 <strong>8 个头</strong>（各占 1/4），使生成时的 KV Cache 显存直接减半！点击彩色流带可查看投影矩阵。</p>`,
		highlightId: 'tour-qkv-col',
		onEnter: () => {
			app.setExpanded(null);
		}
	},
	{
		id: 'multi-head-stack',
		title: '16 个注意力头与 2:1 共享 KV 组',
		content: `<p>重叠的白色卡片代表并行运行的 <strong>16 个 Query 注意力头</strong>。点击卡片右下角的 <code>‹ ›</code> 切换不同头：你会看到 <strong>Head 1 和 Head 2 共享同一个 KV 1</strong>，各自关注语法、指代或上下文中的不同模式。</p>`,
		highlightId: 'tour-head-pager',
		onEnter: () => {
			app.setExpanded(null);
		}
	},
	{
		id: 'qknorm-and-rope',
		title: 'Qwen3 标志升级：QK-Norm 与 RoPE(θ=10⁶)',
		content: `<p>在计算点积前，Qwen3 先对每个头的 128 维 Q、K 独立做一次 <strong>QK-Norm</strong>（防止深层注意力分数爆炸），再施加基频高达 <strong>10⁶ 的 RoPE 二维旋转</strong>（使点积仅取决于词间相对距离）。点击卡片左上角的两个小标签即可打开交互圆盘验证！</p>`,
		highlightId: 'tour-rope-badge',
		onEnter: () => {
			app.setExpanded(null);
		}
	},
	{
		id: 'masked-attention',
		title: '因果掩码注意力矩阵（点击展开三步曲）',
		content: `<p>圆点矩阵展示了每个词对前文各个词的关注程度（颜色越深权重越高）。我们已为你自动展开三步曲：<strong>Dot product (Q·Kᵀ) → Scaling · Mask (÷√128 并遮蔽未来词) → Softmax 归一化</strong>。点击任意圆点可查看 128 维点积明细！</p>`,
		highlightId: 'tour-attn-circle',
		onEnter: () => {
			app.setExpanded('attention');
		}
	},
	{
		id: 'swiglu-mlp',
		title: 'SwiGLU 门控前馈网络（3× 扩展维度）',
		content: `<p>注意力汇聚完上下文后，每个词进入 <strong>SwiGLU MLP</strong>：通过 <code>gate</code> 与 <code>up</code> 双分支扩展到 <strong>3 倍宽度</strong>（0.6B 为 3072 维，1.7B 为 6144 维），经 <code>SiLU(gate) ⊙ up</code> 动态门控筛选后再压缩回残差流。点击紫色→靛蓝流带可查看活跃神经元。</p>`,
		highlightId: 'tour-mlp-title',
		onEnter: () => {
			app.setExpanded(null);
		}
	},
	{
		id: 'probabilities-logits',
		title: '共享权重输出与概率展开（Probabilities）',
		content: `<p>穿过全部 28 层后，<strong>最后一个位置的向量</strong>与词嵌入转置矩阵 <code>W_embedᵀ</code> 相乘（0 额外参数！），得出 151,936 个词的原始分数 <strong>Logits</strong>。展开后可清楚看到 <code>Logits → Scaled → Top-k/Top-p → Softmax</code> 的完整数字演化。</p>`,
		highlightId: 'tour-prob-title',
		onEnter: () => {
			app.setExpanded('softmax');
		}
	},
	{
		id: 'temp-sampling',
		title: '调节 Temperature 与 Top-k / Top-p 采样',
		content: `<p>试着拖动右上角的 <strong>Temperature</strong>（越低越确定，越高越发散）以及 <strong>Top-k / Top-p</strong> 滑块：被截断剔除的候选词会被划掉（置为 −∞），剩余候选词重新归一化为最终采样概率。向下滚动页面还可查看 <strong>28 层 Logit Lens、KV Cache 计算器与 0.6B/1.7B 对比长文</strong>！</p>`,
		highlightId: 'tour-temp-control',
		onEnter: () => {
			app.setExpanded('softmax');
		}
	}
];

# Qwen3 Explainer — Qwen3-0.6B / 1.7B 交互式 Transformer 图解

模仿 [Polo Club Transformer Explainer](https://poloclub.github.io/transformer-explainer/) 的交互设计与深度可视化风格，专门拆解现代开源大模型 **Qwen3-0.6B**（596M 参数）与 **Qwen3-1.7B**（1.72B 参数）的完整架构与真实前向传播数据流。

## 核心特性

- **100% 真实架构与真实张量数据流**：`pipeline/qwen3_ref.py` 直接从 Hugging Face `safetensors` 读取官方权重，手写透明前向传播导出全部 28 层 × 19 个中间张量（`embed`、`attn_norm`、`q/k/v`、`q_normed/k_normed`、`q_rope/k_rope`、`scores`、`probs`、`attn_heads`、`o_proj`、`resid_mid`、`mlp_norm`、`gate/up/act/down`、`resid_out`、`final_norm`、`151,936` 维完整 `logits`），并通过自动化测试与官方 `Qwen3ForCausalLM` 严格对齐（`max|Δlogit| < 1e-3`）。
- **本地零模型占用**：本机无需下载任何模型权重；下载模型、对齐校验、张量导出、SvelteKit 静态站点构建与发布全部由 GitHub Actions (`.github/workflows/pages.yml`) 自动完成并部署到 GitHub Pages。
- **完整覆盖 Qwen3 相比 GPT-2 的七大现代演进**：
  1. **Byte-level BPE（151,936 词表）** + UTF-8 字节编码与 `<|im_start|>` / `<think>` 特殊控制符
  2. **Pre-Norm RMSNorm**（含真实可学习 $\gamma$ 向量可视化与 LayerNorm 对比）
  3. **GQA 分组查询注意力**（16 个 Query 头共享 8 个 KV 头，直观展现 0.6B 中 `1024 → 2048` 的非对称投影）
  4. **QK-Norm**（逐头 128 维 RMSNorm 前后范数分布对比）
  5. **RoPE 旋转位置编码（$\theta = 1,000,000$）**（64 组二维旋转圆盘 + 相对位置不变性现场验算）
  6. **SwiGLU 门控前馈网络**（双路 `SiLU(gate) ⊙ up` 与最活跃神经元追踪）
  7. **共享词表权重 LM Head** + 基于完整 151,936 词表的 **Temperature / Top-k / Top-p 实时采样漏斗**
- **四大深度专题视图**：
  - **Logit Lens 28 层预测透视热力图**
  - **KV Cache 显存计算器与单行自回归 Decode 注意力观察器**（`112 KB/token`）
  - **Qwen3-0.6B vs 1.7B 同深度倍增宽度对比**
  - **逐矩阵参数量精确核算表**

## 目录结构

```text
qwen3-explainer/
├── .github/workflows/pages.yml   # 云端下载真实模型 -> 对齐测试 -> 导出张量 -> 构建发布 GitHub Pages
├── examples.yaml                 # 6 个预设中英文/代码/算术/Chat 模板示例
├── pipeline/                     # Python 透明参考前向实现与导出管线
│   ├── qwen3_ref.py              # 手写 Qwen3 前向传播与参数核算
│   ├── export_all.py             # 导出 fp16 中间张量、Logit Lens、8 步 Decode 与权重热图
│   └── tests/                    # test_tiny.py (本地迷你随机模型) + test_real.py (CI 真实权重)
└── web/                          # SvelteKit 3 + Svelte 5 + Tailwind 4 + KaTeX + D3 静态前端
```

## 本地开发与测试（无需下载模型）

```bash
# 1. 本地算子与前向对齐单测（随机迷你 Qwen3，无需下载权重）
cd pipeline && python3 -m pytest -q tests/test_tiny.py

# 2. 前端类型检查、数学单测与静态构建
cd ../web
npm run check
npx vitest run
npm run build

# 3. 本地启动预览（未生成静态包时自动启用内置精确公式引擎；也可指向已部署的 Pages 数据）
# VITE_DATA_BASE=https://<user>.github.io/<repo>/data npm run dev
npm run dev
```

## 云端部署（GitHub Actions → GitHub Pages）

1. 在 GitHub 仓库的 **Settings → Pages → Build and deployment → Source** 中选择 **GitHub Actions**。
2. 将本仓库推送到 `main` 分支：
   ```bash
   git push -u origin main
   ```
3. GitHub Actions 会自动在云端下载 `Qwen/Qwen3-0.6B` 与 `Qwen/Qwen3-1.7B`、运行 `test_real.py` 校验误差 `< 1e-3`、导出全部预设示例的真实激活数据并发布到 GitHub Pages。

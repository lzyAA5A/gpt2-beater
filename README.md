# gpt2-beater —— 小体积自训练语言模型，目标：困惑度双打 GPT-2 124M

从零（自训练分词器 + 自写模型 + 自写训练循环）在**一张 8 GB 的 RTX 5060 Laptop** 上
训练一个 **84.6M 参数 / 161 MB (fp16)** 的语言模型，并在**相同协议**下击败
OpenAI GPT-2 124M（124.4M 参数 / 248 MB fp16）。

**结论速览**

| | GPT-2 124M | 本模型 |
|---|---|---|
| 参数 / fp16 体积 | 124.4M / 248 MiB | **84.6M / 161.5 MiB**（−32% / −35%） |
| WikiText-103 test BPB / PPL | 1.0833 / 30.58 | **1.0704 / 25.52** |
| 自留文本 BPB / PPL | 1.0352 / 27.25 | **1.0344 / 26.30** |
| 被判据要求「双集双赢」 | — | **✅ 四格全胜** |
| 训练成本 | — | 约 38 h（23.4 主训 + 6.6 域适应 + 5.1 退火 + 被放弃的二轮试点）/ 一张 RTX 5060 Laptop 8 GB，累计流过 **3.4B token** |

## 判据（先定死，再训练）

两条，都必须赢：

| 数据集 | 协议 |
|---|---|
| **WikiText-103 test** | 原始文本，非重叠 1024-token 窗口，预测 token[1..] |
| **自留文本** `data/raw/heldout_fw_nl.txt` | 24 MB fineweb-edu 分片，**整片未参与训练**，同协议 |

主指标 **BPB（bits per byte）**：
`BPB = Σ NLL(nats) / (ln2 × 原始文本字节数)` —— 与分词器无关，跨分词器唯一公平的对比；
另给各自分词器下的 PPL 作参考（**不同分词器的 PPL 不可直接比较**）。

## 结果 🏆 双集双赢（BPB + PPL 全部胜出）

最终权重 **`out/model_fp16.pt`（161.5 MiB，fp16，84,641,920 参数）** ——
tied embedding 的 `head.weight` 重复副本已删掉（加载器会自动从 `embed.weight` 补回），
复测 wikitext ce **3.2393219281232892**，与 fp32 权重逐位一致。
`out/model_final.pt` 是 fp32 训练态（322 MB，含 cfg/iter_num）。

同一协议（ctx 1024、非重叠窗口、bf16、同一段原始文本），`python eval\compare.py` 实测
（完整输出见 `data/final_compare.txt`）：

| 数据集 | 模型 | BPB | PPL | ce/tok (nats) | bytes/tok |
|---|---|---|---|---|---|
| **WikiText-103 test** | GPT-2 124M | 1.0833 | 30.58 | 3.4204 | 4.555 |
| | **ours 84.6M** | **1.0704** ✅ | **25.52** ✅ | 3.2393 | 4.366 |
| | 提升 | **+1.19%** | **+16.56%** | −0.181 | |
| **自留文本 fineweb-edu** | GPT-2 124M | 1.0352 | 27.25 | 3.3051 | 4.606 |
| | **ours 84.6M** | **1.0344** ✅ | **26.30** ✅ | 3.2696 | 4.560 |
| | 提升 | **+0.07%** | **+3.49%** | −0.036 | |

```
OVERALL: WIN BOTH
```

- **参数少 32%、体积小 35%**（84.6M / 161 MB fp16 vs 124.4M / 248 MB）。
- BPB 是跨分词器的公平指标（我们 4.366–4.560 bytes/tok，GPT-2 4.555–4.606，
  我们分词略细所以字节效率吃一点亏，BPB 仍赢）。
- PPL 是「各自分词器下」的数值，仅作直观参考。
- 生成样例：`data/final_samples.txt`（greedy + top-p 0.9，温度 0.7/0.9，见 `sample.py`）。

> ⚠️ **这个胜利有多大？先看附录「独立评测」**。三条必须摆在台面上的限制：
> 1. **WikiText-103 的 BPB 胜利含「格式红利」**：把 PTB 排版还原成自然排版本后，
>    GPT-2 的 BPB **反超我们 1.79%**（1.0595 vs 1.0785）—— 我们的 ce 对格式几乎不敏感
>    （3.2393 → 3.2381），而 GPT-2 在 PTB 排版上要吃亏 0.098 nats
>    （3.4204 → 3.3221）。也就是说官方格式上的 1.19% 领先，一部分来自「我们没有格式罚分」。
> 2. **自留文本的 BPB 只是薄胜（+0.07%）**，接近噪声级；PPL 的 +3.49% 才比较实在。
> 3. 零样本选择题上是**互有胜负**（ARC-Easy +5.6 / ARC-Challenge +2.7，但
>    LAMBADA −7.6、HellaSwag −1.0）。

### 训练曲线（`data/train.log`，val = 第 4 个 fineweb 分片固定 32768-token 窗口）

| 阶段 | 数据 | iters | 最终 val (nats) |
|---|---|---|---|
| Round 1（主训练，23.4 h） | fineweb 2.269B，lr 1.5e-3→1.5e-4 | 64,000 | 3.1335 |
| Round 2（放弃，见下） | +fineweb004/005 + 干净维基 | 到 73,800 主动停 | wiki 无收益，fineweb 退到 3.234 |
| Round 3 stage A（域适应） | PTB 风格维基 39% / 干净维基 32% / fineweb 29%，lr 4e-4 | 64,000→82,000 | 3.1517 |
| Round 3 stage B（退火） | fineweb 60% / PTB 40%，lr 1.5e-4→1.5e-5 | 82,000→94,000 | **3.0878**（最佳） |
| Round 4（补短板，**已暂停**） | fineweb 006-008 45% / 自然维基 27% / Gutenberg 小说 19% / PTB 维基 9%，lr 1.5e-4→1.5e-5 | 94,000→94,660 暂停 | val 3.16（阶段中，45% fineweb 时纯 fineweb val 必然回升） |

**Round 4 暂停原因与恢复方式**：独立评测暴露三个短板（自然排版 WikiText-103 输 1.79%、
LAMBADA 输 7.6 分、自留 fineweb 只薄胜 +0.07%），于是按短板定制了 1.1B token 的语料
`data/tok4`（含 2332 本 Gutenberg 小说，分 natural/ptb 两种风格，排除 #1342 以免污染
Pride & Prejudice 评测；LAMBADA 污染自查 `tools/check_lambada_contamination.py` 命中 0/100）。
跑到 94,660 步时 GPU 开始**热限频**：87 °C、SM 时钟 1500 / 3090 MHz、
`clocks_throttle_reasons.active = 0x20`（SW Thermal Slowdown），
吞吐从 24k 掉到 16.8k tok/s，ETA 从 12.5h 变 18h，因此手动暂停（权重在 `out4/ckpt.pt`）。
恢复只需重跑 `tools/train4.ps1`（会自动从 `out4/ckpt.pt` 续上）；跑完还要接一段
fineweb 重的收尾退火，否则自留集上那 0.07% 的薄胜会被这段维基/小说比例冲掉。

**WikiText-103 上的关键发现（值得记下）**：Round 1 结束时 wikitext ce 3.757（远输 GPT-2）。
根因不是「没喂维基数据」，而是 **WikiText-103 test 是 PTB 风格的预切分文本**
（`" , Shane Zaza , "`、`@-@` 2114 处、`@.@` 522 处、`= = = 2006 – present = = =`、
所有格 `'s` 被拆开）—— 与自然排版完全不同的分布。
用 `tools/deptb.py` 还原排版后重测：ours 1.2415→1.1967（−3.6%）、gpt2 1.0833→1.0595（−2.2%），
证明**风格与内容是两独立问题**。于是写 `tools/ptbify.py` 把维基语料批量转成 PTB 风格
（` @-@ `、clitic 拆分、标点加空格、`= = = Title = = =`），得到 605M token 的 PTB 风格语料，
stage A 仅 1000 iter 就把 wikitext ce 从 3.757 拉到 3.549（−0.21），最终到 **3.2393**。

## 模型

`train/model.py`：RMSNorm / RoPE(split-half) / GQA(10 头 : 5 kv 头) / SwiGLU /
tied embedding / SDPA(is_causal) / 分块交叉熵 / KV-cache 增量解码。

| 项 | 值 |
|---|---|
| 参数 | **84,641,920**（非 embedding 63,670,400） |
| fp16 权重 | **161 MB**（GPT-2 124M：248 MB） |
| dim / layers / heads / kv-heads | 640 / 14 / 10 / 5 |
| SwiGLU hidden | 1728 |
| vocab | 32768（tied），自训 byte-level BPE |
| 上下文 | 训练 1024（= GPT-2 的 ctx，保证同协议） |

分词器 `data/tok/tok.json` 在 300 MB fineweb-edu 样本上训练（17 s）：
4.678 bytes/tok（自留文本）/ 4.362（WikiText），与 GPT-2 的 4.54 同量级。

### ⚠️ KV-cache 的坑（「PPL 好看但生成乱码」时先查这里）

`train/model.py` 的 `Llama.generate` 一开始给**所有层共用同一个** `cache = {"k":…, "v":…}`，
每层 prefill 时写完立刻读自己那份还正确，但**增量解码那一步会把历史位置的 K/V 覆写成别的层的**
→ 每层都在读错误的 K/V。修复：cache 改成**每层一对** buffer
（`Attention.forward_cached(self, x, cos, sin, kcache, vcache, pos)`、
`Block.forward_cached(self, x, cos, sin, kcache, vcache, pos)`，
`cache = [(zeros, zeros) for _ in self.blocks]`）。
训练/评测走的是 `forward`（不经过 cache），所以**指标完全不受影响**——
这类 bug 只会在生成时暴露。修复后 cached greedy 与 no-cache greedy 逐 token 一致。

## 数据

- Round 1 训练：**FineWeb-Edu** `sample/10BT` 分片 000–002 → **2.269B token**（uint16 分片）
- 验证：分片 003（`val_003`，754M token，**整片未参与训练**）
- 留出评测：`data/raw/heldout_fw_nl.txt`（24 MB，from shard 003，**保留原始换行**）+ WikiText-103 test
- Round 3 域适应语料：fineweb 004/005（1.51B）+ 干净维基 `en_00006..00021`（819M）
  + PTB 风格维基 605M，按比例硬链接成 `data/tok3`（2.587B）与 `data/tok3b`（2.523B）

> ⚠️ **踩过的坑**：`train/prep.py` 的 `raw` 子命令把文档内换行压成了空格
> （`s = " ".join(t.replace("\r\n","\n").split("\n")).strip()`），而分词时是保留换行的
> → 旧的 `heldout_fw.txt` 与训练分布**根本不是同一段文本**（第 29 个 token 就分叉，
> 200k token 里 198k 不同），评测结果虚低。已加 `--keep-newlines`，评测统一用
> `heldout_fw_nl.txt`（与训练流仅差文档分隔符）。

## 训练配置

```
seq 1024, micro 4, accum 8  ->  32,768 token/iter
AdamW lr 1.5e-3 -> 1.5e-4 (cosine), warmup 500, wd 0.1, betas (0.9, 0.95), clip 1.0
bf16 autocast, fused AdamW, 分块交叉熵 2048
64,000 iter  =  2.097B token  =  ~0.92 epoch          # Round 1
```

Round 3 续训（同一套 `train/train.py`，靠 `--init-from` 只加载模型权重）：

```
stage A: -InitFrom out\model_round1.pt -TrainGlob data\tok3\*.bin  -MaxIters 82000 -Lr 4e-4 -MinLr 4e-5
stage B: -InitFrom out\model_stageA.pt -TrainGlob data\tok3b\*.bin -MaxIters 94000 -Lr 1.5e-4 -MinLr 1.5e-5
```

`tools/anneal.ps1` 是通用续训看门狗（从 ckpt 读 `iter_num`，自动 warmup=iter+400，
日志 `data/train3.log` / `data/watch3.log`）。

实测吞吐 **约 25k tok/s**，峰值显存 4.1 GB → 64,000 iter 约 **23 小时**。

启动（看门狗，进程死了自动从 ckpt 续训）：

```powershell
Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
  CommandLine = 'powershell -NoProfile -ExecutionPolicy Bypass -File F:\1231\gpt2-beater\tools\watch_train.ps1'
}
```

训练曲线：`data/train.log`；看门狗日志：`data/watch.log`。

## 纯 CPU 跑起来是什么体验（i9-14900HX 实测，`logs/cpu_bench.txt`）

不需要显卡。`python run_cpu.py` 就能流式生成：

```powershell
python run_cpu.py --prompt "In 1969, the Apollo 11 mission" --max-new 128
python run_cpu.py --repl            # 交互模式，回车即写
```

| 指标 | 实测值 |
|---|---|
| 内存 / 加载 | RSS **≈ 0.97 GB**（基线 0.48 GB），加载 **1.0 s** |
| 首 token（prefill 短 prompt） | **40–50 ms** |
| 持续生成（bf16 · 8 线程） | **50–62 tok/s**（≈17–20 ms/token） |
| 长 prompt 661 tok prefill | fp32 · 24 线程 **309 ms** ｜ bf16 · 8 线程 2510 ms（差 8× ） |
| 数值一致性 | CPU fp32 ce 3.2481 / bf16 3.2486（前 6144 token）≈ GPU 全量 3.2393 |

**调参结论（`bench/cpu_threads.py`，细节见 `logs/cpu_bench.txt`）**：
- **decode（逐 token、内存带宽受限）→ bf16 + 8 线程最快**（56 tok/s）；
  **prefill（一次前向、matmul 受限）→ fp32 + 24 线程最快**（661 token 只要 309 ms，
  而 bf16 要 2510 ms，这颗 CPU 上 bf16 GEMM 没有好 kernel）。
- **线程不是越多越好**：decode 用 24 线程比 8 线程慢 57% —— 小模型在 CPU 上卡的是线程同步，
  不是算力。日常聊天就用默认（bf16/8 线程），喂长文再用 `--dtype fp32 --threads 24`。
- 默认已开 `--rep-penalty 1.15 --no-repeat-ngram 4`：不加的话句子级重复很重，
  加上后明显缓解（同一 prompt 对照见下）。

### 质量体检（诚实记录）

| | 表现 |
|---|---|
| ✅ 能写 | 英文百科/议论文体连续段落；`Q: … A:` 形式能答常识（"capital of France" → Paris） |
| ⚠️ 事实 | 随后开始编数字（"population of France was 1.7 billion in 2011"） |
| ⚠️ 重复 | 默认采样下句子级重复明显；rep_penalty 1.15 + no_repeat_ngram 4 后好很多 |
| ❌ 代码 | 训练语料是 fineweb-edu + 维基，几乎无代码 → `def add(a, b): return` 输出乱码 |
| ❌ 对话 | **base LM，没做指令微调**：它是「续写器」不是「助手」，别拿它当 ChatGPT |

## 对话版（SFT）：从「续写器」到「会回话」

预训练模型是 **base LM**——`hello` 对它只是「续写的起点」，所以会跑成维基百科 / 网页模板。
而且为了打 WikiText-103，stage A/B 混了 39–40% 的 **PTB 风格**维基语料，导致生成里带
` @-@ `、`( 1763–1779 )` 这种 PTB 排版。**这两件事都能用一轮 SFT 同时解决。**

- 语料：SmolTalk（`smoltalk_all.jsonl`，messages 格式）+ 50% 自然 fineweb-edu 切片
  （后者专门用来冲掉 PTB 排版）
- 模板（词表只有 `<|endoftext|>`，所以用纯文本角色标记）：
  `<|endoftext|>User: {q}\nAssistant: {a}\n<|endoftext|>User: …`
- **只对 assistant 的 token 记 loss**（`train/model.py` 的
  `forward(idx, targets, loss_chunk, weights=None)` + `train/train.py` 读 `<shard>.mask`）
  —— 模型学的是「怎么回答」，不是「怎么提问」
- 规模：20M token / 640 iter / **16.6 分钟**，lr 1e-4→1e-5，从 `out/model_final.pt` 起
- 权重：**`out/model_chat_fp16.pt`**（161.5 MiB），入口 `python run_chat.py`

同一模板下的前后对照（完整对照见 `logs/chat_samples_before.txt` / `logs/chat_samples.txt`）：

| | `USER: hello` 的回答 |
|---|---|
| SFT 前 | `Lori` / `Send an email or text with a link to the corresponding article.` / `Categories: Social Media` / `Copyright © 2018 Internet Press, Inc.` |
| SFT 后 | `Hello, I'm sorry for any confusion. Please let me know if you have any questions.` |

已经拿到的：**PTB 排版消失**、学会了对话形式（问候 / 分点 / 编号 / 小标题）、多轮上下文能接。
没拿到的（**必须说清楚**）：**事实性仍然不可靠** ——
`What is the capital of France?` → `The capital of France is the city of Le Havre…`。
原因不是训练 bug，而是 84.6M 参数的物理上限 + 只有 16 分钟 SFT：
它能学「说话的格式」，学不来「世界知识」。想要更稳的对话，需要更长的 SFT（约 2.2 h 一档，
95M 指令 token）甚至更大的基座。

两套权重都留着，别混：
- `out/model_fp16.pt` —— **评测冠军**（BPB/PPL 双杀 GPT-2 的那份），是 base LM
- `out/model_chat_fp16.pt` —— 对话版（SFT 后，BPB 数字不再适用，别再拿它打榜）

## FP8 / FP4 的实测结论（RTX 5060 = sm_120，Blackwell）

原计划用 FP8/FP4（50 系擅长），也是张量核心的核心卖点。**实测后没有采用，依据在 `bench/`**：

1. `torch._scaled_mm`（cuBLASLt FP8 GEMM）在这张卡的 torch 2.11+cu128 上
   **对任何形状都不可用**：`CUBLAS_STATUS_NOT_SUPPORTED when calling
   cublasLtMatmulAlgoGetHeuristic`，连 4096×4096×4096 都失败（`bench/probe_fp8.py`）。
   torchao 的 float8 训练依赖它，所以同样跑不了。
2. 更关键的是**这个尺寸不是算力受限**：bf16 GEMM 实测已有 **31 TFLOP/s**
   （8192×640×1728），而整个训练步的有效算力只有 **12–13 TFLOP/s**
   （`6·params·tokens/step_time`）。也就是说 FP8 即使能用，最多也只能加速其中约
   40% 的部分；**真正的开销是非 GEMM 部分**（RMSNorm、RoPE、softmax、分块交叉熵、
   优化器）。
3. `torch.compile`（inductor）能吃掉这部分，但 Windows + torch 2.11 需要
   `triton-windows`，镜像上装不下来（pip 卡死）→ 放弃。

所以：**bf16 是当前最优解**，实测 25k tok/s 已够在一天内跑完 2.1B token。

补充 **FP4**（5060 的 FP4 算力最强）：RTX 5060 Laptop 确实是 Blackwell（sm_120），
硬件有 FP4 tensor core，但**训练侧没有可用的 FP4 路径**——torchao 的 `mxfp4`/`nvfp4`
量化器同样依赖 `torch._scaled_mm` + triton，两者在本机都不可用（上面第 1、3 条）。
另外 FP4 训练需要 block-wise scaling 与 fp32 master 权重累加，小模型上精度损失通常大于
它省下的时间——而这里本来就不是 GEMM 受限（见第 2 条）。**FP4 更适合推理（权重只有 42 MB），
不是这次「一天训完」的瓶颈所在。**

## 目录

```
gpt2-beater/
├── data/
│   ├── fw/                 fineweb-edu sample/10BT 前 4 个分片（8.2 GB parquet）
│   ├── raw/                tok_sample.txt / heldout_fw_nl.txt / wikitext103_test.txt
│   ├── tok/                tok.json + train_00{0,1,2}_*.bin + val_003_*.bin（uint16）
│   └── gpt2/               GPT-2 官方 vocab.json / merges.txt / model.safetensors
├── train/
│   ├── tok_train.py        训练 byte-level BPE（vocab 32768）
│   ├── prep.py             parquet -> 文本样本 / 原始文本 / uint16 token 分片
│   ├── prep_all.py         分片并行分词（已被 tools/prep_tokens.ps1 取代，单进程更快）
│   ├── model.py            Llama 架构 + KV cache + 分块 CE
│   └── train.py            训练循环（bf16/AdamW/cosine/续训/评测）
├── eval/
│   ├── gpt2_ref.py         自实现 GPT-2 前向（不依赖 transformers，直接读 safetensors）
│   ├── eval_bpb.py         统一 BPB/PPL 评测（--which ours|gpt2）
│   └── compare.py          跑完整对比并打印表格
├── bench/                  算力/FP8 基准（bench_fp8.py, probe_fp8.py, bench_step.py）
│   ├── cpu_test.py         纯 CPU 体验测试（加载/延迟/吞吐/ce 一致性/样例）
│   └── cpu_threads.py      CPU dtype × 线程数 调参矩阵
├── run_cpu.py              纯 CPU 流式生成入口（--repl 交互，含 rep_penalty / ngram 屏蔽）
├── run_chat.py             对话入口（SFT 权重 + User/Assistant 模板，多轮，/reset /exit）
│   └── tools/chat_test.py  固定 5 个对话 prompt 的对照测试
│   └── tools/sft_prep.py   SmolTalk jsonl -> token bin + 逐 token loss mask
├── tools/                  下载 / 分词 / 看门狗 / 域适应脚本
│   ├── ptbify.py           维基 parquet -> PTB 风格文本（@-@ / clitic / 标题 "= = = X = = ="）
│   ├── deptb.py            PTB 风格文本 -> 自然排版（反证风格与内容是两个问题）
│   ├── make_tok3.ps1       硬链接组域适应语料（PTB 39% / wiki 32% / fineweb 29%）
│   ├── make_tok3b.ps1      退火语料（fineweb 60% / PTB 40%）
│   ├── anneal.ps1          通用续训看门狗（自动读 iter_num）
│   ├── finalize.ps1        跑 compare.py + sample.py
│   └── diag_*.py           评测失真定位（prep 换行 bug / KV-cache 逐层对照）
├── sample.py               生成样例
└── out/
    ├── model_fp16.pt       ✅ 评测冠军权重（161.5 MiB / fp16，base LM）
    ├── model_chat_fp16.pt  对话版权重（SFT 16.6 分钟，配合 run_chat.py）
    ├── model_final.pt      最终权重 fp32 存档（322 MB）
    ├── model_stageA.pt     stage A 结束权重
    ├── ckpt*.pt            含优化器的训练检查点
    └── model.pt            指向最终权重的副本
```

## 复现

```powershell
# 1) 数据
pwsh -File tools\dl_fineweb.ps1                        # 4 个 parquet（8.2 GB）
python train\prep.py wiki --parquet data\wikitext103_test.parquet --out data\raw\wikitext103_test.txt
python train\prep.py raw  --parquet data\fw\003_00000.parquet --out data\raw\heldout_fw_nl.txt --mb 24 --keep-newlines
python train\prep.py sample --parquet data\fw\000_00000.parquet --out data\raw\tok_sample.txt --mb 300
python train\tok_train.py --sample data\raw\tok_sample.txt --out data\tok --vocab 32768
pwsh -File tools\prep_tokens.ps1                       # 4 个分片 -> 3.02B token

# 2) 训练（Round 1, 23 小时）——见 tools\watch_train.ps1
# 3) 域适应 + 退火（Round 3, 共 11.7 小时）
pwsh -File tools\make_tok3.ps1 -PtbCopies 2 -Fineweb 004
pwsh -File tools\anneal.ps1 -InitFrom out\model_round1.pt -TrainGlob data\tok3\*.bin -MaxIters 82000 -Lr 4e-4 -MinLr 4e-5
pwsh -File tools\make_tok3b.ps1 -PtbCopies 2
pwsh -File tools\anneal.ps1 -InitFrom out\model_stageA.pt -TrainGlob data\tok3b\*.bin -MaxIters 94000 -Lr 1.5e-4 -MinLr 1.5e-5
# 4) 评测（GPT-2 基线 + 本模型，同一协议）
python eval\compare.py          # -> data\final_compare.txt（默认用 out\model_fp16.pt）
python sample.py --ckpt out\model_fp16.pt
python run_cpu.py --repl        # 纯 CPU 交互使用（base LM，续写模式）

# 5) 对话版（可选）：SFT 数据 + 16.6 分钟微调
python tools\sft_prep.py --files "F:\1231\chat-llm\data\corpus\smoltalk_*.jsonl" --out data\sft --max-tokens 20000000
python train\train.py --out out_sft_pilot --train-glob "data\sft_pilot\*.bin" --val-glob "data\tok\val_*.bin" `
  --init-from out\model_final.pt --max-iters 94640 --warmup-iters 94020 --lr 1e-4 --min-lr 1e-5 `
  --micro-batch 4 --grad-accum 8 --eval-every 200 --loss-chunk 2048
python run_chat.py              # 对话入口（用 out\model_chat_fp16.pt）
```

## 环境事实（本机实测）

- GPU：RTX 5060 Laptop（sm_120，7.96 GB，26 SM），bf16 GEMM 31 TFLOP/s
- Python 3.10.11，torch 2.11.0+cu128；**没有** transformers/huggingface_hub
  （pip 从 aliyun 拉大包会卡死）→ GPT-2 基线改用 `eval/gpt2_ref.py` 自实现，
  只需 torch + tokenizers + safetensors
- `huggingface.co` 不可达，全部走 `hf-mirror.com`（curl.exe 下载 ~39 MB/s）
- **PS 5.1 的 Invoke-WebRequest 会把整个文件读进内存**（2 GB 文件看着一直是 0 字节）
  → 大文件统一用 `curl.exe -L --fail -o`
- 系统内存只有 15.6 GB，4 个进程并行分词会把 commit 打满**崩掉**
  （`memory allocation of 1114128 bytes failed` / numpy `_ArrayMemoryError`）
  → 单进程 + `TOKENIZERS_PARALLELISM=true` + `RAYON_NUM_THREADS=6` 达到 1.85–2.1M tok/s，
    2.8B token 约 26 分钟
- `Shards.get_batch` 支持固定窗口（`fixed_start`）→ 验证集每次评测用同样窗口，
  曲线可比

## 附录：独立评测（另一套自写评测器，如实收录）

以下是**用户独立跑的第三方评测**（脚本不在本仓库），两个模型完全同规则。
收录它是为了让「超越 GPT-2 124M」这句话的适用边界清清楚楚。

### A. 新文本域 BPB / PPL（ctx 1024，同协议）

| 语料 | GPT-2 BPB | 我方 BPB | 结果 | PPL（GPT-2 → 我方） |
|---|---|---|---|---|
| 文学：Pride & Prejudice（0.74 MB） | 1.3454 | **1.3032** | 我方赢 **3.14%** | 36.36 → 32.49 |
| 代码：Linux kernel C 源码（1.22 MB） | 3.4894 | **1.8948** | 我方赢 **45.7%** ⚠️ | 226.3 → 13.27 |
| WikiText-103（**去 PTB 的自然排版本**） | **1.0595** | 1.0785 | **GPT-2 赢 1.79%** | 27.72 → 25.48（PPL 我方仍低） |

本仓库本地复跑核对过第三行：ours natural ce **3.2381** / BPB **1.07849** / PPL 25.48（一致）。

**三条结论：**
1. **WikiText-103 的官方 BPB 胜利含「格式红利」** —— 这点必须承认。
   我们的 ce 几乎不随排版变（PTB 3.2393 → natural 3.2381，Δ0.001），
   但 GPT-2 在 PTB 排版上吃亏 0.098 nats（3.4204 → 3.3221）。
   所以「官方 WikiText-103 test 上 +1.19%」里有相当一部分是
   **我们没被格式罚分**，而不是我们语言建模更好。在排版中性的版本上，GPT-2 的 BPB 领先 1.79%。
   （PPL 那一列我方仍低，但不同分词器的 PPL 不可直接比较，只作直观参考。）
2. **跨域泛化是真的**：文学 +3.14%。这是同协议、同一份原始文本、排版中性的结果，
   是这次最干净的一次胜利。
3. **代码上 +45.7% —— 复核通过，可以当真（但仍是一份语料的结论）**。
   我按同一协议本地复跑，两个数字逐位复现：ours BPB **1.89484** / ce 2.5852 /
   PPL 13.27（tokens 621,568）；GPT-2 BPB **3.48937** / ce 5.4217 / PPL 226.3
   （tokens 545,792），同一份 `data/bench/code_kernel.txt`（1,223,455 字节，
   45388 个 tab、1297 个 `#include`）。**四项排疑**（脚本 `tools/diag_gpt2_code.py`）：
   - **不是分词器坏了**：重建的 GPT-2 BPE roundtrip 无损，`\t` = 单 token（id 197），
     `#include <linux/sched.h>\n` = 11 token，`static inline u64 calc_delta_fair(...)` = 23 token，均正常。
   - **不是个别离群窗口**：GPT-2 逐窗口 BPB mean 3.489 / median 3.473 / min 1.965 /
     max 6.024（整体性地差，只有含英文注释的窗口好）；我们 mean 2.001 / median 2.029 /
     max 2.390（同样均匀地好）。
   - **不是语料泄漏**：300 MB 训练语料样本里 `MODULE_LICENSE` 0 处、
     `#include <linux/` 0 处、`#include` 合计 19 处。
   - **不是 GPT-2 参考实现写错了**：它在 WikiText-103 test 上 ce 3.4204 / PPL 30.58，
     与 GPT-2 124M 的公开成绩一致；在自然排版 WikiText-103 上还赢我们 1.79%。
   **怎么解释**：GPT-2 的 WebText（2019）几乎不含 C 源码，它在这份语料上是**纯域外**；
   而我们吃的 FineWeb-Edu（2024）里有代码/技术网页，架构也更新（RoPE/SwiGLU/RMSNorm），
   3.4B token 的训练量是 GPT-2 的 1/12 但数据新得多。所以这是**「域拟合 + 数据代差」的胜利**，
   不代表我们的模型在代码理解上真的强 45%。同一份语料只有 1.2 MB，样本量也小。

### B. 零样本选择题 / 完形（同一套评测器，两模型同规则）

| 任务 | n | GPT-2 acc（raw / 按字节归一） | 我方 acc（raw / 按字节归一） | 结论 |
|---|---|---|---|---|
| PIQA | 1000 | 62.50% / 61.80% | 62.20% / 60.70% | 打平 |
| HellaSwag | 10042 | 28.44% / 30.01% | 27.43% / 28.61% | GPT-2 略好 |
| ARC-Easy | 2376 | 44.36% / 39.81% | **49.96% / 44.61%** | 我方 **+5.6** |
| ARC-Challenge | 1172 | 18.34% / 22.70% | **20.99% / 23.89%** | 我方 **+2.7** |
| WinoGrande | 1267 | 49.57% / 49.41% | 48.86% / 49.57% | 打平 |
| LAMBADA（贪心末词） | 5153 | **25.42%** | 17.81% | GPT-2 **+7.6** |

（raw = 选总对数似然最高的选项；按字节归一 = 选 BPB 最低的选项，跨分词器更公平）

**LAMBADA 为什么输 7.6 个点（已量化，`tools/lambada_probe.py`，n=400 子集）**：
ours acc 17.50% vs GPT-2 24.50%（与全量 17.81/25.42 一致）。失败模式**不是评测口径问题**：
`empty` 0 例、`wrong_word` 分别 82.5% / 75.5% —— 就是词猜错了。
另有两条风格事实：① 我们 34.8% 的预测带句末标点（`chains.`），GPT-2 只有 6.5%
（归一化会剥掉标点，所以不影响判分，是 FineWeb-Edu 说明文体养出的习惯）；
② 生成平均 2.83 步 vs 2.27 步（我们的分词在这类词上更碎）。
**根因猜测**：LAMBADA 是小说段落，而我们的语料是 FineWeb-Edu（教育/说明文体，
几乎没有小说）；GPT-2 的 WebText 里小说/故事的比例高得多。这跟
「文学 BPB 我们 +3.14%」并不矛盾 —— BPB 是整体分布拟合，LAMBADA 是单点贪心猜词。

**怎么读**：ARC 两项我们能赢 2.7–5.6 个点，很符合语料来源 —— 训练语料是
**FineWeb-Edu（教育/科普网页）+ 维基**，理科选择题正好在射程内；
而 LAMBADA（要读完整段再补最后一个词，考验长程记忆）我们落后 7.6 个点，
HellaSwag（常识脚本）略输，PIQA / WinoGrande 打平。
**所以正确的说法是**：在「同分布英文文本的 BPB/PPL」上追平并小幅超过 GPT-2 124M，
在教育/科学类知识上明显更好，在长程补词与部分常识题上仍不如 —— 这是一次
**同体积级、一天预算下的追平+局部超越**，不是全面碾压。

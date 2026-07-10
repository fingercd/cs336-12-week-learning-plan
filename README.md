# CS336 12 周学习执行计划（公开版）

> **学术诚信说明：** 学习者应独立完成课程核心实现。AI 助手只用于概念解释、代码审查、调试提示、实验设计检查和口试，不代写作业。

**目标：** 用 12 周、每周约 20 小时，完成一个可训练、可测试、可恢复的小型 GPT 训练栈，掌握 A1 主线与 A2 中最可迁移的系统能力；具备多卡资源时，再完成一组可复现的窄分布式实验。

**学习架构：** 前 2 周补最小 PyTorch 肌肉与训练脚手架，第 3-6 周完整闭环 A1，第 7-9 周掌握 A2 中最可迁移的 profiling、BF16、torchrun/DDP，第 10 周完成多卡 smoke，第 11 周做窄分布式实验，第 12 周重跑、复盘和口试。按“接口正确性 → 行为正确性 → 系统可解释性”三层验收推进，不按日历强行跳周。

**工具栈：** Python、PyTorch、uv、pytest、官方 CS336 assignments、torchrun/DDP、Triton、torch.profiler、NCCL、Markdown；多卡 GPU 为后期可选资源。

## 全局约束

- 时间预算：12 周，每周 20 小时；超出时先删可选项，不透支下一周。
- 适用基础：能够使用 Python，了解深度学习基本概念，希望加强 PyTorch 训练代码和系统实践。
- 主线范围：PyTorch 最小复习、A1 完整闭环、A2 profiling/BF16/torchrun/DDP，以及按资源条件执行的多卡窄实验。
- 非主线范围：A2 全量高难模块、A3/A4/A5 完整作业、leaderboard、长时间大训练、多机训练、TP/PP、FP8、FlashAttention 3。
- 环境：每个官方作业仓以其当前 `pyproject.toml`、lockfile、README 和 `AGENTS.md` 为准，用 `uv sync` 隔离环境，不复用已有 conda 环境硬凑版本。
- 算力顺序：CPU 正确性 → 单卡 GPU → 2 卡 smoke → 按可用资源扩大 GPU 数量。
- 硬件范围：本计划不要求 FP8、FlashAttention 3 或特定型号 GPU；没有多卡资源时，可完成到 2 卡或单卡 profiling。
- AI 边界：学习者先写失败版本和测试，AI 助手后审；不得让 AI 助手补 TODO、给完整作业实现、提供第三方答案或代跑核心提交。
- 推进规则：未通过本周 P0 验收时，不进入下一阶段；下一周前 6 小时用于补门禁，同时取消当周 P2。

---

## 1. 适用范围与核心取舍

这是一份面向自学者的工程实践计划。重点不是按顺序看完所有视频，而是把模型知识落实成可以测试、训练、恢复和分析的系统。

12 周约 240 小时不足以完整覆盖 A1-A5、全部 challenge 和大规模系统优化。因此，本计划优先保证 A1 的完整闭环，以及 A2 中 profiling、BF16 和 DDP 的核心能力。

推进顺序固定为：CPU 正确性 → 单卡训练与 profiling → 2 卡 DDP correctness → 按可用资源扩展到更多 GPU。每一阶段必须通过门禁，不以“程序跑起来了”代替正确性证据。

计划采用四个取舍：

1. A3/A4/A5 移出 12 周必做主线，放到结业后的第二阶段。
2. A1 安排 4 周并保留 W6 缓冲，避免“测试刚过就匆忙上系统课”。
3. A2 必做 profiling、BF16 和 DDP；Triton 或 sharding/FSDP 只选一个作为进阶扩展。
4. 多卡部分只做 correctness、strong scaling、weak scaling和资源分析，不预设固定性能倍数。

---

## 2. 学习产出结构

建议把自己的练习、官方作业和实验记录分开，避免把个人脚手架误混进课程提交：

```text
cs336-study/
  drills/
    pytorch-basics/
    tiny-lm/
  assignments/
    assignment1-basics/
    assignment2-systems/
  experiments/
    single-gpu-baseline/
    ddp-smoke/
    multi-gpu-scaling/
  notes/
    learning-contract.md
    week01.md ... week12.md
    A1-retrospective.md
    A2-retrospective.md
  reports/
    final-report.md
  README.md
```

文件职责：

- `drills/`：非作业练习，可以使用 AI 助手出题和 review。
- `assignments/`：官方仓库；严格服从仓内 `AGENTS.md` 和 honor code。
- `experiments/`：只保存配置、命令、原始日志、图表和结论，不复制大数据或 checkpoint。
- `notes/`：每日短日志和阶段复盘，记录思考过程而不只是结果。
- `reports/final-report.md`：12 周最终交付，要求从 README 可以重跑核心实验。

---

## 3. 固定周节奏

每周建议安排 5 个 4 小时学习块；无法连续 4 小时时，可以拆成两个 2 小时块。

| 类型 | 每周预算 | 规则 |
| --- | ---: | --- |
| 官方 lecture/handout/docs | 3h | 只读到足够开始实现；卡住后再定向回看 |
| 独立实现和单元测试 | 11h | 时间最多，先写最小失败测试或最小复现 |
| 训练、profiling、实验 | 4h | 每次只改一个变量，保存配置和原始数据 |
| 复盘与 AI 口试 | 2h | 1h 写复盘，1h review/口试 |

每个 4 小时学习块固定使用：

1. 10 分钟：写明今日唯一目标和预期输出。
2. 90 分钟：不看第三方实现，独立完成第一版。
3. 20 分钟：跑测试、缩小失败范围并记录假设。
4. 90 分钟：修正实现或做单变量实验。
5. 30 分钟：整理日志、提交自己的练习代码。
6. 20 分钟：用自己的话解释今天的模块；解释不清就加入复习队列。

统一验收分三层：

- L1 接口层：官方测试通过，shape、dtype、device 和边界条件清楚。
- L2 行为层：tiny batch 可过拟合，loss 下降，checkpoint resume 连续，generation 可运行。
- L3 系统层：能测量 step time、tokens/sec、显存，并解释主要瓶颈。

---

## 4. 开始前的 2 小时校准

- [ ] 阅读当前 [CS336 官方主页](https://cs336.stanford.edu/) 和官方 GitHub 作业入口，确认使用当前学期版本。
- [ ] 建立上述目录，并在 `notes/learning-contract.md` 写下 AI 红线与每周 20 小时上限。
- [ ] 在 A1、A2 仓分别先读 `README.md`、handout、`AGENTS.md` 和测试目录。
- [ ] 在每个作业仓运行 `uv sync`，再运行 `uv run pytest --collect-only -q`，保存测试清单，不急着实现。
- [ ] 记录执行环境：OS、Python、PyTorch、CUDA、GPU、驱动；不得记录密钥、账号或认证信息。

校准通过标准：能够说清 12 周不追求 A1-A5 全完成，且知道作业代码、练习和实验日志分别放在哪里。

---

## 5. 12 周总览

| 周 | 主线 | 必须产出 | 周末门禁 |
| --- | --- | --- | --- |
| W1 | PyTorch 基础肌肉 | tensor/autograd/module/optimizer/train-loop 练习 | 独立写出最小训练循环 |
| W2 | 最小 causal LM 脚手架 | one-batch overfit、checkpoint、generation、单卡 baseline | L2 闭环通过 |
| W3 | A1 tokenizer + 基础层 | tokenizer 和基础数值层测试/复盘 | 对应 L1 通过 |
| W4 | A1 attention + Transformer | attention、RoPE、block、LM forward | mask/shape/数值正确 |
| W5 | A1 optimizer + training | AdamW、schedule、batch、checkpoint、training | tiny training loss 下降 |
| W6 | A1 收尾与缓冲 | A1 主线、端到端运行、A1 复盘 | A1 L1+L2 通过 |
| W7 | A2 profiling + BF16 | 单卡 benchmark、memory/profile、精度对照 | 有稳定单卡基线 |
| W8 | A2 torchrun/DDP | DDP 测试、2 卡 correctness | 2 卡 200 step 无 hang |
| W9 | DDP 稳定化 + A2 选修 | parity/resume/debug；高难模块择一 | DDP L1+L2 通过 |
| W10 | 多卡 smoke + 系统收尾 | A2 复盘、冻结配置、多卡短运行 | W11 前置门禁全通过 |
| W11 | 多卡窄实验 | 可用 GPU 数量下的扩展数据和 2 张图 | 数据完整且可解释 |
| W12 | 复现、报告、口试 | README、最终报告、重跑日志 | 他人可按 README 重跑 |

---

## 6. 逐周执行计划

### W1：PyTorch 最小肌肉

**目标：** 让 tensor、autograd、Module、optimizer 和 train/eval loop 成为可独立写出的基本动作。

**产出路径：** `drills/pytorch-basics/`、`notes/week01.md`

- [ ] D1：完成 30 个 shape 练习，覆盖 `(B,T,C)`、head 拆分/合并、broadcast、`einsum`、contiguous、view/reshape；每题写断言。
- [ ] D2：从零写线性回归和两层 MLP，画出每个参数的梯度来源，练习 `no_grad`、`inference_mode`、grad hook 和 `gradcheck`。
- [ ] D3：写包含 Parameter、Buffer、子模块和残差连接的最小 `nn.Module`；验证 `state_dict` 保存/加载后输出一致。
- [ ] D4：手写教学版 AdamW 和 cosine warmup，在一个 tiny problem 上与 `torch.optim.AdamW` 比较更新方向和 loss 曲线。
- [ ] D5：独立写 train/eval/checkpoint/resume 闭环，并故意制造 shape、device、NaN 三种错误后定位。

**验证：**

```powershell
cd cs336-study/drills/pytorch-basics
uv run pytest -q
```

预期：练习测试全部通过；保存再加载后，同一输入输出在设定容差内一致。

**门禁：** 不看旧代码，能在 45 分钟内写出 `data -> model -> loss -> backward -> step -> eval -> checkpoint` 骨架，并解释 `train/eval/no_grad/zero_grad`。

**P2：** 实验追踪平台接入。若 W1 超时，先不做可视化平台，只保留 CSV/Markdown 日志。

### W2：最小 Causal LM 训练脚手架

**目标：** 在进入官方作业前，优先练数据、训练、调试和恢复流程；模型组件使用 PyTorch 内置模块，避免提前重复实现 A1。

**产出路径：** `drills/tiny-lm/`、`experiments/single-gpu-baseline/`、`notes/week02.md`

- [ ] D1：从一段小文本构造 `(B,T)` input 和 next-token labels；为 label shift 写测试。
- [ ] D2：用 `nn.Embedding`、PyTorch 内置 attention/Transformer 组件和 `nn.Linear` 拼出最小 causal LM；所有接口写 shape 断言，不手写 RoPE、attention kernel 或 optimizer。
- [ ] D3：在单个 batch 上训练到明显过拟合，记录初始 loss、最低 loss、步数和 seed。
- [ ] D4：实现 save/resume 和最小 generation；验证恢复训练后的 step、optimizer state 和 loss 连续。
- [ ] D5：记录单卡 `step_time`、`tokens/sec`、`max_memory_allocated`；形成 baseline README。

**验证：**

```powershell
cd cs336-study/drills/tiny-lm
uv run pytest -q
uv run python train.py --config configs/overfit.yaml
uv run python generate.py --config configs/overfit.yaml
```

预期：测试通过；one-batch loss 显著下降；恢复后继续下降；生成结果非空且可由固定 seed 复现。

**门禁：** L2 全部通过。若未通过，W3 前 6 小时只查 label shift、causal mask、LR、dtype、checkpoint state，不开始 BPE。

### W3：A1 Tokenizer 与基础数值层

**目标：** 熟悉官方接口、tests 和自学边界，完成 tokenizer 及低耦合基础模块。

**产出路径：** `assignments/assignment1-basics/`、`notes/A1-task-map.md`、`notes/week03.md`

- [ ] D1：阅读 A1 handout、tests/adapters、仓内 AI 规则；画出 21 项实现的依赖图。
- [ ] D2-D3：独立完成 BPE training、encode/decode、special token 相关主线；先用极小语料验证，再跑官方测试。
- [ ] D4：完成 linear、embedding、RMSNorm、SiLU/SwiGLU、softmax 等基础模块。
- [ ] D5：补空文本、Unicode、special token、iterable/chunk boundary 自测，并记录最难的两个 bug。

**验证：**

```powershell
cd cs336-study/assignments/assignment1-basics
uv run pytest --collect-only -q
uv run pytest -q tests/test_tokenizer.py
uv run pytest -q
```

预期：tokenizer 与本周基础层相关测试通过；其余未实现项可以失败，但失败清单必须与任务地图一致。

**门禁：** 能不用代码逐行解释 BPE merge、special token 处理和数值稳定 softmax；本周相关 L1 通过。

### W4：A1 Attention、RoPE 与 Transformer Forward

**目标：** 把 attention 数据流从公式落实到 shape、mask 和数值行为。

**产出路径：** `assignments/assignment1-basics/`、`notes/week04.md`

- [ ] D1：手画 `tokens -> embedding -> Q/K/V -> heads -> attention -> merge -> residual` 的 shape map。
- [ ] D2：完成 scaled dot-product attention，用长度 3/4 的 toy sequence 检查未来 token 不泄漏。
- [ ] D3：完成 multi-head self-attention 与 RoPE，测试 head split/merge、position 和 context 边界。
- [ ] D4：完成 Transformer block 和 LM forward，验证 logits shape、dtype、device。
- [ ] D5：用 PyTorch reference 或官方 fixture 做数值对齐，记录容差与差异来源。

**验证：**

```powershell
cd cs336-study/assignments/assignment1-basics
uv run pytest -q -k "attention or rope or transformer"
```

预期：对应测试通过；causal mask 自测证明改变未来 token 不影响当前位置输出。

**门禁：** 能从空白纸写出 attention 公式、Q/K/V shape 和 mask 广播方向；本周 L1 通过。

### W5：A1 Optimizer、Training 与 Checkpoint

**目标：** 把模型模块串成真正可训练、可恢复、可生成的系统。

**产出路径：** `assignments/assignment1-basics/`、`experiments/A1-end2end/`、`notes/week05.md`

- [ ] D1：完成 cross-entropy、gradient clipping，验证极端 logits 下的数值行为。
- [ ] D2：完成 AdamW 和 cosine schedule，用 tiny parameter 对比每一步更新。
- [ ] D3：完成 batch sampling、train/eval loop 和固定 seed 的 smoke run。
- [ ] D4：完成 checkpoint save/load/resume，检查 model、optimizer、step、config 和 RNG 状态。
- [ ] D5：跑 100-1000 step 小训练，保存 loss 表、generation 样例和运行命令。

**验证：**

```powershell
cd cs336-study/assignments/assignment1-basics
uv run pytest -q -k "cross_entropy or gradient_clipping or adamw or lr or checkpoint or data"
uv run pytest -q
```

预期：A1 官方测试通过率接近完整；端到端小训练 loss 下降且 checkpoint roundtrip 正常。

**门禁：** A1 不能只有“pytest 绿”；必须有 one-batch overfit、短训练下降、resume 连续和 generation 四项行为证据。

### W6：A1 收尾、缓冲与复盘

**目标：** 消化 A1，而不是马上冲向 A2。

**产出路径：** `notes/A1-retrospective.md`、`experiments/A1-end2end/README.md`

- [ ] D1：跑完整官方测试，将失败分为实现错误、环境错误、理解缺口三类。
- [ ] D2：补影响端到端行为的失败项；不做 challenge 和性能优化。
- [ ] D3：从新 checkpoint 重跑一次短训练、resume 和 generation，确认命令可复现。
- [ ] D4：写 A1 复盘：5 个最难 bug、3 个设计选择、2 个仍不确定的问题、1 个重写时会改变的决定。
- [ ] D5：让 AI 助手只基于已完成的代码和复盘口试 tokenizer、RoPE、attention、AdamW、checkpoint。

**验证：**

```powershell
cd cs336-study/assignments/assignment1-basics
uv run pytest -q
```

预期：A1 主线测试通过；若存在非主线失败，需在复盘中逐项说明范围和原因。

**门禁：** A1 L1+L2 通过后才进入 A2。若仍未通过，W7 只保留 6 小时 profiling 入门，其余时间继续收尾；取消 W8 的 P2。

### W7：A2 Profiling、Memory 与 BF16

**目标：** 从“模型能跑”推进到“知道时间和显存花在哪里”。

**产出路径：** `assignments/assignment2-systems/`、`experiments/single-gpu-baseline/`、`notes/A2-task-map.md`

- [ ] D1：阅读 A2 handout、tests、AI 规则；标出 attention、DDP、FSDP、sharded optimizer 四条依赖线。
- [ ] D2：建立稳定 benchmark：warmup、固定步数、同步计时、seed、shape、dtype、GPU 型号全记录。
- [ ] D3：记录 eager baseline 的 step time、tokens/sec、allocated/reserved/peak memory。
- [ ] D4：用 `torch.profiler` 获取 CPU/CUDA timeline，区分 data、forward、backward、optimizer、sync。
- [ ] D5：完成 FP32/BF16 短对照并写一页瓶颈判断；记录 loss、time、memory，不假设 BF16 一定获得固定倍数提升。

**验证：**

```powershell
cd cs336-study/assignments/assignment2-systems
uv run pytest --collect-only -q
```

预期：有可重复的单卡 baseline；同配置多次测量差异可解释；报告中不把首轮编译或 warmup 当稳态吞吐。

**门禁：** 没有单卡 baseline 不进入多卡；至少能说出当前是 compute、memory、Python、data 还是同步主导。

### W8：A2 torchrun 与 DDP

**目标：** 掌握 process/rank/device、collective、梯度同步和分布式训练的正确性。

**产出路径：** `assignments/assignment2-systems/`、`experiments/ddp-smoke/`、`notes/ddp-debug-checklist.md`、`notes/week08.md`

- [ ] D1：画出 torchrun 启动、rank/LOCAL_RANK、process group、broadcast/all-reduce 的生命周期。
- [ ] D2：完成官方 DDP 单元测试涉及的主线，先在 CPU/单卡最小条件下验证状态和梯度。
- [ ] D3：完成 2 GPU 最小训练 smoke，检查每个进程只绑定一个 GPU。
- [ ] D4：检查 sampler、global batch、seed、loss reduction、rank0 logging/checkpoint，做单卡/2 卡 loss parity。
- [ ] D5：完成 200 step 稳定运行和一次 resume，写 DDP debug checklist。

**验证：**

```powershell
cd cs336-study/assignments/assignment2-systems
uv run pytest -q tests/test_ddp.py
```

预期：官方 DDP 相关测试通过；2 GPU 连续 200 step 无 hang；只有 rank0 写日志/checkpoint；固定 global batch 时 loss 差异可解释。

**门禁：** 2 卡 correctness、checkpoint 和 resume 通过。不要以“GPU 都在忙”代替 correctness 证据。

### W9：DDP 稳定化与 A2 高难模块择一

**目标：** 让 DDP 从“跑通一次”变成可调试、可复现；只有主线提前完成时，再选一个高难模块深入。

**产出路径：** `experiments/ddp-smoke/`、`notes/week09.md`；选修产出放 `experiments/A2-elective/`

- [ ] D1：重跑单卡/2 卡 parity，固定 global batch、seed 和数据顺序，解释剩余差异。
- [ ] D2：故意制造一次 collective 不一致、rank/device 错配或重复写日志，在安全短任务中记录定位流程。
- [ ] D3：对比 gradient accumulation 同步与 `no_sync()` 路径，确认 effective global batch。
- [ ] D4-D5：若前三天门禁全部通过，只选一个分支：A 为 Triton attention correctness/profile；B 为 sharded optimizer/FSDP correctness。默认选 B；不得两条同时做。

**验证：**

```powershell
cd cs336-study/assignments/assignment2-systems
uv run pytest -q tests/test_ddp.py
```

2 卡训练在学习者自己的训练栈目录运行：

```bash
uv run torchrun --standalone --nproc-per-node=2 train.py --config configs/ddp-smoke.yaml
```

选修 A 验证：

```powershell
uv run pytest -q tests/test_attention.py
```

选修 B 验证：

```powershell
uv run pytest -q tests/test_sharded_optimizer.py
uv run pytest -q tests/test_fsdp.py
```

**门禁：** DDP L1+L2 必须通过；选修不作为进入 W10 的门禁，未完成时记录缺口并后移。

### W10：多卡 Smoke、系统收尾与实验冻结

**目标：** 在不追性能的前提下，把已稳定的 DDP 路径扩到可用的 GPU 数量，并冻结下一周实验条件。

**产出路径：** `notes/A2-retrospective.md`、`experiments/multi-gpu-scaling/configs/`、`reports/multi-gpu-experiment-brief.md`

- [ ] D1：记录执行环境的 topology、driver、CUDA、PyTorch、NCCL，完成 2/4 GPU 50-100 step smoke。
- [ ] D2：如果资源允许，完成 8 GPU 50-100 step smoke；只验证进程、数据、collective、日志和 checkpoint 路径。
- [ ] D3：对多卡失败做最小化；有 hang 时回到更少 GPU，不同时调 batch、model 和 NCCL 参数。
- [ ] D4：冻结 W11 的 model、dataset slice、seq length、global batch、steps、precision、seed 和日志字段。
- [ ] D5：写 A2 复盘和多卡实验 brief，列出停止条件：OOM、NaN、hang、无数据进展时何时回退。

**验证：**

```powershell
cd cs336-study/assignments/assignment2-systems
uv run pytest -q tests/test_ddp.py
```

**多卡扩展前置门禁：**

- [ ] 单卡 BF16 稳定 200 step。
- [ ] 单卡 profile baseline 完整。
- [ ] 2 卡 DDP 稳定 200 step 且 loss parity 可解释。
- [ ] rank0 日志/checkpoint 和 resume 正常。
- [ ] 至少在当前可用的最大 GPU 数量下完成 50-100 step smoke。
- [ ] W11 配置已冻结，不在多卡阶段同时改模型结构。

任一项不通过：W11 降级为单卡或更少 GPU 的调试周，不强行扩大规模。

### W11：多卡窄分布式实验

**目标：** 不是追最高吞吐，而是得到一组可复现、可解释的多卡数据。

**产出路径：** `experiments/multi-gpu-scaling/`

- [ ] D1：记录 `nvidia-smi`、topology、driver、CUDA、PyTorch、NCCL；完成 1 GPU BF16 基线。
- [ ] D2：完成 2 GPU 和 4 GPU smoke；确认日志、loss、global batch 与前置实验一致。
- [ ] D3：在当前可用的最大 GPU 数量下完成 200-500 step 稳定性 run；有 hang/OOM 时只改一个变量并保留失败记录。
- [ ] D4：使用可用 GPU 数量完成 fixed-global-batch strong scaling 与 fixed-per-GPU-batch weak scaling。
- [ ] D5：整理图表和 profile，解释效率损失来自 batch、communication、kernel、data、memory 还是同步点。

**P0 实验矩阵：**

| 实验 | GPU | precision | batch 规则 | 必记指标 |
| --- | ---: | --- | --- | --- |
| correctness baseline | 1 | BF16 | frozen | loss、step time、memory |
| DDP parity | 2（如可用） | BF16 | fixed global batch | loss、tokens/sec、sync time |
| strong scaling | 1/2/4/8（按可用资源） | BF16 | fixed global batch | throughput、p50/p95、efficiency |
| weak scaling | 1/2/4/8（按可用资源） | BF16 | fixed per-GPU batch | throughput、memory、loss |

**固定指标：** `train_loss`、`tokens/sec`、`step_time_p50/p95`、`max_memory_allocated/reserved`、dataloader time、forward/backward/optimizer time、all-reduce/sync time、GPU utilization、NCCL warning/error count。

**验证：** 每个 run 目录必须包含 `config`、完整命令、原始日志、环境摘要和 5 句以内结论；最终至少生成 DDP speedup 图和 memory/throughput 对照图。

**P1：** BF16/FP32 对照、gradient accumulation、bucket/no_sync。只有 P0 数据完整才做。

**P2：** torch.compile、activation checkpointing、FSDP 性能对照。没有时间直接移到第二阶段。

### W12：复现、最终报告与口试

**目标：** 证明这些能力已经属于你，而不只是曾经把代码跑绿。

**产出路径：** `README.md`、`reports/final-report.md`、`notes/week12.md`

- [ ] D1：清理运行入口、配置和 README；删除文档中的无效命令，但不改动官方作业历史。
- [ ] D2：从干净环境重跑 tiny LM、A1 关键测试、2 GPU DDP smoke 中各一条核心路径。
- [ ] D3：整理 A1/A2/多卡图表，写出成功、失败、未完成范围和原因。
- [ ] D4：完成最终报告，用自己的话解释 tokenizer、attention、optimizer、checkpoint、profiling、DDP、FSDP。
- [ ] D5：进行 60 分钟闭卷口试；把答不清的问题转成下一阶段学习清单。

**最终验证：**

- [ ] 新环境按 README 能完成依赖安装和测试收集。
- [ ] A1 主线测试与端到端行为证据存在。
- [ ] A2 至少有 profiling、BF16、DDP 的行为证据；Triton 或 sharding/FSDP 有一项选修结果或明确缺口说明。
- [ ] 多卡实验有当前可用 GPU 数量下的原始数据、配置和两张图；只有单卡资源时，提交单卡 profile 与限制说明。
- [ ] 最终报告明确区分“学习者实现的”“官方提供的”“AI 助手只帮助审查的”。

---

## 7. A1 主线清单

以当前官方 `tests/adapters.py` 为最终准绳；下表用于追踪，不替代 handout。

| 模块 | 项目 | 计划周 |
| --- | --- | --- |
| Tokenizer | `run_train_bpe`、`get_tokenizer` | W3 |
| 基础层 | `run_linear`、`run_embedding`、`run_rmsnorm`、`run_silu`、`run_swiglu`、`run_softmax` | W3 |
| Attention | `run_rope`、`run_scaled_dot_product_attention`、`run_multihead_self_attention`、`run_multihead_self_attention_with_rope` | W4 |
| Transformer | `run_transformer_block`、`run_transformer_lm` | W4 |
| Training | `run_cross_entropy`、`run_gradient_clipping`、`get_adamw_cls`、`run_get_lr_cosine_schedule`、`run_get_batch` | W5 |
| Checkpoint | `run_save_checkpoint`、`run_load_checkpoint` | W5 |

A1 行为验收：

- [ ] tokenizer 覆盖空文本、Unicode、special token、iterable/chunk boundary。
- [ ] causal mask 不泄漏未来 token，RoPE/context 边界有自测。
- [ ] tiny batch 可过拟合，短训练 loss 下降。
- [ ] checkpoint resume 后 step、optimizer state 和 loss 连续。
- [ ] 固定 prompt 和 seed 可生成非空样例。

---

## 8. A2 优先级

| 层级 | 内容 | 处理方式 |
| --- | --- | --- |
| P0 | 单卡 benchmark/profile/memory | W7 必做 |
| P0 | FP32/BF16 correctness、time 和 memory 对照 | W7 必做 |
| P0 | DDP correctness、2 GPU smoke、rank/logging/checkpoint/resume | W8-W9 必做 |
| P0 | 多卡 smoke 与 strong/weak scaling | W10-W11 前置门禁通过后完成 |
| P1 | Triton attention 或 sharded optimizer/FSDP 二选一 | W9 进度领先时做 |
| P2 | 第二个高难分支、bucket tuning、compile、activation checkpointing | 第二阶段 |

这里的优先级是自学时间治理，不是官方作业分类，也不能替代正式课程要求。

---

## 9. 落后时的降级规则

| 检查点 | 触发条件 | 立即动作 |
| --- | --- | --- |
| W2 末 | tiny LM 不能 overfit 或 resume | W3 前 6h 修 L2；W3 只做 tokenizer，不做全部基础层 |
| W4 末 | attention/mask/RoPE 仍不稳定 | W5 前 6h 补数值测试；W5 先做训练闭环，不做长训练 |
| W6 末 | A1 主线未闭环 | W7 仅保留 6h profile；其余补 A1，取消 W8 P2 |
| W8 末 | 2 GPU 有 hang 或 loss 不一致 | W9 全周修 DDP，不开始高难选修 |
| W9 末 | DDP 主线稳定但选修未完成 | 记录缺口，按时进入多卡 smoke |
| W10 末 | 多卡前置门禁不全 | W11 改成单卡或更少 GPU 的稳定性周，不强行扩大规模 |
| W11 末 | 数据不完整 | W12 先补 P0 图表，减少报告篇幅，不做 P1/P2 |

任何时候出现以下信号，都回退一层：

- shape/device/dtype 错误反复出现：回到 toy tensor test。
- loss 不下降：回到 one-batch overfit。
- checkpoint 不连续：回到单卡固定 seed roundtrip。
- DDP hang：回到 2 卡短任务和一致 collective 路径。
- 多卡效率低：先测量，不凭经验同时改多个参数。

---

## 10. AI 助手使用协议

允许：

- 解释公式、API、错误信息和 profiler 时间线。
- 根据学习者的实现提出定位问题和最小验证实验。
- review diff，指出 correctness、shape、dtype、device、数值稳定和分布式风险。
- 对学习复盘做口试，追问没有解释清楚的地方。

不允许：

- 直接写作业函数、补 TODO、给完整训练循环或 Triton/DDP/FSDP 解法。
- 搜索或指向第三方作业答案。
- 在你没有先实现和最小化 bug 前，直接给最终修复代码。

推荐提问模板：

```text
我正在做 CS336 的 [模块]。请不要给完整解法。
我已经写了：[思路和当前实现范围]
最小复现：[命令、输入、错误或数值差异]
我已经验证：[排除项]
请先指出 3 个最可能假设；每个假设只给一个最小验证实验，等我反馈后再继续。
```

---

## 11. 每日记录模板

```markdown
# YYYY-MM-DD CS336 Log

## 今日唯一目标
- 

## 开始前假设
- 输入/输出 shape：
- dtype/device：
- 关键边界：
- 预期测试：

## 实现与测试
- 我先写了：
- 运行命令：
- 当前结果：

## Bug 复盘
- 现象：
- 最小复现：
- 根因：
- 防回归测试：

## 实验记录
| config | steps | loss | tokens/sec | peak memory | notes |
| --- | ---: | ---: | ---: | ---: | --- |

## AI 助手使用记录
- 我先独立做了：
- AI 助手只帮助了：

## 明日最小下一步
- 
```

---

## 12. 12 周之后的第二阶段

完成本计划后，再按兴趣选一条 6-8 周支线，不要三条同时开：

1. Scaling 路线：A3、IsoFLOPs、小规模 sweep、Chinchilla 分析。
2. Data 路线：A4、filter/dedup/tokenization throughput、raw vs cleaned A/B。
3. Alignment 路线：A5、SFT、preference optimization、评估与安全。

若目标是 LLM training systems 工程，优先顺序建议为：A3 → A4 → A5；若目标转向 post-training，再把 A5 提前。

---

## 13. 最终完成定义

12 周结束时，满足以下条件即可认为本阶段成功，不需要用“做完 CS336 全部内容”作为标准：

- 你能从空文件写出最小 PyTorch 训练循环并定位常见训练故障。
- 你独立完成 A1 主线，并有端到端训练、恢复和生成证据。
- 你理解并实践 A2 的 profiling、BF16 和 DDP 核心路径，并完成 Triton 或 sharding/FSDP 中至少一个选修切片。
- 学习者能在可用 GPU 数量下设计并执行控制变量实验，解释吞吐、显存和通信数据。
- 你有一套可复现的 README、实验记录、阶段复盘和失败案例库。
- 你能在不看代码的情况下，用自己的话解释系统为何正确、为何快或慢、下一步应验证什么。

这份计划刻意选择“把 A1+A2 学深并做出系统证据”，而不是“12 周浏览 A1-A5”。即使没有多卡资源，也可以完成到单卡 profiling 和分布式概念验证。

---

## 14. 参考资料

- [CS336 官方主页](https://cs336.stanford.edu/)
- [Stanford CS336 GitHub organization](https://github.com/stanford-cs336)
- [PyTorch 官方教程](https://docs.pytorch.org/tutorials/)
- [PyTorch DistributedDataParallel 文档](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html)

课程版本和作业接口以执行当日的官方主页、仓库 README、handout、tests、changelog 和 `AGENTS.md` 为准。

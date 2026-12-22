# 10｜ReTool：真实执行与工具决策

<!-- NAV:TOP:BEGIN -->
[← 上一章：09 Search-R1：学习检索与观察 mask](../09-search-r1/TUTORIAL.md) · [全书目录](../docs/CHAPTERS.md) · [本篇目录](../docs/families/02-tools-multimodal.md) · [下一章：11 ALFWorld：有状态环境中的策略学习 →](../11-alfworld/TUTORIAL.md)
<!-- NAV:TOP:END -->

[学习路线](../docs/LEARNING_PATH.md) · [GRPO 基础](../03-grpo/TUTORIAL.md) · [Search-R1 的 mask 与轨迹字段](../09-search-r1/TUTORIAL.md) · [运行入口](README.md)

**本章默认教学后端：verl（`verl.yaml`）。** 建议先单独验证 Python 执行工具，再运行完整训练链路。

**本章学习任务：** 彻底理解 ReTool（*Reinforcement Learning for Strategic Tool Use in LLMs*，[ReTool 原论文](https://arxiv.org/abs/2504.11536)）如何让语言模型在“自然语言推理 ↔ 真实 Python 执行 ↔ 读取返回观察”之间学会**策略性工具使用**；分清控制器、执行器与训练器的三层责任边界；掌握即使工具输出与最终答案字面完全相同，训练归属与 `mask` 也截然不同的工程铁律。

---

面对需要多步精确计算的数学难题，语言模型可以硬靠心算推导，也可以写一小段 Python 程序交给外部解释器真实运行，读回结果后再继续推理。ReTool 研究的正是这种**自然语言推理与真实代码执行交织**的强化学习过程。

工具必须**真正运行**——如果只是让模型自己“脑补”一段模拟输出当事实，它就永远无法借助外部确定性计算突破自身的算术瓶颈。

![模型思考、写代码、工具执行返回结果，再继续生成最终答案](../docs/assets/algorithms/retool.png)

沿着图中的一次调用追踪：模型生成代码，受限数值 Python 沙箱真实运行并返回结果，模型再决定如何利用这个结果（或根据报错修改代码）。本章复用第 03 章的 GRPO 组内优势与第 09 章的观察掩码（`mask = 0`）更新模型生成动作。

---

## 1. 为什么“会写代码”还不等于“会用工具”？

传统的代码微调（Code SFT）只教模型“看到题目写一段程序”；而 ReTool 强调的是 **Strategic Tool Use（策略性工具使用）**，它要求模型同时学会四层决策：
1. **时机决策**：这道题该直接心算，还是值得调用 Python？
2. **建模决策**：如何把自然语言题意准确翻译成可执行程序？
3. **消费决策**：拿到执行结果后，如何结合推理写出最终答案？
4. **纠错决策**：程序报错（`ToolError`）后，如何读懂错误信息并在下一轮修正？

看一个极直观的例子：题目要求计算 `97 × 103`。
* 若模型直接看出 `(100 - 3)(100 + 3) = 9991`，零次工具调用既快又准；
* 若换成 15 步组合计数或大整数求和，调 Python 能大幅降低算术幻觉；
* 但**执行器只忠实按程序做事**：如果模型把题意里的乘法写成了加法，Python 解释器会极其精确地算出一个**错误问题的正确结果**。因此，**工具运行成功绝不等于整体解题成功**。

---

## 2. 架构对比：基础 GRPO vs Search-R1 vs ReTool

本章复用 [Search-R1](../09-search-r1/TUTORIAL.md) 的最小轨迹字段账本（`source / raw_tokens / train_mask / old_logp / tool_return / end_reason`），区别在于外部环境从 BM25 文本检索换成了受限数值 Python 解释器：

| 机制维度 | 基础 GRPO（第 03 章） | Search-R1（第 09 章） | ReTool（本章） |
| :--- | :--- | :--- | :--- |
| **外部环境反馈** | 仅终局答案校验器 | 本地 BM25 文本检索器 | **真实执行的受限数值 Python 沙箱** |
| **轨迹交织形态** | 单段连续文本 | 查询 ↔ 检索文档交替 | **代码 ↔ 执行输出 / 报错交替** |
| **错误自修复机制** | 无中间反馈 | 格式不合法返回 `ToolError` | 语法错误、超限或运行时异常返回 `ToolError`，下轮可重写 |
| **训练 Mask** | 全部生成 Token = `1` | 模型查询/答案 = `1`，文档 = `0` | **模型代码/推理/答案 = `1`，执行输出与模板 = `0`** |
| **终局奖励信号** | 最终答案对错 | 最终答案对错 | **仍是最终答案对错**（调用 Python 本身不直接加分） |
| **典型新增风险** | 纯心算算术错误 | 语料缺失、多余查询 | **代码算对但答案抄错；盲目刷工具无收益** |

---

## 3. 一次真实交互：相同字符串，不同归属

阅读多轮工具轨迹时，务必同时记录两件事：**字符串是什么**，以及**它是由谁产生的**。哪怕工具返回值与最终答案字面完全一样，它们在训练上也拥有截然不同的归属。

### 3.1 正常单轮执行示例
假设题目要求计算 $`1 + 2 + \cdots + 100`$：

```text
[Prompt, mask=0]      请计算 1 + 2 + ... + 100 的值。
[Model Turn 1, mask=1] <python>print(sum(range(1, 101)))</python>
[Tool Obs 1, mask=0]   <observation>5050</observation>
[Model Turn 2, mask=1] <answer>5050</answer>
```

请盯住轨迹里出现的两个 `5050`：
* **第一个 `5050`**（`Tool Obs 1`）：由 Python 沙箱计算返回，属于外部观察（`mask = 0`），只作为后续推理的条件上下文，**不进入策略损失**；
* **第二个 `5050`**（`Model Turn 2`）：由模型读取观察后亲自生成，属于模型动作（`mask = 1`），**直接参与策略梯度更新**。

### 3.2 报错后的多轮自我修正示例
如果模型第一轮写出了沙箱不支持的语法或拼写错误（例如忘记加 `print` 或引用了不允许的模块），`python_tool` 会返回 `ToolError: ...` 作为观察，模型在下一轮读到错误提示后可以重写代码再提交，直到输出 `<answer>` 或触及 `max_turns` / `max_context_tokens` 上限。

---

## 4. 关键公式、不可微执行器与信用分配边界

将一条完整的多轮交互轨迹写作 $`\tau = (y_1, o_1, y_2, o_2, \ldots, y_K)`$，其中 $`y_k`$ 是模型生成的推理、代码与最终答案段，$`o_k`$ 是 Python 执行器返回的计算结果或 `ToolError`。

与第 09 章的 BM25 检索器完全同理：**Python 执行器是离散、不可微的固定外部环境，策略梯度不需要对 `print` 或算术过程求导**。模型通过调整生成代码与最终答案的条件概率分布，间接改变整条轨迹获得高终局奖励的期望。

本地对同一道题采样 $`G`$ 条完整轨迹，按最终答案是否正确打分 $`R_i`$，在同题组内计算相对优势：

```math
A_i = \frac{R_i - \bar R}{\sigma + 10^{-4}}
```

再将优势广播到每条轨迹的**模型生成位置**（$`m_{i,t} = 1`$ 覆盖模型的代码、推理与回答；$`m_{i,t} = 0`$ 覆盖题目、工具执行输出与包装模板），代入 GRPO 序列平均裁剪损失：

```math
L_{ReTool}(\theta) = -\frac{1}{B}\sum_{i=1}^{B} \frac{1}{\sum_t m_{i,t}} \sum_{t} m_{i,t} \min\left(r_{i,t} A_i,\; \mathrm{clip}(r_{i,t}, 1-\epsilon_l, 1+\epsilon_h) A_i\right)
```

其中 $`r_{i,t} = \exp(\ell_{i,t} - \ell_{i,t}^{old})`$ 是当前策略相对采样旧策略在精确历史前缀 $`h_{i,t}`$ 下的概率比。

> [!NOTE]
> **终局广播的信用分配局限：**  
> 如果某条失败轨迹里，模型写出了 100% 正确的 Python 代码并算出了正确答案，只是最后一步粗心把数字抄错了，整条轨迹仍只拿到 $`R_i = 0`$ 与负优势 $`A_i \lt 0`$——标准 ReTool 不会自动把负信用精准归因到抄错的最后一行。更细粒度的轮次与字段级归因，会在后续的 [15 AgentOPSD](../15-agentopsd/TUTORIAL.md) 与 [17 Harness-RL](../17-harness-rl/TUTORIAL.md) 中系统展开。

---

## 5. 全链路手算：三类对照轨迹与局部 Token 更新

### 场景一：一组 4 条典型轨迹的组内优势手算
针对同一道求和题（答案 `5050`），假设当前策略采样出 4 条风格迥异的轨迹：

| 轨迹编号 | 轨迹行为 | 工具是否报错 | 终局奖励 $`R_i`$ | 组优势 $`A_i`$ | 算法传递的学习信号 |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **0** | 写 `sum(range(1, 101))` 得 `5050`，答 `5050` | 无报错 | **`1.0`** | **`+1.0`** | 正向鼓励“有效调工具并正确使用结果” |
| **1** | 未调工具，用等差数列公式心算答 `5050` | 未调用 | **`1.0`** | **`+1.0`** | 同样正向鼓励！不强迫在简单题上硬刷工具 |
| **2** | 写代码算出 `5050`，但最终手滑抄成 `5005` | 无报错 | **`0.0`** | **`-1.0`** | **工具没报错也拿负优势**，终局答案是唯一裁判 |
| **3** | 写了不支持的 `import numpy`，修正失败 | `ToolError` | **`0.0`** | **`-1.0`** | 抑制无效语法与失败恢复路径 |

验算：组均值 $`\bar R = (1 + 1 + 0 + 0)/4 = 0.5`$，总体标准差 $`\sigma = 0.5`$，标准化优势 $`A_i = (R_i - 0.5)/(0.5 + 10^{-4}) \approx [+1.0, +1.0, -1.0, -1.0]`$。

### 场景二：单个代码 Token vs 观察 Token 的更新追踪
继续追踪**轨迹 0**（$`A_0 \approx +1.0`$，裁剪区间 `[0.8, 1.2]`）：
* **模型生成的代码 Token（如 `sum`，`mask = 1`）**：设采样旧概率 $`p^{old} = 0.10`$，当前策略概率 $`p = 0.11`$，比率 $`r = 0.11 / 0.10 = 1.10 \in [0.8, 1.2]`$（未裁剪），代理收益为 $`+1.10`$，梯度方向继续推高该代码 Token 的生成概率；
* **工具返回的观察 Token（`5050`，`mask = 0`）**：虽然它直接帮模型答对了题，但在损失公式中乘以了 `0`，**对当前位置不产生直接监督梯度**。

### 场景三：如果把工具返回结果也误设为 `mask = 1` 会怎样？
会同时触发两重灾难：
1. **目标错位**：模型会被强行训练去“背诵并预测 Python 沙箱打印出的标准输出”，把策略优化变成模仿外部计算器；
2. **重要性比率失据**：工具返回文本不是由行为策略 $`\pi_{old}`$ 采样出来的，强行将其纳入 `mask = 1` 会让 $`r_{i,t} = \pi_\theta / \pi_{old}`$ 失去采样分布的数学依据。

---

## 6. 顺着真实代码读一遍（三层责任边界）

读 ReTool 代码时，把系统清晰拆成**控制器、执行器、训练器**三层，排查问题时绝不会混在一起：

| 层次 | 文件 / 函数 | 核心职责 |
| :--- | :--- | :--- |
| **控制器** | [src/agentic_rl/rollout.py](../src/agentic_rl/rollout.py) · `agent_rollout` | 解析 `<python>` 与 `<answer>`、调用执行器、追加原始 Token 与 `mask`、控制轮数与上下文上限 |
| **执行器** | [src/agentic_rl/environments.py](../src/agentic_rl/environments.py) · `python_tool` | AST 语法白名单检查，在隔离临时目录与受限子进程中真实执行数值 Python |
| **训练器** | [src/agentic_rl/verl_backend/algorithms.py](../src/agentic_rl/verl_backend/algorithms.py) | 收集多轮轨迹组、计算组内优势、打包 `response_mask` 与 `old_log_probs` 送入 actor 更新 |

### 核心代码片段 1：控制器的 ReTool 交互循环（[rollout.py](../src/agentic_rl/rollout.py)）
```python
out = policy.generate(ids, config["max_new_tokens"], greedy=greedy)
text = policy.tokenizer.decode(out, skip_special_tokens=True)
ids.extend(out)
mask.extend([1.0] * len(out))                      # 模型推理与代码：mask = 1

if extract_tag(text, "answer") is not None:
    done, stop_reason = True, "terminal"
    break
code = extract_tag(text, "python")
observation = (
    python_tool(code)
    if code
    else "ToolError: expected <python>code</python> or <answer>."
)
obs_ids = policy.encode(
    "\n<observation>"
    + observation[: config.get("max_observation_chars", 2000)]
    + "</observation>\nAssistant: "
)
ids.extend(obs_ids)
mask.extend([0.0] * len(obs_ids))                  # 执行输出与模板：mask = 0
```

### 核心代码片段 2：执行器的 AST 白名单与安全沙箱（[environments.py](../src/agentic_rl/environments.py)）
`python_tool` 是有意受限的数值执行器（完整清单见 [工具说明](../docs/TOOLS.md)），而非开放的通用 Python 开发环境：
* **长度与语法白名单**：代码上限 16,000 字符；通过 `ast.parse` + `ast.walk` 禁止下划线私有名称、仅允许 `import math`（禁用 `numpy`、文件 I/O、网络请求等），开放 14 个安全内置函数（`print / sum / range / len / min / max / abs / round / int / float / list / sorted / enumerate / zip`）及常用 `math` 函数；
* **独立子进程资源限制**：使用 `sys.executable -I -S` 在临时目录运行，施加 CPU 2 秒、地址空间 256MB、文件 1MB、墙钟超时 3 秒与 8KB 输出截断限制；
* **统一错误返回**：语法错误、不支持操作、运行异常或超时全部捕获并格式化为 `"ToolError: ..."` 返回给模型。

---

## 7. 动手检查与实验命令（先测工具，再跑训练）

先脱离大模型单独验证 `python_tool` 是否正常工作，再启动训练管线，能一眼排除环境或沙箱配置问题：

```bash
# 激活环境
source .venv/bin/activate

# 1. 独立验证受限 Python 沙箱（应直接打印 5050）
python -c "from agentic_rl.environments import python_tool; print(python_tool('print(sum(range(1, 101)))'))"

# 2. 默认教学入口：运行 ReTool 的 verl 路径（2 个 CPU worker）
.venv/bin/arl train 10-retool/verl.yaml --smoke --verl-workers 2

# 3. 等价薄入口
python 10-retool/train.py --smoke

# 4. 原生逐行对照路径（可在 trajectories.jsonl 核对 mask 与 old_logp）
python 10-retool/train.py --smoke --backend native

# 5. 独立评测（把 RUN_NAME 替换为终端输出的实际目录名）
RUN_DIR="runs/RUN_NAME"
python 10-retool/eval.py --checkpoint "$RUN_DIR/checkpoint-final" --limit 32
```

---

## 8. 排查零分轨迹的四步法与实战避坑

当一条工具轨迹拿到 `reward = 0` 时，顺着轨迹逐层定位，不要一上来就怀疑学习率或裁剪公式：
1. **读题层**：模型有没有理解题目要求？
2. **建模层**：写出来的 Python 代码在数学上能不能算出目标量？
3. **执行层**：把代码单独丢进 `python_tool` 跑一遍，是否触发了白名单限制（如 `import numpy`）或超时？
4. **消费层**：执行结果明明是对的，模型在 `<answer>` 里有没有抄错或算漏最后一步？

### 实战四大陷阱
1. **陷阱一：把“代码无报错率高”误当成“解题能力强”**  
   模型可以写一堆毫无意义的 `print(1+1)` 来换取 100% 工具执行成功率；真正的核心指标必须是**独立评测集上的最终正确率**。
2. **陷阱二：模型每道题都无脑调用工具，但准确率相对无工具基线没涨**  
   这说明模型还没学会“策略性使用”，只是多了无谓的延迟与 Token 消耗。做对照实验时，务必在固定题集上对比**禁用工具 / 单次工具 / 多轮修正**三组基线。
3. **陷阱三：忘记查看 `ToolError` 分布**  
   如果模型频繁因为尝试 `import fractions` 或 `import sympy` 触发白名单 `ToolError`，应先检查 System Prompt 是否清楚告知了可用工具范围，或按需阅读 [TOOLS.md](../docs/TOOLS.md)。
4. **陷阱四：把代码输出写得过长导致上下文瞬间爆掉**  
   例如在循环里打印几万行调试信息，即使被 `max_observation_chars` 截断，也会白白占满上下文窗口、触发 `context_limit` 提前终止。

---

## 9. 复习精要速查卡（Cheat Sheet）

| 核心术语 / 机制 | 数学定义 / 工程约定 | 核心算法与工程意义 | 代码位置 |
| :--- | :--- | :--- | :--- |
| **策略性工具使用** | 自主决定何时调、写何代码、如何用结果、报错如何改 | 超越静态 Code SFT，把代码执行融入端到端 RL 决策 | `rollout.py -> agent_rollout` |
| **真实受限沙箱** | AST 白名单 + 独立子进程 + CPU/内存/超时限制 | 提供确定性算术计算，同时隔离不安全代码执行 | `environments.py -> python_tool` |
| **观察掩码铁律** | 代码与答案 `mask = 1`，执行输出与模板 `mask = 0` | 即使输出与答案字面相同（如 `5050`），也不训练模型背输出 | `rollout.py` · `algorithms.py` |
| **错误反馈闭环** | 语法/超时/运行异常统一返回 `ToolError: ...` | 将报错转化为普通 observation，允许模型下一轮自我修正 | `environments.py -> python_tool` |
| **终局唯一裁判** | `reward` 仅由最终 `<answer>` 决定 | 防止模型靠写无用代码刷分，但细粒度抄错仍受终局广播限制 | `rewards.py` · `verl_backend/` |

---

## 10. 新手自测：你能讲清楚这些原理吗？

在进入下一章（11 ALFWorld：有状态具身文本环境）之前，先不看解析检验以下四个问题：

1. **如果在 ReTool 训练中把工具返回结果（例如 `5050`）的位置也设为 `mask = 1`，会发生什么？**  
   *解析*：一方面会把模型强行训去模仿外部 Python 解释器的输出文本，偏离“学写代码与学读结果”的目标；另一方面，工具输出并非由采样旧策略 $`\pi_{old}`$ 生成，这些位置缺乏真实行为策略的对数概率，会使重要性比率 $`r_{i,t}`$ 失去数学依据。
2. **一条轨迹中 Python 执行结果完全正确，但模型最后把答案抄错了导致 `reward = 0`。哪个指标能证明执行器本身没有坏？**  
   *解析*：应该将模型写出的固定代码直接送入 `python_tool(...)` 做独立执行校验（或查看该步 `tool_return` 日志），而不是看整条轨迹的 `reward`。`reward` 反映的是端到端解题表现，不能单独代表执行器健康度。
3. **模型学会了对每一道数学题都调用 Python，但最终正确率相对“不用工具的基线”没有任何提升，它算学会策略性工具使用了吗？**  
   *解析*：不算。策略性工具使用强调在“需要时调用并带来净收益”；如果每次都调工具却不提升准确率，反而徒增生成延迟与调用成本，说明模型只是养成了盲目调用习惯，必须结合无工具基线与调用成本综合评估。
4. **为什么说 ReTool 中即使 Python 解释器完全不可微，策略梯度依然能教会模型写出更好的代码？**  
   *解析*：轨迹的联合概率分解为模型生成概率与环境转移概率的乘积；取对数求导后，与参数 $`\theta`$ 无关的 Python 执行过程导数恒为 0。策略梯度只需根据终局奖励的组内优势，提高能带来正确答案的代码 Token 的生成概率、压低导致错误的代码 Token 概率即可。

---

**延伸资料：** [ReTool 原论文](https://arxiv.org/html/2504.11536v1)用于理解自然语言推理与代码执行交替的研究动机；本章的受限数值工具、GRPO 目标与错误返回约定，以本地代码及 [工具说明](../docs/TOOLS.md) 为准。

<!-- NAV:BOTTOM:BEGIN -->
[← 上一章：09 Search-R1：学习检索与观察 mask](../09-search-r1/TUTORIAL.md) · [全书目录](../docs/CHAPTERS.md) · [本篇目录](../docs/families/02-tools-multimodal.md) · [下一章：11 ALFWorld：有状态环境中的策略学习 →](../11-alfworld/TUTORIAL.md)
<!-- NAV:BOTTOM:END -->

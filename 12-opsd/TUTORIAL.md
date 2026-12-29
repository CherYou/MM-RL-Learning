# 12｜OPSD：特权信息与自教师

<!-- NAV:TOP:BEGIN -->
[← 上一章：11 General OPD：学生采样与教师反馈](../11-general-opd/TUTORIAL.md) · [全书目录](../docs/CHAPTERS.md) · [本篇目录](../docs/families/03-distillation.md) · [下一章：13 AgentOPSD：自教师辅助的轮次信用 →](../13-agentopsd/TUTORIAL.md)
<!-- NAV:TOP:END -->

[学习路线](../docs/LEARNING_PATH.md) · [General OPD 基础](../11-general-opd/TUTORIAL.md) · [数据说明](../docs/DATA.md) · [运行说明](README.md)

**本章默认教学后端：verl（`verl.yaml`）。** 建议先读 [11 General OPD](../11-general-opd/TUTORIAL.md) 掌握“谁生成、谁反馈”；本章的损失函数形式与 General OPD 完全相同，唯一改变的是**教师的信息条件（特权参考解）与权重生命周期（固定 step-0 副本）**。

**本章学习任务：** 理解为什么无需引入更大的外部教师模型，仅靠训练期的**特权信息差（Privileged Information）**就能让模型自己指导自己；掌握不对称 Prompt 长度下最容易踩坑的 **Token 坐标对齐**，分清 OPSD 与 SFT、General OPD、AgentOPSD 的核心边界，并能顺着 `worker.py` 与 `trainers.py` 核对固定 step-0 自教师的零冗余实现。

---

很多时候，一个学生独立做数学题会中途卡壳；但如果让同一个学生先看一眼参考答案的推导思路，再回头批改自己刚才写到一半的草稿，它就能准确指出“下一步应该往哪算”。

**OPSD（On-Policy Self-Distillation，在线自蒸馏）**正是把这种“信息差”变成了密集的逐 Token 监督信号（方法背景见 [Self-Distilled Reasoner](https://arxiv.org/abs/2601.18734)）：Student 解题时只看题目，固定 step-0 的 Self-Teacher 复评时额外看到训练期参考解 `solution`，再对 **Student 自己生成的每一颗 Token** 打出条件概率。

![两个同起点模型分别只看题目、看题目与参考解；教师反馈返回学生，参考解不直接进入学生输入](../docs/assets/algorithms/opsd.png)

插图中间的隔板代表严格的**信息边界**：训练期只允许教师看到参考解，评估学生时必须彻底移除参考解，否则评测的就不再是独立解题能力。

---

## 1. 蒸馏分支全景对照：训练与评估时谁能看到什么？

先用一张总表把整篇蒸馏章节的五个角色彻底分清，避免因为名字相近而混用概念：

| 方法 | 训练轨迹来自谁 | Student 训练时可见 | Teacher 复评时可见 | Teacher 权重生命周期 |
| :--- | :--- | :--- | :--- | :--- |
| **SFT** | 固定示范 $`y^*`$ | 题目（以示范作监督目标） | 无独立 Teacher | — |
| **离线教师蒸馏** | 教师预先离线生成 | 教师轨迹 | — | 冻结外部教师 |
| **General OPD（第 11 章）** | **学生自采样** | 题目 + 自己前缀 | 题目 + 相同学生前缀（无 `solution`） | 冻结外部教师 |
| **OPSD（本章）** | **学生自采样** | 题目 + 自己前缀 | 题目 + **特权 `solution` $`z`$** + 学生前缀 | **固定 step-0 副本 $`\theta_0`$** |
| **AgentOPSD（第 13 章）** | 学生 + 环境交互 | 环境观察历史 | **特权 `Skill` 文本** + 学生动作 | **当前批更新前快照** |

> [!CAUTION]
> **评估铁律：**  
> 无论训练期给 Teacher 提供了 `solution` 还是 `Skill`，在独立评测 Student 时**绝不能**保留这些特权信息！一旦泄漏进测试 Prompt，测出来的就是“照抄答案”，而非策略的真实推理泛化能力。

---

## 2. 为什么“同样参数”也能产生新监督？（特权信息差）

先拆穿一个常见的直觉误区：如果把同一个模型复制一份，让两个权重相同、上下文相同、运行模式相同的副本互相蒸馏，初始时刻两者的输出分布完全重合，所有位置上的差值 $`d_{i,t} \equiv 0`$——**单纯复制模型绝不会凭空变强**。

OPSD 的驱动力来自**条件上下文的不对称**：语言模型的概率分布同时取决于权重和输入前缀。记题目为 $`x`$、训练期参考解为 $`z`$、学生已生成的真实前缀为 $`y_{1:t-1}`$：

```math
p_S(y_t) = \pi_\theta(y_t \mid x,\; y_{1:t-1}), \qquad
p_T(y_t) = \pi_{\theta_0}(y_t \mid x,\; z,\; y_{1:t-1})
```

即便开训瞬间 $`\theta = \theta_0`$，由于教师上下文里多了特权参考解 $`z`$，两者的条件概率分布就会立刻拉开差距！

举个具体例子：题目是“计算 `17 × 23`”。学生自己写到前缀“先算 `17 × 20 = 340`，`17 × 3 = 51`，所以总共”时，看过参考解的教师虽然用的是同一套初始权重 $`\theta_0`$，却能给出比学生高得多的概率去支持正确续写 `391`。

这也划清了 **OPSD 与 SFT 的本质界线**：
* **SFT** 强迫学生逐字预测参考解 $`z`$ 里的每一个 Token；
* **OPSD** 始终只对**学生自己写出的 Token 序列 $`y`$** 评分，参考解 $`z`$ 仅作为教师的条件提示，不直接充当学生的交叉熵目标序列。

---

## 3. 数学目标函数：沿用 OPD 形式，只换教师条件

拿到学生快照概率与特权自教师概率后，损失函数完全沿用第 11 章的逐 Token 反向 KL 采样代理目标（$`\mathrm{sg}`$ 表示停止梯度，$`m_{i,t} = 1`$ 仅覆盖学生有效生成位置）：

```math
d_{i,t} = \mathrm{sg}\Bigl[\log\pi_{old}(y_{i,t} \mid x_i, y_{i,1:t-1}) - \log\pi_{\theta_0}(y_{i,t} \mid x_i, z_i, y_{i,1:t-1})\Bigr]
```

```math
L_{OPSD}(\theta) = \frac{\sum_{i,t} m_{i,t}\, \exp\bigl(\ell_{i,t} - \mathrm{sg}(\ell_{i,t}^{old})\bigr)\, d_{i,t}}{\sum_{i,t} m_{i,t}}
```

这里无需额外的 Value Critic，也无需外部大尺寸教师模型；它与第 11 章 General OPD 拥有完全一致的局部 score-function 梯度解释。

---

## 4. 全链路手算：三组核心场景追踪

### 场景一：不对称 Prompt 的精确 0-based 坐标对齐
数学公式里写 $`\ell_{i,t}^{old} - \ell_{i,t}^T`$ 轻描淡写，但落到代码数组里，**因为 Teacher 多拼了一段参考解 `solution`，整个序列整体向右平移了！** 绝不能直接拿两个 `[positions]` 张量按相同下标相减。

假设 Student prompt 长 **10**、生成 **4** 个 Token（总长 14）；Teacher 注入 `solution` 后 prompt 长 **30**、拼接同一份 4-Token completion（总长 34）。按 0-based 索引逐位对照：

| 对应内容 | Student 序列索引 | Student 预测 `logp` 下标 | Teacher 序列索引 | Teacher 预测 `logp` 下标 |
| :--- | :---: | :---: | :---: | :---: |
| **Prompt（题目 / 题目+参考解）** | `0 .. 9` | 不进 Loss | `0 .. 29` | 不进 Loss |
| **第 1 个生成 Token** | **`10`** | **`9`** | **`30`** | **`29`** |
| **第 2～4 个生成 Token** | **`11 .. 13`** | **`10 .. 12`** | **`31 .. 33`** | **`30 .. 32`** |

如果粗心按相同下标相减，就会把学生第 1 个答案词（下标 `9`）和教师参考解里的某个词（下标 `9`）错位相减，彻底毁掉训练信号！正确做法是把 Teacher 的切片 `lp[0, 29:33]` 精准搬回 Student 坐标系的 `aligned[9:13]`。

### 场景二：控制变量消融——无 `solution` vs 有 `solution`（初始步 $`\theta = \theta_0, r = 1`$）
固定同一条 Student 生成轨迹，只切换 Teacher 是否看到 `solution`：

| 教师条件 | 学生概率 $`p_S`$ | 教师概率 $`p_T`$ | 差值 $`d = \ln(p_S / p_T)`$ | 导数 $`\partial L / \partial \ell`$ | 物理含义 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **去掉 `solution`（零对照）** | `0.25` | `0.25` | **`0.0000`** | **`0.0000`** | 证实无信息差时反馈归零 |
| **注入 `solution`（学生写对）** | `0.25` | **`0.50`** | $`\ln(0.5) \approx \mathbf{-0.6931}`$ | **`-0.6931`** | 推高该正确续写词的概率 |
| **注入 `solution`（学生写歪）** | `0.25` | **`0.10`** | $`\ln(2.5) \approx \mathbf{+0.9163}`$ | **`+0.9163`** | 压低该错误续写词的概率 |

### 场景三：Teacher Prompt 变长后要不要重新采样 Student？
假设因为换了更详细的参考解，Teacher prompt 从 **30** Token 增长到 **35** Token，而 Student 已经生成了那 4 个 Token：
* **是否需要重采 Student 回答？** —— **绝对不需要！**
* 只需保留原有的 4 个 Student completion Token IDs，在新的 35-Token Teacher 前缀下重新复评，并把切片 `lp[0, 34:38]` 对齐回 Student 的 `aligned[9:13]`。一旦重采，你就换掉了被评价的样本，破坏了控制变量比较。

---

## 5. 顺着真实代码读一遍（step-0 复用 + 特权前缀对齐）

本仓库在 `verl` 与 `native` 两条路径中，都严格守住了“step-0 冻结复用”与“特权前缀隔离”两条红线：

| 文件位置 | 核心函数 / 逻辑 | 职责与工程亮点 |
| :--- | :--- | :--- |
| [verl_backend/worker.py](../src/agentic_rl/verl_backend/worker.py) · [gpu_worker.py](../src/agentic_rl/verl_backend/gpu_worker.py) | `self.models["teacher"] = self.models["reference"]` | **零额外显存设计**：OPSD 直接复用冻结的 step-0 `reference` 作为自教师，不重复加载第三份权重 |
| [src/agentic_rl/trainers.py](../src/agentic_rl/trainers.py) | `teacher_logprobs(..., privileged="solution")` | 仅在 Teacher 系统提示中注入 `row["solution"]`，并在 `@torch.no_grad()` 下把评分搬回 Student 坐标系 |
| [verl_backend/algorithms.py](../src/agentic_rl/verl_backend/algorithms.py) | `batch["advantages"] = (tlp - old).detach()` | 在 `build()` 中触发 `privileged="solution"`，并走 `lab_opd` 完成 Token 级反向 KL 更新 |

### 核心代码片段 1：固定 step-0 自教师的创建与复用（[trainers.py](../src/agentic_rl/trainers.py) · [worker.py](../src/agentic_rl/verl_backend/worker.py)）
```python
# Native 后端（trainers.py）：开训时复制一次权重并永久冻结
if algo == "opsd":
    teacher = policy.frozen_copy()  # Fixed step-0 parameters, privileged context only.

# verl 后端（worker.py）：直接复用 step-0 冻结 reference 副本作为 teacher
elif config["algorithm"] == "opsd":
    self.models["teacher"] = self.models["reference"]
```

### 核心代码片段 2：特权 `solution` 注入与坐标系对齐（[trainers.py](../src/agentic_rl/trainers.py)）
```python
if privileged == "solution":
    ids, _ = teacher.prompt(
        row["prompt"],
        MATH_SYSTEM + "\nReference solution (teacher only): " + row["solution"],
    )
suffix = s.tokens[s.prompt_length :]
t = Sample(ids + suffix, [0.0] * len(ids) + s.mask[s.prompt_length :], len(ids))
lp, _, _ = teacher.score([t])

# 关键：将更长的 Teacher 输出切片精确搬回 Student 的 completion 位置
aligned = torch.zeros(len(s.tokens) - 1, device=student.device)
aligned[s.prompt_length - 1 :] = lp[0, len(ids) - 1 :].to(student.device)
```

---

## 6. 动手实验与控制变量校验命令

本章常规数据取自 [Openthoughts_math_30k_opsd](https://huggingface.co/datasets/siyanzhao/Openthoughts_math_30k_opsd)（详情见 [DATA.md](../docs/DATA.md)），评测时在不含任何参考解的独立数学题（如 AIME 2025 子集或 `eval.jsonl`）上自由生成判分：

```bash
# 激活环境
source .venv/bin/activate

# 1. 默认教学入口：运行 OPSD 的 verl 路径（2 个 CPU worker）
.venv/bin/arl train 12-opsd/verl.yaml --smoke --verl-workers 2

# 2. 等价薄入口
python 12-opsd/train.py --smoke

# 3. 原生逐行对照路径（可在 trajectories.jsonl 核对 Student prompt 不含 solution）
python 12-opsd/train.py --smoke --backend native

# 4. 独立评测（把 RUN_NAME 替换为终端输出的实际目录名）
RUN_DIR="runs/RUN_NAME"
python 12-opsd/eval.py --checkpoint "$RUN_DIR/checkpoint-final" --limit 32
```

**推荐三项控制变量检查**（比盲目盯 Loss 更有价值）：
1. 对比开训前与训练结束后的 Teacher 权重哈希摘要，确认 step-0 参数**全程纹丝未动**；
2. 抽查 `trajectories.jsonl` 中 Student 的输入 Prompt，确认**绝无 `Reference solution` 字段泄漏**；
3. 固定同一批 Student 轨迹，仅开关 `privileged="solution"` 观察 `distill/sampled_reverse_kl` 是否从 `0` 附近跃迁为显著非零反馈。

---

## 7. 实战四大陷阱

1. **陷阱一：评测 Student 时不小心带上了 `solution`**  
   这是特权蒸馏里最致命的数据泄漏——评测分数会虚高到接近满分，但模型上线后一旦拿掉参考解立刻原形毕露。
2. **陷阱二：Teacher Prompt 超长被悄悄截断，却仍按旧下标对齐**  
   部分数学参考解长达上千 Token，一旦触发上下文截断，必须重新核对 `len(ids)` 与对齐切片，或预先过滤掉超出上下文窗口的长样本。
3. **陷阱三：把参考解当成绝对完美的真理**  
   如果数据集中参考解本身有错、步骤过于跳跃，或者学生写出了与参考解截然不同的等价解法却被教师低估，自教师仍可能给出带偏见的反馈，必须以独立测试集正确率为最终准绳。
4. **陷阱四：把 OPSD 与下一章 AgentOPSD 混为一谈**  
   OPSD 使用**固定 step-0 自教师**直接产生逐 Token 反向 KL 梯度；而 [13 AgentOPSD](../13-agentopsd/TUTORIAL.md) 使用**当前批更新前快照**读取 `Skill` 来计算轮次证据，并在保留终局 GRPO 优势方向的前提下重塑轮次信用。

---

## 8. 复习精要速查卡（Cheat Sheet）

| 核心术语 / 机制 | 数学定义 / 工程约定 | 核心算法与工程意义 | 代码位置 |
| :--- | :--- | :--- | :--- |
| **特权信息差** | Student 看 $`x`$，Teacher 看 $`(x, z)`$ | 无需外部大模型，同权重靠上下文不对称产生新监督 | `trainers.py -> teacher_logprobs` |
| **固定 step-0 自教师** | $`\theta_0`$ 全程冻结（verl 直接复用 `reference`） | 防止教师随训练漂移失稳，且不增加额外权重显存 | `worker.py` · `trainers.py` |
| **不对称坐标对齐** | `aligned[prompt_len - 1:] = lp[0, len(ids) - 1:]` | 精确消除 Teacher 加入 `solution` 后的前缀平移错位 | `trainers.py -> teacher_logprobs` |
| **无 `solution` 零对照** | 开训时去掉 $`z`$ 应满足 $`d_{i,t} \equiv 0`$ | 最便宜的对齐与信息差接入正确性检验 | `tests/test_mechanisms.py` |
| **严格评测隔离** | 评测阶段 Student 严禁接触 `solution` | 保证评估的是独立推理能力而非抄答案能力 | `12-opsd/eval.py` |

---

## 9. 新手自测：你能讲清楚这些原理吗？

在进入下一章（13 AgentOPSD：把自教师思想引入多轮环境与轮次信用分配）之前，先不看解析检验以下四个问题：

1. **学生偶然写出了一种与参考解 `solution` 完全不同、但数学上同样正确的解法，OPSD 会强迫它逐字改写成 `solution` 吗？**  
   *解析*：**不会直接强迫逐字改写**。OPSD 不是拿 `solution` 当 SFT 交叉熵标签，而是让看过 `solution` 的自教师在**学生自己的前缀**下给学生实际生成的 Token 打分。不过，教师在多大程度上能认可等价解法取决于模型自身能力，仍需通过独立评测验证。
2. **为什么不能把同一个模型复制两份、给完全相同的题目（不加 `solution`）互相做 OPSD 自蒸馏？**  
   *解析*：权重、输入上下文与评估模式完全一致时，两份条件分布完全相同，每个位置上的 $`\ell_{i,t}^{old} - \ell_{i,t}^T \equiv 0`$，梯度恒为零，无法产生任何有效学习信号。
3. **假设 Student prompt 长 10、生成了 4 个 Token；Teacher 加上 `solution` 后 prompt 变成 35 Token。对齐时应把 Teacher 的哪段 `logp` 下标搬到 Student 的哪段下标？**  
   *解析*：应保留原来的 4 个 Student completion Token IDs（不重采），将 Teacher 的预测对数概率切片 **`lp[0, 34:38]`**（0-based）精准搬回到 Student 坐标系的 **`aligned[9:13]`**。
4. **在 `verl` 后端中，为什么 OPSD 不需要额外加载第三份模型权重来做自教师？**  
   *解析*：因为 OPSD 的自教师固定为开训时的 step-0 权重副本 $`\theta_0`$，与冻结的 `reference` 模型完全相同；`worker.py` 与 `gpu_worker.py` 直接令 `teacher` 复用 `reference` 实例，既保证了参数全程冻结，又省下了整份模型显存。

---

**延伸资料：** 方法背景与实验分析见 [Self-Distilled Reasoner (arXiv:2601.18734)](https://arxiv.org/html/2601.18734v1)；本章固定 step-0 自教师与不对称前缀对齐实现以本仓库源码为准。

<!-- NAV:BOTTOM:BEGIN -->
[← 上一章：11 General OPD：学生采样与教师反馈](../11-general-opd/TUTORIAL.md) · [全书目录](../docs/CHAPTERS.md) · [本篇目录](../docs/families/03-distillation.md) · [下一章：13 AgentOPSD：自教师辅助的轮次信用 →](../13-agentopsd/TUTORIAL.md)
<!-- NAV:BOTTOM:END -->

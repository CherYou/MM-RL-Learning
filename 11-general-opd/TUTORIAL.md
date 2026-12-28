# 11｜General OPD：学生采样与教师反馈

<!-- NAV:TOP:BEGIN -->
[← 上一章：10 Vision-GRPO：图像条件下的策略学习](../10-vision-grpo/TUTORIAL.md) · [全书目录](../docs/CHAPTERS.md) · [本篇目录](../docs/families/03-distillation.md) · [下一章：12 OPSD：特权信息与自教师 →](../12-opsd/TUTORIAL.md)
<!-- NAV:TOP:END -->

[学习路线](../docs/LEARNING_PATH.md) · [OPSD](../12-opsd/TUTORIAL.md) · [数据说明](../docs/DATA.md) · [运行说明](README.md)

**本章是「蒸馏与应用」篇的概念入口，默认后端为 verl（`verl.yaml`）。** 建议从本章直接切入蒸馏分支，不必强求先读完工具与具身章节。

**本章学习任务：** 彻底分清“学生采样 + 教师复评（On-Policy Distillation）”与普通 SFT / 离线蒸馏的本质差别；从全词表反向 KL 出发推导出本地采用的逐 Token 采样代理目标 $`L_{OPD}`$，理解为什么 `old_logp`、`teacher_logp` 与 `gap` 必须停止梯度，并顺着 `losses.py`、`trainers.py` 与 `verl_backend` 核对词表与前缀对齐机制。

---

想象学骑车：只站在一旁看教练骑得又稳又快，未必能教会你在自己车身歪斜、快摔倒的那一刻该如何把车头拉正。**OPD（On-Policy Distillation，在线策略分布上的蒸馏）**的出发点正是如此——先回答下面两个核心问题，再看公式：

1. **谁生成了训练动作？** —— 当前 **Student** 自己采样生成回答（on-policy，指采样自当前学生策略，不指联网）；
2. **谁给反馈、反馈什么？** —— 冻结的 **Teacher** 对**同一历史、同一串学生 Token** 计算对数概率，**而不是**由教师另写一段参考答案。

![学生生成 token 串，冻结教师对同一串 token 评分，再把逐 token 信号送回学生](../docs/assets/algorithms/general-opd.png)

图中 Teacher 手里拿的 Token 串与 Student 写出的 Token 串是**完全同一份**。同时注意边界：教师给出的概率高低反映的是教师偏好，并不自动等价于可验证的数学真值。

---

## 1. 为什么需要 On-Policy Distillation？（解决暴露偏差）

普通监督微调（SFT）或离线教师蒸馏，总是让学生沿着别人写好的完美示范前缀走，例如标准解一路正确写到“所以是 18”。但到了真实推理阶段，学生自己很可能先写出“3 + 6”，随后面对的是示范数据里**从未出现过的错误前缀**——这就是经典的**暴露偏差（Exposure Bias）**。

OPD 的解法直截了当：**让学生自己先生成，再在它真实访问过的历史上下文上请教师逐 Token 给出概率意见。** 教师也许无法彻底挽救已经写歪的前缀，但监督信号至少精准作用在了学生真正走到的状态分布上。

同时要分清“全词表软监督”与“采样单 Token 估计”的工程权衡：如果把教师在每个位置对整个词表（数万～十余万维）的概率分布全部存下来，显存与通信开销极大；因此本仓库仅保存**学生实际采中那个 Token 的教师对数概率**，用采样估计近似反向 KL。

---

## 2. 架构对比：SFT vs 离线蒸馏 vs General OPD vs GRPO

先从“谁生成轨迹”与“谁提供监督”两个维度，把四类常见方法彻底拉开差距：

| 机制维度 | SFT（监督微调） | 离线蒸馏（教师造数据） | General OPD（本章） | GRPO（第 03 章） |
| :--- | :--- | :--- | :--- | :--- |
| **训练轨迹来自谁** | 固定人工/标准示范 | 教师预先离线生成 | **当前学生自己在线采样** | 当前策略自己在线采样 |
| **监督信号来源** | 固定示范词的极大似然 | 模仿教师轨迹（或全词表 KL） | **冻结教师对学生同 Token 的 logprob 复评** | 规则/环境终局奖励与组内优势 |
| **是否需要 Verifier** | 不需要 | 不需要 | **不需要**（每步自带密集 Token 信号） | 需要可验证奖励函数 |
| **是否要求相同词表** | 不涉及 | 仅文本 SFT 时不要求 | **Token 级复评严格要求词表一致** | 不涉及 |
| **核心风险** | 暴露偏差 | 暴露偏差 + 教师分布过拟合 | 弱教师误导；词表/位置错位 | 稀疏奖励、退化组 |

同时牢记本章代码里出现的四个核心量各自的角色：

| 核心张量 / 量 | 所属角色 | 本次更新是否求导 |
| :--- | :--- | :---: |
| `old_logp` | 采样那一刻的学生策略快照 | **固定（`detach`）** |
| `current_logp` | 正在训练的当前学生策略 | **可训练（梯度唯一入口）** |
| `teacher_logp` | 冻结教师在同一历史下的复评 | **固定（`@torch.no_grad()` + `detach`）** |
| 精确全词表 KL | 理论分析目标 | 本地不存全词表，仅作采样估计 |

---

## 3. 数学推导：从全词表 Reverse KL 到逐 Token 采样 Surrogate

### 积木一：为什么选用 Reverse KL（学生 $`p`$ 在前、教师 $`q`$ 在后）？
在固定前缀历史 $`h`$ 上，记当前学生分布为 $`p_\theta(\cdot \mid h)`$，冻结教师分布为 $`q(\cdot \mid h)`$。**反向 KL 散度（Reverse KL）**定义为按**学生分布**求期望：

```math
D_{KL}(p_\theta \parallel q) = \sum_{v \in \mathcal{V}} p_\theta(v \mid h) \log \frac{p_\theta(v \mid h)}{q(v \mid h)}
```

顺序至关重要（可参阅 [GKD](https://arxiv.org/abs/2306.13649) 与 [MiniLLM](https://arxiv.org/abs/2306.08543)）：
* **正向 KL（$`D_{KL}(q \parallel p_\theta)`$）**按教师分布求期望，迫使学生覆盖教师的所有模式（mode-covering），容量较小的学生容易把概率摊薄、生成空洞词；
* **反向 KL（$`D_{KL}(p_\theta \parallel q)`$）**按学生自己采样的分布求期望，精准惩罚学生高估但教师不看好的错误模式（mode-seeking），天然契合 on-policy 采样。

### 积木二：Score-Function 梯度推导（常数 `+1` 项如何消失？）
对固定历史 $`h`$ 下的 $`D_{KL}(p_\theta \parallel q)`$ 关于学生参数 $`\theta`$ 求导（教师 $`q`$ 冻结，与 $`\theta`$ 无关）：

```math
\nabla_\theta D_{KL}(p_\theta \parallel q)
= \sum_{v} \nabla_\theta p_\theta(v)\left(\log\frac{p_\theta(v)}{q(v)} + 1\right)
= \sum_{v} p_\theta(v)\left(\log p_\theta(v) - \log q(v)\right)\nabla_\theta \log p_\theta(v) + \underbrace{\nabla_\theta \sum_{v} p_\theta(v)}_{=\, \nabla_\theta 1 \,=\, 0}
```

常数 `+1` 项的期望梯度严格为 **0**！因此反向 KL 的精确 score-function 梯度就是：

```math
\nabla_\theta D_{KL}(p_\theta \parallel q) = \mathbb{E}_{v \sim p_\theta}\Bigl[\bigl(\log p_\theta(v) - \log q(v)\bigr)\,\nabla_\theta \log p_\theta(v)\Bigr]
```

### 积木三：重要性采样与 Stop-Gradient 代理损失 $`L_{OPD}`$
实际训练时，样本来自更新前的学生快照 $`\pi_{old}`$。令 $`\ell_t, \ell_t^{old}, \ell_t^T`$ 分别表示当前学生、采样快照学生与冻结教师对第 $`t`$ 个生成 Token 的对数概率，构造固定反馈差值 $`d_t`$ 与重要性比率 $`r_t`$（$`\mathrm{sg}`$ 表示停止梯度）：

```math
d_t = \mathrm{sg}\bigl(\ell_t^{old} - \ell_t^T\bigr), \qquad
r_t = \exp\bigl(\ell_t - \mathrm{sg}(\ell_t^{old})\bigr)
```

在学生有效生成位置（$`m_t = 1`$，Prompt 与 Padding 位置 $`m_t = 0`$）上取 Token 级平均，得到本地采用的代理损失：

```math
L_{OPD}(\theta) = \frac{\sum_t m_t\, r_t\, d_t}{\sum_t m_t}
```

求导即得 $`\frac{\partial L_{OPD}}{\partial \ell_t} \propto r_t d_t`$：在更新起点 $`\pi_\theta = \pi_{old}`$ 时 $`r_t = 1`$，精确对齐上述 score-function 梯度方向！

> [!IMPORTANT]
> **严谨边界提醒：**  
> 1. 长序列中前缀历史 $`h_t`$ 本身也随策略演变，因此 $`L_{OPD}`$ 是逐 Token 的局部采样代理目标，不要将其误称为任意多轮序列 KL 的完整无偏梯度；  
> 2. **单样本 $`d_t`$ 或有限批平均 $`L_{OPD}`$ 完全可以为负！** KL 非负是对整个词表求期望的性质，绝不能因为日志里的采样估计出现负数就误判公式写错。

---

## 4. 全链路手算：三组核心数值追踪

### 场景一：二元词表下的全分布 KL vs 单次采样反馈
假设固定历史下词表只有两个候选词，学生分布 $`p = [0.8, 0.2]`$，教师分布 $`q = [0.5, 0.5]`$（学生过度偏爱第 1 个词、低估了第 2 个词）：
* **精确全词表反向 KL**：
  $`0.8 \ln(0.8/0.5) + 0.2 \ln(0.2/0.5) = 0.8 \times 0.4700 + 0.2 \times (-0.9163) = 0.3760 - 0.1833 = \mathbf{+0.1927} \gt 0`$；
* **若本次采中第 1 个词（学生高估）**：$`d = \ln(0.8/0.5) = \mathbf{+0.4700} \gt 0`$，梯度下降压低该词概率；
* **若本次采中第 2 个词（学生低估）**：$`d = \ln(0.2/0.5) = \mathbf{-0.9163} \lt 0`$（单样本为负！），梯度下降推高该词概率。

### 场景二：单 Token 梯度方向正反对照（以 Token `18` 为例）
学生以采样概率 `0.2` 生成了 Token `18`，更新初始 $`r = 1`$：

| 场景 | 学生概率 $`p^{old}`$ | 教师概率 $`q`$ | 差值 $`d = \ln(p^{old}/q)`$ | 导数 $`\partial L / \partial \ell = r d`$ | 梯度下降更新方向 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **教师更支持 `18`** | `0.2` | **`0.4`** | $`\ln(0.5) \approx \mathbf{-0.6931}`$ | **`-0.6931`** | **推高** `18` 的概率 |
| **教师更反对 `18`** | `0.2` | **`0.1`** | $`\ln(2.0) \approx \mathbf{+0.6931}`$ | **`+0.6931`** | **压低** `18` 的概率 |
| **师生完全一致** | `0.2` | **`0.2`** | **`0.0000`** | **`0.0000`** | **无梯度**（零反馈） |

### 场景三：最便宜的正确性自检——同权重教师
让教师与学生加载完全相同的权重、相同的输入上下文并关闭 dropout：理论上每个有效位置都满足 $`\ell_t^{old} \equiv \ell_t^T \implies d_t \equiv 0`$，初始损失与梯度必须严格为 **0**。若实测明显偏离 0，先排查 **Token 位置错位、采样支持集/温度差异、或 `eval()` / `train()` 模式不一致**，再怀疑优化公式。

---

## 5. 顺着真实代码读一遍（符号等价性与精确对齐）

读 OPD 代码时，盯紧两件事：**stop-gradient 是否加全**，以及**教师与学生的词表、前缀和预测位置是否逐位对齐**。

| 训练后端 | 核心实现位置 | 损失与符号约定 | 数学等价性说明 |
| :--- | :--- | :--- | :--- |
| **Native（原生 PyTorch）** | [losses.py](../src/agentic_rl/losses.py) `opd_loss` · [trainers.py](../src/agentic_rl/trainers.py) `teacher_logprobs` | `gap = old_logp - teacher_logp`，最小化 `+ratio * gap` | 逐行直接对应公式 $`L_{OPD}`$ |
| **verl（默认主路径）** | [algorithms.py](../src/agentic_rl/verl_backend/algorithms.py) · [verl losses.py](../src/agentic_rl/verl_backend/losses.py) `lab_opd` | `advantages = teacher_log_probs - old_log_probs`（即 `-gap`），最小化 `-ratio * advantages` | **负负得正，与 Native 严格等价！**注意此处的 `advantages` 不是 GRPO 组内标准化 |

### 核心代码片段 1：为什么必须停止梯度（[losses.py](../src/agentic_rl/losses.py)）
```python
def opd_loss(logp, old_logp, teacher_logp, mask):
    """Sampled reverse-KL score-function estimator on student-generated tokens."""
    gap = old_logp.detach() - teacher_logp.detach()
    loss = masked_mean((logp - old_logp.detach()).exp() * gap, mask)
    return loss, masked_mean(gap, mask).detach()
```
注意：`old_logp`、`teacher_logp` 与 `gap` 全部固定不求导，唯一保留计算图的是当前学生的 `logp`。如果每个 micro-step 都重算 `old_logp`，比率会被强行拉回 `1`；如果漏掉 `gap` 的 `.detach()`，则会引入设计之外的二次梯度路径。

### 核心代码片段 2：词表校验与前缀错位对齐（[trainers.py](../src/agentic_rl/trainers.py)）
```python
@torch.no_grad()
def teacher_logprobs(teacher, student, samples, rows, privileged=None):
    if teacher.tokenizer.get_vocab() != student.tokenizer.get_vocab():
        raise ValueError("Token-level OPD requires identical student/teacher vocabularies")
    result = []
    for s, row in zip(samples, rows, strict=True):
        ...  # General OPD 直接复用学生前缀 ids = s.tokens[:s.prompt_length]
        suffix = s.tokens[s.prompt_length :]
        t = Sample(ids + suffix, [0.0] * len(ids) + s.mask[s.prompt_length :], len(ids))
        lp, _, _ = teacher.score([t])
        # 关键：将教师评分精确对齐回学生 completion 的坐标位置
        aligned = torch.zeros(len(s.tokens) - 1, device=student.device)
        aligned[s.prompt_length - 1 :] = lp[0, len(ids) - 1 :].to(student.device)
        result.append(aligned)
    return torch.nn.utils.rnn.pad_sequence(result, batch_first=True)
```
这段对齐代码不仅保证了 General OPD 下学生与教师逐 Token 精准对齐，也为下一章 [12 OPSD](../12-opsd/TUTORIAL.md)（教师前缀多了特权 `solution`、长度与学生前缀不同）做好了坐标映射准备！

---

## 6. 动手实验与校验命令

本章常规配置 [config.yaml](config.yaml) 使用 `Qwen/Qwen2.5-0.5B-Instruct` 作为 Student、`Qwen/Qwen2.5-1.5B-Instruct` 作为冻结 Teacher（共享同一套 Qwen2.5 词表），训练数据来自 [DeepMath-103K](https://huggingface.co/datasets/zwhe99/DeepMath-103K) 子集：

```bash
# 激活环境
source .venv/bin/activate

# 1. 默认教学入口：运行 General OPD 的 verl 路径（2 个 CPU worker）
.venv/bin/arl train 11-general-opd/verl.yaml --smoke --verl-workers 2

# 2. 等价薄入口
python 11-general-opd/train.py --smoke

# 3. 原生逐行对照路径（可在 trajectories.jsonl 核对学生 token、mask 与 old_logp）
python 11-general-opd/train.py --smoke --backend native

# 4. 独立评测（把 RUN_NAME 替换为终端输出的实际目录名）
RUN_DIR="runs/RUN_NAME"
python 11-general-opd/eval.py --checkpoint "$RUN_DIR/checkpoint-final" --limit 32
```

---

## 7. 实战四大陷阱

1. **陷阱一：跨词表模型硬凑 Token 级 OPD**  
   同一个英文词或数学符号在不同 tokenizer 下可能被拆成完全不同的子词 ID；仅凭“解码字符串相同”无法逐 Token 相减。本仓库在 `teacher_logprobs` 入口直接校验 `get_vocab()` 相等并拦截错配。
2. **陷阱二：看到日志里 `distill/sampled_reverse_kl` 或 `loss/total` 为负就怀疑代码有 Bug**  
   如第 4 节手算所示，采样到学生低估的 Token 时单次估计就是负数；应看多步平均趋势并配合独立评测集准确率综合判断。
3. **陷阱三：在 verl 路径看到变量名 `advantages` 就误以为做了 GRPO 组内标准化**  
   在 `algorithms.py` 中，`algo == "opd"` 直接把 `batch["advantages"]` 赋值为逐 Token 的 `(tlp - old).detach()`，没有经过 `group_advantages()`，也无需奖励验证器。
4. **陷阱四：把“与教师 KL 变小”直接等同于“解题能力提升”**  
   弱教师或领域外教师也可能给错误答案打高分；评估蒸馏收益时，必须在相同独立测试集上同时评测 Teacher 与 Student 的真实任务得分。

---

## 8. 复习精要速查卡（Cheat Sheet）

| 核心术语 / 机制 | 数学定义 / 工程约定 | 核心算法与工程意义 | 代码位置 |
| :--- | :--- | :--- | :--- |
| **On-Policy 采样** | 轨迹由当前 Student 自己生成 | 缓解暴露偏差，让教师在学生真实访问的历史上纠偏 | `rollout.py -> single_rollout` |
| **Reverse KL 方向** | $`D_{KL}(p_\theta \parallel q)`$（学生在前） | 按学生分布求期望，聚焦修正学生高估的错误模式 | `losses.py -> opd_loss` |
| **采样代理损失** | $`L_{OPD} = \frac{\sum m_t r_t \mathrm{sg}(\ell_t^{old}-\ell_t^T)}{\sum m_t}`$ | 免存全词表分布，用单 Token 采样实现 score-function 梯度 | `losses.py` · `verl_backend/losses.py` |
| **符号等价关系** | Native `+ratio * (old - tlp)` ⇔ verl `-ratio * (tlp - old)` | 两大后端数学完全一致，仅复用框架符号约定不同 | `verl_backend/algorithms.py` |
| **词表与位置对齐** | `get_vocab()` 相等 + `aligned[prompt_len - 1:]` | 保证师生对同一历史下的同一 Token ID 评分 | `trainers.py -> teacher_logprobs` |

---

## 9. 新手自测：你能讲清楚这些原理吗？

在进入下一章（12 OPSD：用同一模型的特权信息扮演自教师）之前，先不看解析检验以下四个问题：

1. **让教师与学生使用完全相同的权重、相同的输入上下文并关闭 dropout，理论上刚开始的差值 $`d_t`$ 应该是多少？如果实测明显不为 0，应该先查什么？**  
   *解析*：理论上严格等于 **`0`**。如果实测不为 0，应依次排查：Token 预测位置是否错位 1 格、采样与评分的模板/支持集是否一致、以及教师和学生是否都处于 `eval()` 关闭 dropout 的一致模式。
2. **如果教师另外自己生成了一段比学生更好的答案，能否直接拿这段教师答案的逐 Token 概率去减学生原回答的逐 Token 概率？**  
   *解析*：**绝对不能**。两段回答对应的 Token 序列与前缀历史完全不同，相减不再是对同一事件的概率比较，彻底违背了反向 KL 的数学定义。
3. **在某一步采样中，教师给学生生成的 Token 打出了比学生更高的概率（$`d_t \lt 0`$），这是否说明该 Token 数学上一定正确？**  
   *解析*：**不能证明**。教师概率高只说明教师偏好该 Token，但教师本身也可能推理出错；真实解题能力必须通过独立评测集与答案校验器验证。
4. **为什么 OPD 代码里 `old_logp`、`teacher_logp` 和 `gap` 全部要 `.detach()`，只保留 `current_logp` 的梯度？**  
   *解析*：在 score-function 估计器中，教师分布冻结、`old_logp` 作为采样分布分母固定、差值 `gap` 作为固定反馈系数提供更新方向；只有 `current_logp` 对应被优化的策略概率密度。如果不停止其它分支的梯度，就会引入偏离反向 KL 推导的错误梯度项。

---

**延伸资料：** 学生自采样轨迹上的蒸馏思想可延伸阅读 [GKD (arXiv:2306.13649)](https://arxiv.org/abs/2306.13649)，反向 KL 蒸馏动机可参阅 [MiniLLM (arXiv:2306.08543)](https://arxiv.org/abs/2306.08543)。本章具体的 sampled-token 代理梯度与停止梯度实现以本仓库源码为准。

<!-- NAV:BOTTOM:BEGIN -->
[← 上一章：10 Vision-GRPO：图像条件下的策略学习](../10-vision-grpo/TUTORIAL.md) · [全书目录](../docs/CHAPTERS.md) · [本篇目录](../docs/families/03-distillation.md) · [下一章：12 OPSD：特权信息与自教师 →](../12-opsd/TUTORIAL.md)
<!-- NAV:BOTTOM:END -->

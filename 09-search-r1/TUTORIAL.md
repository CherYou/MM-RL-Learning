# 09｜Search-R1：学习检索与观察 mask

<!-- NAV:TOP:BEGIN -->
[← 上一章：08 AEPO：熵平衡的智能体策略优化](../08-aepo/TUTORIAL.md) · [全书目录](../docs/CHAPTERS.md) · [本篇目录](../docs/families/02-tools-multimodal.md) · [下一章：10 ReTool：真实执行与工具决策 →](../10-retool/TUTORIAL.md)
<!-- NAV:TOP:END -->

[学习路线](../docs/LEARNING_PATH.md) · [GRPO 基础](../03-grpo/TUTORIAL.md) · [运行入口](README.md)

**本章默认教学后端：verl（`verl.yaml`）。** 检索观察 mask 与轨迹字段对齐是本章重点；组内优势与裁剪目标见 [GRPO](../03-grpo/TUTORIAL.md)，不必在这里重学整条 loss。

**本章学习任务：** 彻底分清“固定 RAG 管线”与“强化学习自主决策检索（Search-R1）”的本质差别；从概率分解出发理解为什么**不可微的搜索引擎（BM25）依然能用策略梯度端到端训练**；吃透多轮交互中最关键的工程基石——**观察掩码（Retrieved-Token Masking）**与**精确 Token 前缀 / `old_logp` 对齐**，并能顺着 `rollout.py` 与 `verl` 源码排查检索链路。

---

普通问答模型看到问题后只能凭参数记忆一口气作答。Search-R1（[原论文](https://arxiv.org/abs/2503.09516)）允许模型在推理途中自主发出检索请求、读入外部返回的文档后再决定继续深挖还是直接作答。训练真正要教会模型三件事：**什么时候需要查、查什么关键词、拿到材料后如何推理出答案**。

![查询进入检索器，文档成为观察，模型再生成答案；下方只有模型生成段落带训练标记](../docs/assets/algorithms/search-r1.png)

图中几台机器人表示同一个模型在不同轮次的工作，图书馆代表参数冻结的外部检索器。本地实现使用 BM25 在预准备的离线语料（五千余篇 HotpotQA 文档片段）上真实检索，不调用实时互联网，也不把问答标签或 gold supporting facts 放入索引。

---

## 1. 架构对比：固定 RAG vs 单轮 GRPO vs Search-R1

先理清术语：**RAG（Retrieval-Augmented Generation，检索增强生成）**通常是一套写死流程的管线（例如“永远先拿原问题检索一次，再拼进 Prompt 让模型作答”）；而 Search-R1 把检索变成了模型自主调用的**动作（Action）**。

| 机制维度 | 固定 RAG 管线 | 单轮 GRPO（第 03 章） | Search-R1（本章） |
| :--- | :--- | :--- | :--- |
| **Rollout 形态** | 外部脚本先查一次，模型单轮作答 | 一段连续回答 | **查询 / 观察 / 再查询 / 答案多轮交织** |
| **查询决策主体** | 规则或固定检索模板 | 无外部检索 | **策略模型自身**（可根据上轮结果发起第二跳查询） |
| **奖励来源** | 通常不走在线 RL | 终局答案对错 | 仍可只给终局答案判分；**检索器不反传梯度** |
| **训练 Mask** | — | 全部回答生成 Token = `1` | **模型生成的查询与答案 = `1`；检索文档与模板 = `0`** |
| **核心难点** | 多跳问题难以一次查全 | 依赖参数记忆，易幻觉 | **多跳条件决策、观察归属、Token 前缀与 `old_logp` 对齐** |

先记住三个贯通后半本书的词：
* **Trajectory（轨迹）**：一次完整问答中模型生成与外部反馈交织而成的整段记录；
* **Action（动作）**：模型自己生成的推理、检索查询或最终答案（`mask = 1`）；
* **Observation（观察）**：外部工具返回的文档片段或错误提示（`mask = 0`）。这里的 `mask = 0` 指的是**不直接参与策略损失计算，绝不是从上下文里删除文档**。

---

## 2. 轨迹字段账本与两跳检索全流程

### 2.1 轨迹字段账本（与 ReTool 共用的最小格式）
无论外部观察来自本地搜索引擎还是 Python 解释器，一条合格的智能体轨迹至少应能无损还原以下六个字段。工具返回的文字即便与最终答案字面一模一样，**来源身份仍完全不同**：

| 字段 | 含义 | 是否直接进入 Policy Loss |
| :--- | :--- | :--- |
| `source` | 来源身份：`model` / `tool` / `env` | **仅 `model`** |
| `raw_tokens` | 实际生成的原始 Token ID 序列（严禁先 decode 再 re-encode） | 模型生成段参与 |
| `train_mask` | 与 `raw_tokens` 逐位严格对齐的 `0 / 1` 数组 | 定义直接训练位置 |
| `old_logp` | 采样旧策略在精确前缀下对实际 Token 给出的对数概率 | 重要性比率分母，更新时固定 |
| `tool_return` | 检索文档或 `ToolError` 文本 | **否**（但作为后续生成的条件上下文） |
| `end_reason` | 终止原因：`terminal` / `turn_limit` / `context_limit` | 解释轨迹为何停止及是否截断 |

### 2.2 跟着一条两跳轨迹走
以典型的两跳问答为例：“《红楼梦》的作者出生在哪个城市？”第一步先查作者，第二步必须**利用第一次查到的观察结果**才能写出针对该作者出生地的查询：

```text
[Prompt, mask=0]      问题：《红楼梦》的作者出生在哪个城市？
[Model Turn 1, mask=1] <search>红楼梦 作者</search>
[Tool Obs 1, mask=0]   <observation>[红楼梦] 中国古典长篇小说，作者曹雪芹。</observation>
[Model Turn 2, mask=1] <search>曹雪芹 出生地</search>
[Tool Obs 2, mask=0]   <observation>[曹雪芹] 清代小说家，出生于江宁（今南京）。</observation>
[Model Turn 3, mask=1] <answer>江宁（南京）</answer>
```

交互终止规则清晰明确：
* 模型输出 `<answer>` 标签 → 正常结束（`done = True, stop_reason = "terminal"`）；
* 格式不合法（既无 `<answer>` 也无 `<search>`）→ 环境返回 `ToolError: expected <search>query</search> or <answer>.` 作为观察喂回上下文，模型下一轮仍可自我纠正；
* 达到最大轮数 `max_turns` 或上下文上限 `max_context_tokens` → 强制截断停止，防止死循环。

---

## 3. 核心数学：为什么检索器不可微仍能训练？

### 积木一：多轮轨迹的概率分解（不可微环境自然消去）
把一条完整的多轮轨迹 $`\tau`$ 拆成两个互不相交的位置集合：模型自己生成的动作位置集合 $`\mathcal{M}`$（$`m_{i,t} = 1`$）和外部环境返回的观察位置集合 $`\mathcal{O}`$（$`m_{i,t} = 0`$）。在每一步，记已累积的完整历史上下文为 $`h_t`$（包含题目、之前所有查询以及此前所有返回文档）。整条轨迹的联合概率为：

```math
P_\theta(\tau) = \underbrace{\prod_{t \in \mathcal{M}} \pi_\theta(y_t \mid h_t)}_{\text{依赖模型参数 }\theta} \cdot \underbrace{\prod_{t \in \mathcal{O}} P_{env}(o_t \mid h_t)}_{\text{固定检索器，与 }\theta\text{ 无关}}
```

两边取对数并对策略参数 $`\theta`$ 求梯度：

```math
\nabla_\theta \log P_\theta(\tau) = \sum_{t \in \mathcal{M}} \nabla_\theta \log \pi_\theta(y_t \mid h_t) + \underbrace{\sum_{t \in \mathcal{O}} \nabla_\theta \log P_{env}(o_t \mid h_t)}_{=\, 0}
```

这就是强化学习能驾驭任意不可微外部工具（BM25、SQL、Python 沙箱、Web API）的数学本质：**环境转移概率不直接含参数 $`\theta`$，求导后自然消失！** 模型通过“发出更好的查询 → 拿到更有效的证据 → 推出更高概率的正确答案 → 获得更高终局奖励”这一整条因果闭环来更新查询策略，完全不需要对检索算法本身求导。

### 积木二：组内优势与带观察 Mask 的 GRPO 裁剪损失
对同一问题采样 $`G`$ 条完整多轮检索轨迹，按最终答案匹配计算终局任务奖励 $`R_i`$，再在同题组内标准化得到优势：

```math
A_i = \frac{R_i - \bar R}{\sigma_R + 10^{-4}}, \qquad
r_{i,t} = \frac{\pi_\theta(y_{i,t} \mid h_{i,t})}{\pi_{old}(y_{i,t} \mid h_{i,t})} = \exp\left(\ell_{i,t} - \ell_{i,t}^{old}\right)
```

代入本仓库默认使用的 GRPO 序列平均裁剪目标（分母 $`T_i = \sum_t m_{i,t}`$ **只统计模型自己生成的有效 Token 数**，可选参考 KL 项见第 03 章）：

```math
L_{Search\text{-}R1}(\theta) = -\frac{1}{B}\sum_{i=1}^{B} \frac{1}{T_i}\sum_{t} m_{i,t} \min\left(r_{i,t} A_i,\; \mathrm{clip}(r_{i,t}, 1-\epsilon_l, 1+\epsilon_h) A_i\right)
```

### 积木三：为什么文档 `mask = 0` 不会阻断模型学习“阅读文档”？
初学者常担心：“把检索文档的 `mask` 设成 0，模型还能学会读文档吗？”  
答案是**完全可以**！在自回归 Transformer 的计算图中，答案 Token 的条件概率 $`\pi_\theta(y_{i,t} \mid h_{i,t})`$ 通过自注意力直接读取了前缀历史 $`h_{i,t}`$ 中的文档向量。反向传播时，梯度会顺着“答案损失 → 注意力权重与键值投影 → 文档上下文表示”一路回传给模型权重，教会模型**提取证据并作答**；与此同时，`mask = 0` 阻止了损失函数强迫模型去预测检索库里的原文，避免了“把策略训成背诵文档复读机”的灾难。

---

## 4. 全链路手算：三组核心数值与索引对齐追踪

### 场景一：11-Token 轨迹的 Mask 与精确 `old_logp` 索引对齐
假设一条极简轨迹包含：题目 3 个 Token、查询 2 个 Token、检索文档 4 个 Token、最终答案 2 个 Token（总长 11，按 0-based 编号为 `0..10`）：

| Token 索引 | `0` `1` `2` | `3` `4` | `5` `6` `7` `8` | `9` `10` |
| :--- | :---: | :---: | :---: | :---: |
| **所属段落** | 题目（Prompt） | 查询（Action 1） | 检索文档（Obs 1） | 答案（Action 2） |
| **来源 `source`** | `env` | **`model`** | `tool` | **`model`** |
| **训练 `train_mask`** | `0, 0, 0` | **`1, 1`** | `0, 0, 0, 0` | **`1, 1`** |
| **对应 `old_logp` 下标** | — | `old_logp[2], old_logp[3]` | 不进 Loss | **`old_logp[8], old_logp[9]`** |

请务必核对这两处细节：
1. **有效分母 $`T_i = 4`$（不是 11）**：若 4 个有效生成位置的逐 Token 损失之和为 `8.0`，该轨迹的平均损失为 $`8.0 / 4 = \mathbf{2.0}`$；
2. **精确错位 1 格的前缀对齐**：因为自回归语言模型用前 $`k`$ 个 Token 预测索引为 $`k`$ 的 Token，所以位于索引 **`9`** 的答案首 Token，其概率由索引 `0..8` 的 9 个前缀 Token（包含题目、查询和检索文档）共同预测，读取的是 **`old_logp[8]`**！

### 场景二：文档长度从 4 Token 暴涨到 40 Token（加 Mask vs 漏加 Mask）
保持题目 3、查询 2、答案 2 不变，仅把检索返回的文档从 4 Token 扩充到 40 Token（总长变为 47）：
* **正确设置观察 Mask（文档 `mask = 0`）**：有效训练 Token 数仍为 $`2 + 2 = \mathbf{4}`$（增加 **`0`** 个 1）。前向注意力显存与计算量上升，但策略梯度 100% 集中在模型自己的查询与答案上；
* **漏加观察 Mask（错误地把文档也设为 `mask = 1`）**：有效训练 Token 数暴涨到 `44`，其中检索文档占了 $`40 / 44 \approx \mathbf{90.9\%}`$ 的损失权重！模型九成以上的梯度都在拟合不可控的检索器返回文字，查询与推理策略被彻底淹没。

### 场景三：终局奖励的信用分配局限（为什么不能单靠答对就断言查询都好）
假设同题 4 条轨迹的终局结果如下：
* 轨迹 0：两跳精准查询 → 答对（$`R = 1`$）
* 轨迹 1：第一跳查到无关废话，第二跳才查对 → 答对（$`R = 1`$）
* 轨迹 2：查询关键词写偏，检索返回无关文档 → 答错（$`R = 0`$）
* 轨迹 3：查询写得很好，但离线语料本身缺这篇文章 → 答错（$`R = 0`$）

在只看终局奖励的 Search-R1 中，轨迹 1 的多余查询也会分到与轨迹 0 相同的正优势，而轨迹 3 的合理查询则会被语料缺失“误伤”成负优势。这正是诊断检索实验时不能只盯终局分数的根本原因。

---

## 5. 顺着真实代码读一遍

本仓库的 Search-R1 链路清晰地拆分为四个模块，建议按“采样 → 检索 → 精确前缀打分 → 组内更新”的顺序精读：

| 文件位置 | 核心函数 / 类 | 职责与阅读重点 |
| :--- | :--- | :--- |
| [src/agentic_rl/rollout.py](../src/agentic_rl/rollout.py) | `agent_rollout` | 多轮交互主循环：只追加原始 Token ID、`mask` 拼接、`<search>` / `<answer>` 解析与 `ToolError` 兜底 |
| [src/agentic_rl/environments.py](../src/agentic_rl/environments.py) | `LocalSearch.search` | 本地无参 BM25 检索器（`k1=1.2, b=0.75, top-3`），返回 `[title] text` 片段 |
| [worker.py](../src/agentic_rl/verl_backend/worker.py) · [runtime.py](../src/agentic_rl/verl_backend/runtime.py) | `worker` · `snapshot` | CPU verl 路径中逐轮按精确前缀前向打分并在轨迹结束时拼装 `old_logp` |
| [agent_loop.py](../src/agentic_rl/verl_backend/agent_loop.py) · [algorithms.py](../src/agentic_rl/verl_backend/algorithms.py) | `collect` · `AlgorithmBatchBuilder` | 多任务并发采样协调与 GRPO 组内优势 / 裁剪损失构建 |

### 核心代码片段 1：只追加原始 Token ID 与观察掩码（[rollout.py](../src/agentic_rl/rollout.py)）
```python
out = policy.generate(ids, config["max_new_tokens"], greedy=greedy)
text = policy.tokenizer.decode(out, skip_special_tokens=True)
start = len(ids)
ids.extend(out)
mask.extend([1.0] * len(out))          # 模型生成动作：mask = 1
turns.append((start, len(ids)))

if extract_tag(text, "answer") is not None:
    done, stop_reason = True, "terminal"
    break
query = extract_tag(text, "search")
observation = (
    search.search(query)
    if query
    else "ToolError: expected <search>query</search> or <answer>."
)
# 关键铁律：只追加编码后的观察 ID，绝不重解码、重编码旧历史！
obs_ids = policy.encode(
    "\n<observation>"
    + observation[: config.get("max_observation_chars", 2000)]
    + "</observation>\nAssistant: "
)
ids.extend(obs_ids)
mask.extend([0.0] * len(obs_ids))      # 工具返回观察与包装模板：mask = 0
```

### 核心代码片段 2：无参本地 BM25 检索器（[environments.py](../src/agentic_rl/environments.py)）
```python
class LocalSearch:
    def search(self, query, k=3):
        terms = self.tokens(query)
        def score(i):
            tf = self.counts[i]
            length = sum(tf.values())
            return sum(
                math.log(1 + (len(self.docs) - self.df[t] + 0.5) / (self.df[t] + 0.5))
                * tf[t] * 2.2 / (tf[t] + 1.2 * (0.25 + 0.75 * length / max(1, self.avg_len)))
                for t in terms
            )
        ranked = sorted(range(len(self.docs)), key=score, reverse=True)[:k]
        return (
            "\n".join(f"[{self.docs[i]['title']}] {self.docs[i]['text']}" for i in ranked if score(i) > 0)
            or "No documents found."
        )
```

### 核心机制 3：CPU verl 路径的精确前缀 `old_logp` 拼装（[worker.py](../src/agentic_rl/verl_backend/worker.py) · [runtime.py](../src/agentic_rl/verl_backend/runtime.py)）
在本章默认的 CPU verl 路径中，`worker` 每轮先生成 token ID，再用尚未更新的策略对「本轮前缀 + 本轮生成」做一次前向打分，保留本轮生成 token 的 logprob；`snapshot` 在轨迹结束时按精确 token 前缀取回各轮分数，拼成完整的 `old_logp`，而不对整条轨迹重新渲染或二次分词打分。这样就保证了无论中间夹了多少轮文档观察，更新时的 `logp - old_logp` 始终逐位精准对齐。

---

## 6. 如何排查多轮检索实验与实战避坑

一次零奖励可能来自语料缺资料、查询关键词差、检索排序靠后或最终阅读理解错误，排查时应按以下四步拆开定位：
1. **核对语料覆盖率**：先拿已知文档标题直接测试 `LocalSearch.search`，确认离线语料中确实存在支持答案的证据；
2. **统计检索过程指标**：同时记录合法查询率（是否产出 `<search>`）、空结果率（`No documents found.`）、平均查询次数与最终 EM/F1；
3. **验证观察 Mask 零梯度**：抽查一条包含检索文档的轨迹，确认所有 `<observation>` 内部及包装模板位置的 `mask` 严格为 0；
4. **分轮数对照**：固定语料与题目，分别对比限制 `0` 次、`1` 次、多轮检索时的准确率与推理耗时。

### 实战四大陷阱
1. **陷阱一：每轮交互把历史文本 decode 再 re-encode**  
   BPE 分词器对拼接前后的空格和换行极其敏感。重新分词会导致历史 Token 边界错位，使 `old_logp` 与新算出的 `logp` 错开，重要性比率 $`r_{i,t}`$ 瞬间失真。
2. **陷阱二：忘了把观察包装模板也设为 `mask = 0`**  
   本仓库在观察文本前后拼接了 `\n<observation>...</observation>\nAssistant: `，这部分模板是环境框架注入的，必须与文档正文一起设为 `mask = 0`。
3. **陷阱三：单看“工具调用次数增加”就以为模型变聪明了**  
   弱模型可能陷入反复发无意义查询的“刷工具”模式；调用次数必须结合空结果率与最终答案正确率一起看。
4. **陷阱四：把离线语料缺失的锅甩给 RL 优化器**  
   本地演示语料仅包含五千余个文档片段，若某道题所需证据根本不在语料库里，再强的策略优化算法也查不到答案。

---

## 7. 动手实验与校验命令

在仓库根目录下运行默认 `verl` 路径与独立评测（`--smoke` 在 CPU 上用微型模型和样例数据快速验证工具交互链路）：

```bash
# 激活环境
source .venv/bin/activate

# 1. 默认教学入口：运行 Search-R1 的 verl 路径（2 个 CPU worker）
.venv/bin/arl train 09-search-r1/verl.yaml --smoke --verl-workers 2

# 2. 等价薄入口
python 09-search-r1/train.py --smoke

# 3. 原生逐行对照路径（会在 trajectories.jsonl 中保存 token、mask、old_logp 与轮次范围）
python 09-search-r1/train.py --smoke --backend native

# 4. 独立评测（把 RUN_NAME 替换为终端输出的实际目录名）
RUN_DIR="runs/RUN_NAME"
python 09-search-r1/eval.py --checkpoint "$RUN_DIR/checkpoint-final" --limit 32
```

---

## 8. 复习精要速查卡（Cheat Sheet）

| 核心术语 / 机制 | 数学定义 / 约定 | 核心算法与工程意义 | 代码位置 |
| :--- | :--- | :--- | :--- |
| **动作与观察分离** | 动作 `mask = 1`，观察与模板 `mask = 0` | 防止把策略训成复读检索原文，同时保留上下文注意力阅读 | `rollout.py -> agent_rollout` |
| **不可微工具求导** | $`\nabla_\theta \log P_{env}(o_t \mid h_t) \equiv 0`$ | 固定检索器不进入策略梯度，无需对 BM25 求导 | `environments.py -> LocalSearch` |
| **Raw Token 追加** | 严禁对历史做 decode + re-encode | 保证多轮拼接后 `old_logp` 与新 `logp` 逐位严格对齐 | `rollout.py -> ids.extend` |
| **精确前缀打分** | 索引 `k` 的生成词对应 `old_logp[k-1]` | 多轮交织场景下准确还原采样时的旧策略概率 | `verl_backend/worker.py` · `runtime.py` |
| **有效生成分母** | $`T_i = \sum_t m_{i,t}`$ | 序列平均只除以模型生成长度，不受检索文档篇幅干扰 | `losses.py` · `verl_backend/losses.py` |

---

## 9. 新手自测：你能讲清楚这些原理吗？

在进入下一章（10 ReTool：Python 代码执行工具）之前，先不看解析检验以下四个问题：

1. **检索返回的文档从 4 个 Token 变成 40 个 Token，模型自己生成的查询和答案长度不变，训练 `mask` 里应该增加几个 `1`？**  
   *解析*：**增加 `0` 个 `1`**。文档属于外部观察，全部标记为 `mask = 0`；前向计算的上下文长度会变长，但直接参与 Policy Loss 的有效 Token 数保持不变。
2. **如果模型第一次检索已经查到了作者名字，第二次查询却依然原封不动地照抄最初问题，说明哪部分能力还没有学会？**  
   *解析*：说明模型尚未学会**基于新观察调整后续条件动作**（多跳条件决策能力缺失），只是机械地重复关键词。
3. **一条多轮检索轨迹的最终答案完全正确，我们能否据此断言这条轨迹里的每一次 `<search>` 调用都是必要且高质量的？**  
   *解析*：不能。Search-R1 默认只给终局答案打分，整条轨迹共享同一个正优势 $`A_i \gt 0`$，多余甚至跑偏的中间查询也会被连带正向鼓励；要评估交互收益，应固定题目和语料，对比 0 次、1 次与多轮检索的准确率与调用成本。
4. **把检索文档的 `mask` 设为 0 后，为什么模型依然能学会“根据文档内容回答问题”？**  
   *解析*：`mask = 0` 只是屏蔽了“预测文档文本本身”的直接损失，并没有从输入上下文中删掉文档。模型生成 `<answer>` 时通过自注意力读取文档信息，答案位置的损失梯度会顺着注意力通路回传给网络参数，从而教会模型如何利用观察作答。

---

<!-- NAV:BOTTOM:BEGIN -->
[← 上一章：08 AEPO：熵平衡的智能体策略优化](../08-aepo/TUTORIAL.md) · [全书目录](../docs/CHAPTERS.md) · [本篇目录](../docs/families/02-tools-multimodal.md) · [下一章：10 ReTool：真实执行与工具决策 →](../10-retool/TUTORIAL.md)
<!-- NAV:BOTTOM:END -->

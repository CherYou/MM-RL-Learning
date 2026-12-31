# 15｜Harness-RL：调用记录与参数分区

<!-- NAV:TOP:BEGIN -->
[← 上一章：14 TEMPO：短分支、估值与状态恢复](../14-tempo/TUTORIAL.md) · [全书目录](../docs/CHAPTERS.md) · [本篇目录](../docs/families/04-long-horizon.md) · [下一章：16 TD3：确定性策略与双 Q 稳定化 →](../16-td3/TUTORIAL.md)
<!-- NAV:TOP:END -->

[学习路线](../docs/LEARNING_PATH.md) · [ReTool：工具执行与 mask](../08-retool/TUTORIAL.md) · [运行入口](README.md)

**本章默认教学后端：verl（`verl.yaml`）；本地实现为 `central-only`（只更新中央策略，Worker 保持冻结）。** 建议先掌握最小调用结构与两类 Mask 的区别，再深入 FSDP 分片布局。

**本章学习任务：** 理解多会话、多工具 Agent 框架（Harness）中为什么不能简单把所有聊天文本拍平拼接；彻底分清**数据轴的 Token Mask**（`action` vs `args`，不重叠）与**参数轴的 Parameter Mask**（CAPO 按激活选区路由梯度，允许交集相加）；掌握 [Harness-RL 原论文](https://arxiv.org/html/2608.29641v1) 的接口账本、Session Prefix Tree、过程+终局混合优势与 CAPO 梯度投影，并顺着 `harness.py` 与 `capo.py` 走通全链路。

---

当中央 Agent 输出一次结构化工具调用 `{"action":"Calculate","args":"print(6*3)"}` 时，它其实同时做了两类性质迥异的决策：**选对工具（`action`）** 与 **写对参数（`args`）**。

如果它选对了 `Calculate`，却粗心把参数写成了 `print(6+3)` 导致最终答错，普通整轨负优势会一视同仁地把“选 `Calculate`”这个正确决策也一起压低。Harness-RL 一方面用严格的**接口账本与 Session Prefix Tree** 理清复杂调用的归属，另一方面用 **CAPO（Conflict-Aware Policy Optimization，冲突感知策略优化）** 把两类字段的梯度分别路由到对应的参数子集。

![中央调用拆成 action 与 args，沿 session 调用树记录结果，再把两类梯度投影到对应参数子集](../docs/assets/algorithms/harness-rl.png)

插图展示的是局部结构。注意两处定位：仓库实现为 **`central-only`**（不联合训练 Worker），且本章的 Harness 指运行多工具 Agent 的调度框架，**不是**评测工具 `lm-evaluation-harness`。

---

## 1. 架构对比：ReTool 型工具 GRPO vs Harness-RL

| 机制维度 | ReTool 型工具 GRPO（第 08 章） | Harness-RL（本章） | 设计动机与易混点 |
| :--- | :--- | :--- | :--- |
| **动作结构粒度** | 一段自由推理 + 代码文本 | 结构化 JSON：**`action` 字段 + `args` 字段** | 把“选什么工具”和“传什么参数”拆开归因 |
| **轨迹记录方式** | 单条线性 Token 序列 | **`CallRecord` 账本 + `(rollout, session)` Prefix Tree** | 区分不同会话与父子调用，严禁拍平重排 |
| **数据轴 Mask** | 模型生成 = `1`，观察 = `0` | 再拆 **`action_mask`** 与 **`args_mask`**（互斥不重叠） | 键名与标点不自动归属，按字符覆盖且 `action` 优先 |
| **参数更新方式** | 共享全部权重统一反传 | **CAPO**：先分别反传 `L_a / L_g`，再按参数选区投影相加 | 缓解两类信号在共享 MLP 单元上的梯度冲突 |
| **最容易混淆的概念** | 观察 `mask = 0` | **Token Mask（数据轴）≠ Parameter Mask（参数轴）** | 前者标序列位置（互斥），后者标网络权重（可重叠） |

---

## 2. 最小合法调用与接口调用账本

### 2.1 先读懂一次最小合法调用
中央 Agent 每轮返回 JSON `{"action":"Reason|Search|Calculate|Summary","args":"text"}`，例如：

```text
{"action":"Calculate","args":"print(6*3)"}
```

| 片段 | 字段归属 | 训练语义 |
| :--- | :--- | :--- |
| `Calculate` | `action_mask = 1` | 决定调用哪个工具/动作 |
| `print(6*3)` | `args_mask = 1` | 决定具体传给工具的代码或查询参数 |
| `{"action":"`、标点等 | 两类 Mask 均为 `0` | 结构模板语法，由 `structured_masks` 按字符覆盖排除 |
| Worker 返回的 `18` | `observation`（`mask = 0`） | 冻结工具输出，只作后续上下文条件 |

### 2.2 为什么不能把多会话聊天拍平？（`CallRecord` & `prefix_trees`）
在复杂 Agent 框架中，一次任务可能包含中央调度会话、多个子任务 Worker 会话、上下文重写与多次调用：
* **Session** 是一段拥有独立上下文的会话；**Call** 是一次真实模型调用；**Parent** 记录父调用 ID；
* **相同文本出现在两个不同 Session 里，不代表同一个模型状态**，绝不能只按字符串去重合并；
* `CallRecord` 为每次真实调用保存 `rollout_id / session_id / call_id / parent_call_id`、精确 `token_in / token_out`、采样 `rollout_logprobs`、两类字段 Mask 与奖惩；
* `prefix_trees` 按 `(rollout_id, session_id)` 构建 **Token Trie（前缀树）**——它只是用于共享公共前缀节点的数据结构，绝不跨 Session 合并，也不会因为两次调用输出文字相同就删掉其中一条记录。

---

## 3. 核心数学：混合优势、分字段 Loss 与 CAPO 梯度投影

### 积木一：终局 Artifact 奖励 + 过程奖励的混合优势
本地终局奖励定义为**有效 Summary 产物指示 × 答案 Token-F1**（先要求按接口产出 `Summary` 再算 F1，防止模型吐出碎片词蒙混过关）。同题组内标准化终局奖励得 $`A_i^{out}`$；对同一调用轮次的候选，将有效工具调用的过程奖励（`Search / Calculate` 未报错且有结果记 `1.0`）组内标准化得 $`A_{i,k}^{proc}`$（单候选或无方差时为 `0`），按系数 $`c_p`$（默认 `0.1`）合成：

```math
A_{i,k} = A_i^{out} + c_p\, A_{i,k}^{proc}
```

### 积木二：按字段分开聚合的裁剪损失 $`L_a`$ 与 $`L_g`$
令 $`m^a, m^g`$ 分别为互斥的 `action` 与 `args` Token Mask，$`C_{i,t} = \min\bigl(r_{i,t} A_{i,k(t)},\; \mathrm{clip}(r_{i,t}, 1-\epsilon_l, 1+\epsilon_h) A_{i,k(t)}\bigr)`$ 为单 Token 裁剪代理收益。两类字段各自按全局有效字段 Token 数分别归约：

```math
L_a(\theta) = -\frac{\sum_{i,t} m_{i,t}^a\, C_{i,t}}{\sum_{i,t} m_{i,t}^a}, \qquad
L_g(\theta) = -\frac{\sum_{i,t} m_{i,t}^g\, C_{i,t}}{\sum_{i,t} m_{i,t}^g}
```

### 积木三：CAPO 参数轴梯度投影（先分别反传，再按选区相加）
设通过成功 Probing 轨迹按 MLP 正激活比例选出的参数掩码为 $`M_a, M_g \in \{0, 1\}^{|\theta|}`$（允许重叠！交集单元同时响应两类决策；选区外参数冻结）。CAPO 分别对 $`L_a`$ 与 $`L_g`$ 求梯度，再按参数选区投影合成最终更新梯度：

```math
g = M_a \odot \nabla_\theta L_a + M_g \odot \nabla_\theta L_g
```

> [!IMPORTANT]
> **为什么不能把 `L_a + L_g` 直接相加后只屏蔽一次？**  
> 因为“先分别屏蔽再相加”与“先相加再按并集屏蔽”在数学上**完全不等价**！下面的四参数手算一眼就能看穿。

---

## 4. 全链路手算：三组核心场景追踪

### 场景一：四参数 CAPO 梯度投影（正确路由 vs 错误合并）
设某层只有 4 个参数，分别反传得到 $`g_a = [1, 2, 3, 4]`$、$`g_g = [10, 20, 30, 40]`$，参数选区 $`M_a = [1, 1, 0, 0]`$、$`M_g = [0, 1, 1, 0]`$：

| 参数下标 | 所属选区 | $`g_a`$ | $`g_g`$ | **正确 CAPO：$`M_a\odot g_a + M_g\odot g_g`$** | 错误做法：$`(M_a \cup M_g)\odot (g_a + g_g)`$ |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **0** | 仅 `action` 区 | `1` | `10` | **`1`**（隔离 `args` 冲突！） | `11`（被 `args` 污染！） |
| **1** | **交集共享区** | `2` | `20` | **`2 + 20 = 22`**（双梯度相加） | `22` |
| **2** | 仅 `args` 区 | `3` | `30` | **`30`**（隔离 `action` 冲突！） | `33`（被 `action` 污染！） |
| **3** | 选区外（冻结） | `4` | `40` | **`0`**（严禁更新） | `0` |

合成梯度为 **`g = [1, 22, 30, 0]`**。同时注意：数据轴的 `action_mask` 与 `args_mask` 严格互斥不重叠，与参数轴 $`M_a, M_g`$ 允许存在交集（参数 1）毫无矛盾！

### 场景二：边界 Token 跨引号时的 `structured_masks` 切分规则
由于 BPE 分词器经常把引号与字段值拼成同一个 Token（例如 `":"Calculate"`），`structured_masks` 在原始 `output_ids` 上通过前缀解码获取单调字符区间 `[start, end)`，按字符重叠判定归属，并规定 **`action` 优先于 `args`**，确保每个生成 Token 最多只进入一个字段 Mask，不重分词、不丢边界。

### 场景三：冻结参数防“隐性漂移”检验
对于上表里的**参数 3**（选区外），即使单步梯度 `g[3] == 0`，在 AdamW 优化器中，**旧的一阶动量（momentum）和权重衰减（weight decay）仍然可能悄悄改写它的权重！** 因此验证 CAPO 分区是否真正冻结时，不能只断言 `param.grad == 0`，必须直接比较优化器步进前后的**实际参数差值**！

---

## 5. 顺着真实代码读一遍

按“接口捕获 → 字段掩码与前缀树 → 混合优势 → CAPO 路由与 FSDP 分片”四步读代码：

| 文件位置 | 核心函数 / 类 | 职责与阅读重点 |
| :--- | :--- | :--- |
| [src/agentic_rl/harness.py](../src/agentic_rl/harness.py) | `CallRecord` · `structured_masks` · `prefix_trees` · `harness_rollout` · `assign_advantages` · `CAPORouter` | 完整接口记录、字符重叠掩码、中央调度冻结 Worker、MLP 正激活 Probing 与路由 |
| [src/agentic_rl/verl_backend/capo.py](../src/agentic_rl/verl_backend/capo.py) | `PartitionBank` | 将逻辑参数选区精准映射到分布式 FSDP 本地 shard（分片）布局 |
| [src/agentic_rl/verl_backend/actor.py](../src/agentic_rl/verl_backend/actor.py) | `LabPPOActor` | 分别执行 `action` 与 `args` 两次反传，按 shard 掩码合并投影梯度并保护未选参数 |

### 核心代码片段 1：不重分词的字符重叠字段掩码（[harness.py](../src/agentic_rl/harness.py)）
```python
def structured_masks(tokenizer, output_ids):
    text = tokenizer.decode(output_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    action = re.search(r'"action"\s*:\s*"([^"\\]*)"', text)
    args = re.search(r'"args"\s*:\s*"((?:[^"\\]|\\.)*)"', text)
    am, gm = [0.0] * len(output_ids), [0.0] * len(output_ids)
    start = 0
    for i, end in enumerate(ends):
        end = max(start, end)
        if action and start < action.end(1) and end > action.start(1):
            am[i] = 1.0          # action 优先，保证与 args 互斥
        elif args and start < args.end(1) and end > args.start(1):
            gm[i] = 1.0
        start = end
    return am, gm
```

### 核心代码片段 2：CAPO 分开反传与梯度合成概念流
```python
ga = gradient(action_loss)
gg = gradient(args_loss)
combined = action_parameter_mask * ga + args_parameter_mask * gg
optimizer.step_with(combined)  # 同时保护选区外参数不受动量与 weight decay 影响
```
在 **FSDP（Fully Sharded Data Parallel）** 环境下，参数被切分到多张卡的本地 shard 上，必须通过 `PartitionBank` 使用对应本卡 shard 的掩码切片，绝不能拿全局参数索引直接切本地分片。

---

## 6. 动手实验与 FSDP 校验命令

```bash
# 激活环境
source .venv/bin/activate

# 1. 默认教学入口：运行 Harness-RL 的 verl 路径（2 个 CPU worker，central-only）
.venv/bin/arl train 15-harness-rl/verl.yaml --smoke --verl-workers 2

# 2. 等价薄入口
python 15-harness-rl/train.py --smoke

# 3. 原生对照路径
python 15-harness-rl/train.py --smoke --backend native

# 4. 校验 FSDP 分片下选区内更新、选区外严格不变与跨 rank 权重一致性
python scripts/check_verl_fsdp.py

# 5. 独立评测（把 RUN_NAME 替换为终端输出的实际目录名）
RUN_DIR="runs/RUN_NAME"
python 15-harness-rl/eval.py --checkpoint "$RUN_DIR/checkpoint-final" --limit 32
```

注意：随机初始化的小模型在 `--smoke` 中可能连合法 JSON 都输出不了，此时 `action_mask` / `args_mask` 全零导致无有效字段梯度属于正常现象；正式评估请同时统计**合法 JSON 调用率、过程工具成功率与最终 Summary Token-F1**。

---

## 7. 实战四大陷阱

1. **陷阱一：把 Token Mask 和 Parameter Mask 混为一谈**  
   数据轴的 `action_mask / args_mask` 决定每个输出 Token 算进哪个 Loss（严格互斥）；参数轴的 `M_a / M_g` 决定每个 MLP 权重接收哪个梯度（允许交集相加）。
2. **陷阱二：只查 `grad == 0`，忽略 AdamW 动量与 Weight Decay**  
   未选区参数若仍挂载在带权重衰减的优化器里，即便梯度清零也会逐轮衰减漂移；务必比对优化步前后的实际权重差值。
3. **陷阱三：在自定义模型上把 CAPO 直接叠加到任意 LoRA 结构**  
   当前本地 `CAPORouter` 明确针对 MLP 展开/投影单元做激活选区，不支持直接套用到任意 LoRA 分区（见 `trainers.py` 与 `worker.py` 校验）。
4. **陷阱四：把中央策略提升误当成 Worker 也被训练了**  
   本仓库采用 `central-only` 设定，检索与 Python 计算 Worker 始终冻结，其输出只作 `mask = 0` 的观察条件。

---

## 8. 复习精要速查卡（Cheat Sheet）

| 核心术语 / 机制 | 数学定义 / 工程约定 | 核心算法与工程意义 | 代码位置 |
| :--- | :--- | :--- | :--- |
| **接口账本 `CallRecord`** | `rollout / session / call / parent` + 精确 Token 与 Mask | 还原复杂多会话调用的精确上下文与归属 | `harness.py -> CallRecord` |
| **Session Prefix Tree** | 按 `(rollout_id, session_id)` 建 Token Trie | 仅共享公共前缀节点，永不跨 Session 合并或丢弃记录 | `harness.py -> prefix_trees` |
| **数据轴字段 Mask** | `action_mask` 与 `args_mask` 互斥（`action` 优先） | 分别聚合 `L_a` 与 `L_g`，排除 JSON 键名与标点 | `harness.py -> structured_masks` |
| **混合优势 $`A_{i,k}`$** | $`A_i^{out} + c_p A_{i,k}^{proc}`$（默认 $`c_p = 0.1`$） | 融合终局 Summary F1 与同轮次过程工具成功信号 | `harness.py -> assign_advantages` |
| **参数轴 CAPO 投影** | $`g = M_a\odot\nabla_\theta L_a + M_g\odot\nabla_\theta L_g`$ | 隔离 `action` 与 `args` 冲突梯度，交集相加，区外冻结 | `harness.py` · `verl_backend/capo.py` |

---

## 9. 新手自测：你能讲清楚这些原理吗？

在进入全书最后一篇（「控制与离线」篇，16 TD3）之前，先不看解析检验以下四个问题：

1. **在 CAPO 中，某个参数同时位于 `action` 选区和 `args` 选区（交集），它最终应该只保留其中一项梯度，还是两项梯度相加？**  
   *解析*：**两项梯度相加**（`M_a * g_a + M_g * g_g`）。交集单元对两类字段均有较强激活，接收两路梯度之和；若要完全物理隔离，属于另一种互斥选区策略。
2. **如果某个参数不在 `action` 选区、但在 `args` 选区，它应该接收哪一项梯度？**  
   *解析*：**只接收 `args` 的梯度**（`g_g`），完全屏蔽 `action` 的梯度（`g_a`），避免工具选择信号干扰参数编写能力。
3. **两段完全相同的回答文字分别出现在 Session A 和 Session B 中，构建前缀树时能不能仅凭字符串相同把它们去重合并？**  
   *解析*：**不能**。不同 Session 对应不同的上下文条件与调用身份；`prefix_trees` 严格按 `(rollout_id, session_id)` 分树，即便同一 Session 内重复生成相同内容，也必须保留各自的调用记录与奖励。
4. **如果中央策略训练后在多步工具任务上成功率大幅提升，是否说明底层的检索和计算 Worker 模型也被联合训练变强了？**  
   *解析*：**不说明**。本仓库 Harness-RL 为 `central-only` 实现，Worker 始终保持冻结，所有提升均来自中央策略更合理的调度决策（`action`）与更准确的参数构造（`args`）。

---

**延伸资料：** 接口轨迹构造、Session Prefix Tree 与 CAPO 详见 [Harness-RL 原论文](https://arxiv.org/html/2608.29641v1)；FSDP 分片下的参数选区校验可参考 [scripts/check_verl_fsdp.py](../scripts/check_verl_fsdp.py)。

<!-- NAV:BOTTOM:BEGIN -->
[← 上一章：14 TEMPO：短分支、估值与状态恢复](../14-tempo/TUTORIAL.md) · [全书目录](../docs/CHAPTERS.md) · [本篇目录](../docs/families/04-long-horizon.md) · [下一章：16 TD3：确定性策略与双 Q 稳定化 →](../16-td3/TUTORIAL.md)
<!-- NAV:BOTTOM:END -->

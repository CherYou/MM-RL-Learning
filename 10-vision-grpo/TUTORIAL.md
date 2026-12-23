# 10｜Vision-GRPO：图像条件下的策略学习

<!-- NAV:TOP:BEGIN -->
[← 上一章：09 ALFWorld：有状态环境中的策略学习](../09-alfworld/TUTORIAL.md) · [全书目录](../docs/CHAPTERS.md) · [本篇目录](../docs/families/02-tools-multimodal.md) · [下一章：11 General OPD：学生采样与教师反馈 →](../11-general-opd/TUTORIAL.md)
<!-- NAV:TOP:END -->

[学习路线](../docs/LEARNING_PATH.md) · [GRPO 基础](../03-grpo/TUTORIAL.md) · [数据准备](../docs/DATA.md) · [运行入口](README.md)

**本章默认教学后端：verl + Transformers VLM（`verl.yaml`）。** 请先记住核心定位：**Vision-GRPO 不是一种取代 GRPO 的全新 Loss，核心变化在于条件输入身份从纯文字扩展为图文对 $`(x, I)`$。**

**本章学习任务：** 掌握视觉语言模型（VLM）接入 GRPO 时的“两层验证法”（先证 L1 图像链路真连通，再测 L2 图文解题能力）；厘清“图像位 `mask = 0`”与“视觉编码器冻结”两个独立开关的本质区别；理解视觉占位 Token 屏蔽与 `0 × (-inf) = NaN` 的数值防护，并顺着 `models.py`、`rollout.py`、`protocol.py`、`actor.py` 走通多模态 `extras` 传递全链。

---

一道几何题的题干可能只写着“求图中角 A 的度数”，而另两个角 `50°` 和 `60°` 全画在配图里。如果训练代码只把图片文件名拼进了 Prompt 却没把解码后的像素张量送进模型，哪怕训练 Loss 曲线看起来再平滑，模型也没有在学习“看图解题”。

![图像和问题共同进入视觉语言模型，同一条件下采样回答并进行组内更新](../docs/assets/algorithms/vision-grpo.png)

图中四条回答来自**同一个 VLM 策略**在同一图文条件下的 4 次采样，并非训练四套权重。同时注意边界：本章的图像几何问答（GeoQA）训练的是图文条件文本策略，**不等于**完整的 VLA 机器人控制（差距说明见 [LEARNING_PATH.md](../docs/LEARNING_PATH.md)）。

---

## 1. 架构对比：纯文字 GRPO vs Vision-GRPO

| 机制维度 | 纯文字 GRPO（第 03 章） | Vision-GRPO（本章） | 工程关注重点 |
| :--- | :--- | :--- | :--- |
| **策略条件输入** | 仅问题文本 $`x`$ | **图文对 $`(x, I)`$ + processor 元数据 `extras`** | 必须传解码像素张量与网格元数据，而非图片路径字符串 |
| **同组一致性** | 同题文字 $`x`$ | **同题文字 $`x`$ + 同一张图片 $`I`$** | 同题配不同图属于不同条件，绝不能混进同一组标准化 |
| **old / current / ref 对齐** | 文字 Token ID 对齐即可 | **必须看到完全相同的视觉输入 `extras`** | 采样带图、更新丢图会导致重要性比率 $`r_{i,t}`$ 彻底失真 |
| **梯度反向传播** | 沿语言模型 logits 回传 | **可经回答 logits → 视觉特征 → 可训练视觉模块** | 没有“预测图片 Token”的直接损失，视觉分支依然能收到梯度 |
| **`mask` vs 冻结** | 较少混淆 | **图像占位 `mask = 0` ≠ 视觉编码器参数冻结** | `mask` 管损失目标位置，`requires_grad` 管参数是否更新 |
| **特殊输出协议** | 常规词表生成 | **生成与评分双侧屏蔽图像/视频占位 Token** | 防止随机小模型吐出 `<image>`，同时防范 `0 × (-inf) = NaN` |

---

## 2. 两层验证框架：先证明“图进来了”，再谈“学会看图”

多模态强化学习最怕“盲人摸象”——模型靠背诵文字选项规律也能拿到一定分数。因此必须把验证严格拆成两层：

| 验证层级 | 具体做法 | 能证明什么 | 不能证明什么 |
| :--- | :--- | :--- | :--- |
| **L1：输入链路连通性** | 固定问题文字与候选答案，**只替换图片或将图片置零**，观察同一回答的 `logprob` 是否变化；检查视觉分支梯度是否非零 | 图像像素真实进入了前向计算并影响打分与反传 | 模型已经真正“看懂”了几何题意 |
| **L2：图文解题能力** | 在与训练集严格隔离的独立 GeoQA 测试集上自由生成并评测正确率（对照原图 / 换图 / 黑图） | 图像条件策略的解题能力确实提升了 | 论文级大规模 VLM 复现分数 |

---

## 3. 从图像像素到策略梯度：三大核心积木

### 积木一：图像条件与 Processor 元数据
一个现代 VLM 通常由三部分组成：**视觉编码器（Vision Encoder）**、**视觉-语言投影/融合模块（Projector）**以及**语言模型解码器（LLM）**。外部图片先由 `processor`（预处理器，不是奖励模型）转换为模型所需的像素张量 `pixel_values` 及结构元数据（如 Qwen2.5-VL 的 `image_grid_thw` 网格信息），与文本 `input_ids` 绑定。

条件策略写作：

```math
\pi_\theta\bigl(y_t \mid x,\; I,\; y_{1:t-1}\bigr)
```

其中 $`I`$ 是解码后的像素张量及配套元数据。不同 VLM 架构的图像占位符与网格切分协议各不相同（可分别对照 [LLaVA 官方文档](https://huggingface.co/docs/transformers/model_doc/llava) 与 [Qwen2.5-VL 官方文档](https://huggingface.co/docs/transformers/model_doc/qwen2_5_vl)），绝不能混用。

### 积木二：图文同组 GRPO 损失与视觉反向传播链路
对同一个图文条件 $`(x, I)`$ 采样 $`G`$ 条文字回答，按最终答案（如 GeoQA 的正确选项或数值）打分得到终局奖励 $`R_i`$ 与组内优势 $`A_i = (R_i - \bar R)/(\sigma_R + 10^{-4})`$。当前策略与采样旧策略的重要性比率为：

```math
r_{i,t} = \exp\Bigl(\log\pi_\theta(y_{i,t} \mid x, I, y_{i,1:t-1}) - \log\pi_{old}(y_{i,t} \mid x, I, y_{i,1:t-1})\Bigr)
```

代入本仓库的序列平均裁剪目标（$`m_{i,t} = 1`$ 仅覆盖模型生成的文字回答 Token，$`T_i = \sum_t m_{i,t}`$）：

```math
L_{Vision\text{-}GRPO}(\theta) = -\frac{1}{B}\sum_{i=1}^{B} \frac{1}{T_i}\sum_{t} m_{i,t} \min\left(r_{i,t} A_i,\; \mathrm{clip}(r_{i,t}, 1-\epsilon_l, 1+\epsilon_h) A_i\right)
```

**关键澄清：为什么图像占位 Token 的 `mask = 0`，视觉编码器却依然能收到梯度？**  
用链式法则一眼看透——设视觉分支提取的特征为 $`h_{vis} = f_{\theta_{vis}}(I)`$，文字回答的对数概率 $`\ell_t = \log\pi_\theta(y_t \mid x, h_{vis}, y_{1:t-1})`$ 显式依赖 $`h_{vis}`$，因此：

```math
\frac{\partial L}{\partial \theta_{vis}} = \sum_{t:\, m_t=1} \frac{\partial L}{\partial \ell_t} \cdot \frac{\partial \ell_t}{\partial h_{vis}} \cdot \frac{\partial h_{vis}}{\partial \theta_{vis}}
```

* **`mask = 0`** 只是告诉损失函数“不要把图像占位符本身当成语言预测目标”；
* **是否冻结视觉编码器** 由参数本身的 `requires_grad` 控制。未冻结时，文字答案的梯度顺着上式回传到视觉参数；显式冻结时，视觉特征依然参与前向读图，只是不更新视觉权重。两道开关完全正交！

### 积木三：视觉占位 Token 屏蔽与 `0 × (-inf) = NaN` 防护
VLM 会在输入 `input_ids` 中插入特殊的图像/视频占位 Token（如 `<image>`，对应 `image_token_index` / `image_token_id` / `video_token_id`）。它们只属于**输入协议**，绝不应在回答阶段被模型生成出来。因此仓库在生成与评分两侧做同步处理：
1. **生成侧**：调用 `generate(..., suppress_tokens=self.blocked_output_ids)` 禁止采样这些特殊 Token；
2. **评分侧**：在 `log_softmax` 之前把 `logits[:, self.blocked_output_ids] = -torch.inf`，确保评分分布与采样分布严格一致；
3. **NaN 防护**：因为前缀 Prompt 里真实存在 `<image>` 占位符，对整条序列做 `gather` 时，这些前缀位置的 `logp` 会正好等于 **`-inf`**！在 IEEE-754 浮点规则下，直接算 `(-inf) * 0.0` 会产生 **`NaN`** 并污染整批 Loss！因此必须在掩码聚合之前先用 `torch.where(active, logp, torch.zeros_like(logp))` 将非训练位置清零。

---

## 4. 全链路手算：三组核心场景追踪

### 场景一：L1 替图敏感性检验（锐角图 vs 钝角图）
固定题干“图中角 A 是多少度？”与待评答案 `70°`，只替换输入图片 $`I`$：
* **原图 $`I_1`$**（另两角 50°、60°）：模型给出答案 `70°` 的对数概率 $`\ell(I_1) = -0.35`$；
* **换图 $`I_2`$**（另两角 30°、40°）或全零黑图：模型给出同一文本 `70°` 的对数概率 $`\ell(I_2) = -2.10`$；
* **差值**：$`|\ell(I_1) - \ell(I_2)| = 1.75 \gt 0`$ → 通过 L1 检查，证明像素真实参与了前向打分。若差值严格为 `0.0000`，立刻排查图像张量是否根本没传进模型。

### 场景二：DataProto 丢图导致 Ratio 失真的数值反例
假设模型权重**一步都还没更新**（理论上重要性比率应当严格等于 **`1.000`**）：
* Rollout 采样时正确传入原图 $`I_1`$，记录下 `old_logp = -0.40`；
* Actor 更新前向打分时，如果 `DataProto` 漏传了 `pixel_values`（相当于蒙眼盲猜），算出当前 `logp = -1.60`；
* 此时计算出的比率为：

```math
r = \exp\bigl(-1.60 - (-0.40)\bigr) = e^{-1.20} \approx \mathbf{0.301}
```

参数纹丝未动，比率却直接跌破裁剪下界 `0.80`！这说明采样与更新两侧**条件分布错位**，整个策略更新彻底失去意义。

### 场景三：`0 × (-inf) = NaN` 的现场追踪（tiny LLaVA 的 4 个 `<image>` 位置）
本地 `--smoke` 使用微型 LLaVA（`16×16` 像素、`patch_size = 8` → `2 × 2 = 4` 个视觉 patch），输入序列最前面固定拼接 4 个 `<image>` 占位 Token（`mask = 0`）：
* 执行 `logits[:, blocked_output_ids] = -inf` 后，前缀里对应 `<image>` 目标位置的 `logp` 为 **`-inf`**；
* **错误写法**（直接 `logp * mask`）：位置 `0..3` 触发 `(-inf) * 0.0 = NaN`，求和后整条轨迹的 `loss` 瞬间变成 `NaN`；
* **正确写法**（先 `torch.where(active, logp, 0.0)` 再聚合）：位置 `0..3` 安全置为 `0.0`，有效文字回答位置正常保留有限对数概率并反传。

---

## 5. 顺着真实代码读一遍（多模态条件链的四个检查点）

确保图像条件在“预处理 → 采样保存 → 分布式打包 → Actor 复评”四个环节一环不掉：

| 检查点 | 文件位置 | 核心函数 / 类 | 核对要点 |
| :---: | :--- | :--- | :--- |
| **1. 读图与预处理** | [src/agentic_rl/models.py](../src/agentic_rl/models.py) | `VisionPolicy.prompt` | 打开真实图片并调用 `processor`（tiny 路径使用真实微型 LLaVA + `16×16` 像素） |
| **2. 采样绑定** | [src/agentic_rl/rollout.py](../src/agentic_rl/rollout.py) | `single_rollout` | 将返回的 `extras`（含 `pixel_values` 等）原样保存在 `Sample.extras` |
| **3. 分布式分发** | [src/agentic_rl/verl_backend/protocol.py](../src/agentic_rl/verl_backend/protocol.py) | `pack` | 将多模态 `extras` 随 `DataProto` 一起打包分发，绝不能只传 `input_ids` |
| **4. 复评打分** | [src/agentic_rl/verl_backend/actor.py](../src/agentic_rl/verl_backend/actor.py) | `LabPPOActor.forward_data` | Actor 更新前向时重新带入同一份像素与网格元数据打分 |

### 核心代码片段 1：双路径 `VisionPolicy.prompt`（[models.py](../src/agentic_rl/models.py)）
```python
with Image.open(image_path) as file:
    picture = file.convert("RGB")
if self.processor is None:
    # 离线 CPU tiny LLaVA 路径：4 个 <image> 占位符 + 16x16 RGB 像素张量
    ids = [self.image_id] * 4 + self.encode(system + "\n" + text + "\nAssistant: ")
    pixels = torch.tensor(np.asarray(picture.resize((16, 16))).copy(), dtype=torch.float32).permute(2, 0, 1)[None] / 255
    return ids, {"pixel_values": pixels.to(self.device)}

# 生产 VLM 路径（如 Qwen2.5-VL）：同时返回 input_ids 与 pixel_values / image_grid_thw 等 extras
rendered = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
inputs = self.processor(text=[rendered], images=[picture], return_tensors="pt").to(self.device)
return inputs.pop("input_ids")[0].tolist(), {k: v for k, v in inputs.items() if k != "attention_mask"}
```

### 核心代码片段 2：双侧占位 Token 屏蔽与 `torch.where` 防护（[models.py](../src/agentic_rl/models.py)）
```python
# 1) 生成侧：禁止采样图像/视频占位 Token
out = self.lm.generate(
    input_ids=ids, attention_mask=torch.ones_like(ids),
    suppress_tokens=self.blocked_output_ids, **(extras or {}),
)

# 2) 评分侧：同步置 -inf，并在掩码聚合前用 torch.where 清零非训练位置，杜绝 0 * (-inf) = NaN
logits = out.logits[0, :-1].float().clone()
logits[:, self.blocked_output_ids] = -torch.inf
logp = logits.log_softmax(-1).gather(-1, ids[0, 1:, None]).squeeze(-1)
active = torch.tensor(s.mask[1:], device=self.device).bool()
outputs.append(torch.where(active, logp, torch.zeros_like(logp)))
```

---

## 6. 动手实验与校验命令

`--smoke` 在 CPU 上运行随机初始化的微型 LLaVA，专门用于验证像素链路、视觉分支梯度与检查点重载；常规配置 [config.yaml](config.yaml) 使用 `Qwen/Qwen2.5-VL-3B-Instruct` 与 [GeoQA 数据集](https://huggingface.co/datasets/hz2475/geoQA)（保留官方划分 `train = 3503, test = 759`，`dev` 未混入）：

```bash
# 激活环境
source .venv/bin/activate

# 1. 默认教学入口：运行 Vision-GRPO 的 verl 路径（2 个 CPU worker）
.venv/bin/arl train 10-vision-grpo/verl.yaml --smoke --verl-workers 2

# 2. 等价薄入口
python 10-vision-grpo/train.py --smoke

# 3. 原生逐行对照路径（可在 trajectories.jsonl 查看 token、mask 与 old_logp）
python 10-vision-grpo/train.py --smoke --backend native

# 4. 独立评测（把 RUN_NAME 替换为终端输出的实际目录名）
RUN_DIR="runs/RUN_NAME"
python 10-vision-grpo/eval.py --checkpoint "$RUN_DIR/checkpoint-final" --limit 32
```

**推荐消融实验**：在相同的 GeoQA 测试题上，分别对照**原图 / 替换无关图 / 全零黑图**三组输入的正确率与平均 `logprob`，即可清晰区分“真看图解题”与“纯靠文本猜选项”。

---

## 7. 实战四大陷阱

1. **陷阱一：采样带图、更新丢图（`extras` 断链）**  
   如场景二所算，只要 `pixel_values` 或 `image_grid_thw` 在 `DataProto` 打包或 microbatch 切分时丢失，就会让 `logp` 与 `old_logp` 条件错位，导致 `policy/ratio` 异常飙升或暴跌。
2. **陷阱二：只在生成侧禁用了 `<image>`，评分侧忘了同步置 `-inf`**  
   两边词表支撑集不一致会引入系统性的对数概率偏差，破坏重要性采样的精确对齐。
3. **陷阱三：以为“有 mask 乘 0 就万事大吉”，未先处理 `-inf`**  
   遇到 `-inf * 0.0` 直接炸出 `NaN`，务必先用 `torch.where` 在乘法之前清理非训练位置。
4. **陷阱四：准确率不涨时不区分“没读到图”和“读到图但答错”**  
   遇到瓶颈时，先做 L1 替图 `logprob` 检验与视觉分支梯度范数检查，定位问题究竟出在输入管线还是策略能力本身。

---

## 8. 复习精要速查卡（Cheat Sheet）

| 核心术语 / 机制 | 数学定义 / 工程约定 | 核心算法与工程意义 | 代码位置 |
| :--- | :--- | :--- | :--- |
| **图文条件策略** | $`\pi_\theta(y_t \mid x, I, y_{1:t-1})`$ | 策略以真实像素张量与网格元数据为条件，而非文件名 | `models.py -> VisionPolicy.prompt` |
| **L1 vs L2 验证** | L1：替图看 `logprob`；L2：独立测试集看正确率 | 先证实像素链路连通，再评估视觉推理能力 | `tests/test_mechanisms.py` · `eval.py` |
| **视觉梯度回传** | $`\partial L/\partial\theta_{vis} = \sum (\partial L/\partial\ell_t)(\partial\ell_t/\partial h_{vis})(\partial h_{vis}/\partial\theta_{vis})`$ | 图像位 `mask = 0` 不阻断视觉编码器接收梯度 | `models.py` · `actor.py` |
| **占位符双侧屏蔽** | `suppress_tokens` + `logits[:, blocked] = -inf` | 保持生成与评分分布一致，阻止输出协议占位符 | `models.py -> generate / score` |
| **NaN 数值防护** | `torch.where(active, logp, 0.0)` | 杜绝非训练占位位置的 `0 × (-inf) = NaN` | `models.py -> VisionPolicy.score` |

---

## 9. 新手自测：你能讲清楚这些原理吗？

在进入下一篇（「蒸馏与应用」篇，11 General OPD）之前，先不看解析检验以下四个问题：

1. **文本和图片都完全相同，只在 `DataProto` 传输给 Actor 时漏掉了 `pixel_values`，保存下来的 `old_logp` 还能与训练时的 `current_logp` 算比率吗？**  
   *解析*：**不能**。`old_logp` 是在有图条件 $`(x, I)`$ 下算出的，而漏图后的 `current_logp` 对应无图条件 $`(x)`$，两者条件分布不同，算出的比率即使权重未更新也会严重偏离 `1.0`。
2. **如果我们在配置里把视觉编码器的参数全部冻结（`requires_grad = False`），是不是意味着模型在推理和训练时就“没有看图”了？**  
   *解析*：**不是**。冻结参数只控制是否更新视觉编码器的权重，并不阻止图像像素进入前向计算产生视觉特征；语言模型与投影层依然会读取视觉特征来决定回答概率。
3. **同一道文字题的 4 条候选回答，不小心分别配了 4 张不同的图片，它们的终局奖励还能直接放进同一组做 GRPO 组内标准化吗？**  
   *解析*：**不应如此**。同题文字配不同图片属于 4 道完全不同的图文条件问题（难度与正确答案都可能不同），混在一起求均值和标准差会破坏组相对优势的公平基准。
4. **为什么在 `VisionPolicy.score` 中已经有了 `mask`，还必须在乘以 `mask` 之前额外写一行 `torch.where(active, logp, 0.0)`？**  
   *解析*：因为评分侧把 `<image>` 等占位 Token 的 logits 设成了 `-inf`，而输入前缀里恰好包含这些占位符，导致对应位置的 `logp` 为 `-inf`。直接用浮点乘法算 `(-inf) * 0.0` 会产生 `NaN` 污染整个 Loss，必须先用 `torch.where` 将非训练位置清零。

---

**延伸资料：** 生产路径的 Qwen2.5-VL 处理器与多模态接口详见 [Qwen2.5-VL 官方文档](https://huggingface.co/docs/transformers/model_doc/qwen2_5_vl)，离线 tiny 路径的 LLaVA 架构详见 [LLaVA 官方文档](https://huggingface.co/docs/transformers/model_doc/llava)。不同 VLM 的图像网格、尺寸与占位符约定不可混用。

<!-- NAV:BOTTOM:BEGIN -->
[← 上一章：09 ALFWorld：有状态环境中的策略学习](../09-alfworld/TUTORIAL.md) · [全书目录](../docs/CHAPTERS.md) · [本篇目录](../docs/families/02-tools-multimodal.md) · [下一章：11 General OPD：学生采样与教师反馈 →](../11-general-opd/TUTORIAL.md)
<!-- NAV:BOTTOM:END -->

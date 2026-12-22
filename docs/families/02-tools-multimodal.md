# 第三篇：工具、环境与多模态

这些章节都在研究策略如何利用外部信息。检索返回文档，代码工具返回计算结果，环境返回新的观察，视觉模型还要读取图片。跟踪这些输入从哪里来、有没有进入策略损失，就能把它们与基础 GRPO 联系起来。

## 本篇章节

| 章号 | 教程 | 与基础 GRPO 相比 |
| ---: | --- | --- |
| 07 | [Search-R1](../../07-search-r1/TUTORIAL.md) | 检索观察 + mask；轨迹字段 |
| 08 | [ReTool](../../08-retool/TUTORIAL.md) | 真实 Python 执行；观察≠奖励 |
| 09 | [ALFWorld](../../09-alfworld/TUTORIAL.md) | 环境状态账本；独立 env 实例 |
| 10 | [Vision-GRPO](../../10-vision-grpo/TUTORIAL.md) | 图文条件；L1 链路 vs L2 能力 |

默认后端均为 **verl**（各章 `verl.yaml`）。

完整非工具 DAPO 见 [04 DAPO](../../04-dapo/TUTORIAL.md)（策略优化篇）。

## 实现字段提示

教学中的“轨迹字段账本”与代码中的 `Sample` / 日志键并不总同名。概念名 → 对象字段 → 日志键的映射以源码为准（见 Search-R1/ReTool 章与 [CONTRIBUTING](../../CONTRIBUTING.md)）；不要在日志里找不存在的键。

## 交叉入口

- [AgentOPSD](../../13-agentopsd/TUTORIAL.md) 主归属在[蒸馏篇](03-distillation.md)，但需要本篇 ALFWorld 与 GRPO 背景。
- [Harness-RL](../../15-harness-rl/TUTORIAL.md) / [TEMPO](../../14-tempo/TUTORIAL.md) 在[长程篇](04-long-horizon.md)。

---

[全书目录](../CHAPTERS.md) · [学习路线](../LEARNING_PATH.md)

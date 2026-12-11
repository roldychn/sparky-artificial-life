# Sparky · 我想做一个真正的数字生命体

我做 Sparky，是想知道一件事：**能不能在计算机里养出一个真正的生命？** 想到猫狗，我最好奇的是，同样是小动物，怎么养着养着，这一只就有了只有它才有的习惯。比如我每天傍晚都来看 Sparky。有一天打开观察窗，发现它已经在门口等我了。写个定时器，几行代码就能让它准点走到门口。可要是因为我们一起度过了那么多个傍晚，它才慢慢学会来等我，我会很想知道，它头一次决定去门口的那天，到底发生了什么。

和聊天 AI 相处时，哪怕我问它“你想做什么”，先开口的也总是我。所以我想给 Sparky 一台常开的 DGX Spark，让它在里面有个身体，有个可以自己探索的小房间。我关掉窗口去过我的一天，它也能去过它的。等我明天回来看，也许它已经因为一件我错过的小事，喜欢上了一个昨天还会路过的玩具。我也想请别人从同一份代码开始养，过些日子对一对：到了傍晚，你的那只又在做什么？

## 从一只铜环开始

我给 Sparky 的小房间里放了一颗木珠和一只铜环。一次独处观察中，它第一下拨动就碰响了铜环，当时没有选定目标。约 2 分 21 秒后，第五次拨动时，记录里同时出现了两件事：它选了“再听到响声”，铜环也真的响了。到第九次拨动，又发生了一回。[逐次动作记录](experiments/live-observation.json)

这件事也可能有个平淡的解释：两件东西离得近，多拨几次总会响。于是我从同一份存档开始，用八个随机种子各自运行，再把物体换六种摆法。保留全部记忆时，48 次里有 33 次敲响了铜环。只擦去“什么位置会响”这条记忆，仍会拨珠子的个体有 24 次敲响。连影子的位置关系也擦去后，还有 7 次敲响。物理规则和可选动作都是我写的。这组差异让我有理由继续追问，它的经历究竟贡献了多少。[实验数据](experiments/final-transfer.json) · [托盘与记忆的代码](sparkpet/play.py)

## 我想请你带来什么

如果你也有一台 Spark，可以在自己的机器上养一个 Sparky。记录一件你觉得它学会了的事，再想一个办法，让另一只经历不同的 Sparky 有机会做出不同的选择。没有硬件也能参与：我最想收到的一个反例，是有人只靠重放过去的几个动作，就在重摆后的托盘上取得相近的成绩。那会改变我对铜环实验的解释。[参与这个实验](https://github.com/roldychn/sparky-artificial-life/issues/1)

也欢迎你带来一件我从没想过要放进房间的东西。要是有一天，连做玩具的人都得坐下来观察，才知道它会拿玩具做什么，我会很想看那段记录。[在 Linux 上运行，基础版只需 Python 和 NumPy](README.md#run-it)
---

## Blackwell 本地 Agent 技术栈

本仓库是面向本地与前沿 Agent 的模块化技术栈组成部分（[主页总览](https://github.com/roldychn)）：

- **记忆与抗压缩增强（CPU / DGX Spark）**：[elephas](https://github.com/roldychn/elephas) — 基于 MCP 的可校准 NVFP4 多模态 RAG、修订链、`context_pack` 与压缩漂移修复
- **本地模型推理与能力评测**：[qwen-fp4-deployment-bench](https://github.com/roldychn/qwen-fp4-deployment-bench) — DGX Spark 与 RTX PRO 6000 上的 FP4 能力、长上下文、视觉与吞吐配对实测
- **多节点可观测性**：[terminal-monitor](https://github.com/roldychn/terminal-monitor) — 本机/远端 GPU、vLLM 与 Agent 用量终端监控
- **本地 Agent 实战**：[nightjar](https://github.com/roldychn/nightjar)（受限本地模型家庭网络看护） · [sparky-artificial-life](https://github.com/roldychn/sparky-artificial-life)（DGX Spark 持续运行具身实验）

# Model Experiments

按模型整理实验代码、运行环境、对照组与评测结果。每个模型独立维护依赖和实验矩阵。

| 模型 | 实验 | 当前结论 |
| --- | --- | --- |
| [MiniMax H3 Ref2VA](models/minimax-h3/) | [StripeAttn](models/minimax-h3/stripe.md) | 15 秒样本端到端耗时降低 23.94% |
| MiniMax H3 Ref2VA | [R0–R4 音频偏置](models/minimax-h3/r4/) | 共用 Softmax，音频影响可调 |
| MiniMax H3 Ref2VA | [R5 独立双 Softmax](models/minimax-h3/r5/) | 单次 CUDA 调用，尚未证明同步质量改善 |
| MiniMax H3 Ref2VA | [R6–R10 音频对齐与量化](models/minimax-h3/audio/) | R9 合并版 Dual QAT 对原版 0 胜、2 平、6 负，含 R10 强度消融 |
| MiniMax H3 Ref2VA | [音视频量化敏感度的六个数学机制](models/minimax-h3/audio/sensitivity.md) · [相关研究](models/minimax-h3/audio/evidence.md) | 解释为何画面仍合理时声音可能失真，列出验证对照 |
| [CLEAR 去字幕](models/clear/) | [FFN、Gate 和 VAE 精度](models/clear/precision/) | 44.50 秒字幕带，混合 FFN 变为全 NVFP4 后耗时降低 2.92% |
| CLEAR 去字幕 | [切段与 VAE 分组](models/clear/scheduling/) | 101 条记录含 8 次显存不足，可按显存预算回放 |
| [SCAIL-2 转绘](models/scail2/) | [混合精度与算子优化](models/scail2/mixed-precision/) | 8.767 秒竖屏离线样片，累计 461.34 → 161.91 秒 |
| SCAIL-2 转绘 | [向量化激活打包](models/scail2/packing/) | 9.17 秒方形样片，328.47 → 204.34 秒，成片哈希一致 |

运行 `python tools/check.py` 可离线核对数据。各模型页面列出对应的 GPU 测试条件。

## 新增实验

1. 复制 [模型模板](templates/model/README.md) 至 models/模型名/README.md，在上表登记。
2. 每个实验使用独立子目录，记录输入规格、软硬件、基线、变量、命令和失败案例。
3. 可分享的参数放在 api/，指标放在 results/。原始素材、提示词、权重、密钥和编译产物留在仓库外。
4. 运行 python tools/check.py 做离线检查。使用独立环境和相同硬件复测，冷启动单列。

## 许可

原创代码采用 [MIT](LICENSE)。第三方代码保留各自许可，详见 [FlashAttention BSD-3-Clause](models/minimax-h3/H3FusedAudio/LICENSE.flash-attn)。模型、权重、媒体与第三方评测模型不随本仓库分发。

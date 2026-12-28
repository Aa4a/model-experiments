# R0–R4 · 共享 Softmax 的音频偏置

对生成视频 Query 读取生成音频 Key 的分数增加 ln γ。保留原始 NVFP4、QK Norm、RoPE 和 FFN。γ=1 用于数值等价检查。未增加可训练参数。

| 6000D | 服务端耗时 | 采样 |
| --- | ---: | ---: |
| 原生 | 1244.514 s | 20:08 |
| γ=1.2 | 1251.258 s | 20:15 |
| γ=1.5 | 1271.728 s（首次加载） | 20:15 |
| γ=2.0 | 1250.763 s | 20:15 |

[九轮微基准](results/paired.log) 按轮次、原生、γ=1、γ=1.5 排列，中位数 1010.55、1017.75、1017.82 ms。两种 γ 之间的 0.07 ms 差值很小，不能据此分离偏置计算成本。端到端每组仅测一次。客户端计时包含轮询，详见 [运行日志](results/r4-timing.log)。

在 [构建](../README.md) 后进入本目录，运行 python validate.py 验证合成输入。将可信 input.pt、native.pt 放在此目录后运行 python bench.py 3、python compare.py H3FusedAudio、python graph.py H3FusedAudio。真实张量及原始提示词不公开。硬件计数器不可用，零溢出来自 ptxas 编译报告。

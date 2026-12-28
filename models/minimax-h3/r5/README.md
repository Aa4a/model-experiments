# R5 · 双 Softmax

仅对生成视频 Query，独立计算生成音频和其余 K/V 两组注意力。令 p = sigmoid(LSE_audio − LSE_joint)，最终音频权重 g = (1−β)p + β·target。Exact 取 β=0，Fixed 取 β=1，Adaptive 在中间插值。非视频行始终保留联合注意力。混合边界按行处理。

## 七组实验

| 实验 | β | 目标 g | GPU | 服务端耗时 | 近景偏移绝对值 |
| --- | ---: | ---: | --- | ---: | ---: |
| 原生 | — | — | 6000D | 1244.514 s | 80 ms |
| R5.0 Exact | 0 | — | 6000D | 1274.506 s* | 40 ms |
| R5.1 Adaptive | .25 | .10 | 6000D | 1252.648 s | 40 ms |
| 原生 | — | — | PRO 6000 | 533.805 s | 80 ms |
| R5.2 Adaptive | .50 | .10 | PRO 6000 | 559.336 s* | 80 ms |
| R5.3 Adaptive | .50 | .20 | PRO 6000 | 536.533 s | 400 ms |
| R5.4 Fixed | 1 | .05 | PRO 6000 | 536.502 s | 400 ms |
| R5.5 Fixed | 1 | .10 | PRO 6000 | 535.782 s | 480 ms |
| R5.6 Fixed | 1 | .20 | PRO 6000 | 537.511 s | 无效 |

星号为冷启动。每组只跑一次。不同 GPU 分别看同机原生。不能从这个样本认定同步改善。R5.3–5 的置信差低，R5.6 只有 50/75 帧符合人脸筛选条件，未计算偏移。Exact 首层余弦相似度约 0.999999989，完整视频会随舍入误差累积出现变化。详情见 [逐组指标](results/summary.json)。

## 实现与测试

[V3.1](generate.py) 双累加器，V3.2 分阶段保存归一化输出并复用累加器，V3.3 对视频块跳过完整音频块后独立计算，V3.4 扫描分块配置后保留 128×64、8 warp。一次 CUDA 调用，不物理拆分 QKV。只支持最后相邻的生成音频和视频段，生成音频必须在最后一个 Key 分块前结束。严格模式遇到不支持的形状会报错。

[6000D](results/final.log) 与 [PRO 6000](results/bench-pro.log) 的 Dual 相对原生算子耗时分别约 +0.90%、+0.61%。[编译器](results/build-info.txt) 报告零寄存器溢出。仅统计首个去噪步，每层间隔 64 行抽取生成视频 Query、覆盖 56 个头，50 层 [音频权重](results/distribution.json) 均值约 1.39%。

按 [构建步骤](../README.md) 生成 v33。在上一级放置可信的 input.pt 和 native.pt，进入本目录依次执行：

    python real.py v33
    python graph5.py v33
    python bench5.py 5 native v2 v33

替换 generate.py 参数可重建对照，如 v31 31 128 64 8、v32 32 128 64 8。评测脚本 sync/score.py 需要 [SyncNet](https://github.com/joonson/syncnet_python) 的 SyncNetModel.py 和 syncnet_v2.model、[YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) 的 2023mar 模型重命名为 face.onnx，以及 av、opencv-python-headless、python_speech_features、scipy、numpy、torch。在 sync 目录运行 python score.py 视频路径。仅适用于本实验 24 fps、4–7 秒固定近景，25 fps 重采样，40 ms 步长，±600 ms 检索。动漫人脸未经校准。参考 Chung & Zisserman, Out of time: automated lip sync in the wild (2016)。

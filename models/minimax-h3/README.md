# MiniMax H3 Ref2VA

[StripeAttn](stripe.md) · [R0–R4](r4/) · [R5](r5/) · [R6–R10 音频对齐与量化](audio/) · [音视频量化敏感度](audio/sensitivity.md)

## R0–R5 推理环境

Linux x86_64，Python 3.12，PyTorch 2.12.1+cu130，CUDA 13.0，ComfyUI 0.50.0，SM120。RTX 6000D 与 RTX PRO 6000 Blackwell Server Edition 分开测试。权重来自 [rockerBOO](https://huggingface.co/rockerBOO/minimax-h3-nvfp4-convrot) 和 [Comfy-Org](https://huggingface.co/Comfy-Org/MiniMax-H3)，文件名见 API JSON。请核对上游许可。

4 张参考图、2 路音频、1024×576、24 fps、362 帧、20 步、Seed 4568。原始提示词和媒体未发布。把自有图片放在 ComfyUI 的 input/experiment 下，命名 image1.png、image2.png、image3.jpg、image4.png，声音为 voice1.wav、voice2.wav。替换 API JSON 中节点 138 的文本，再以 prompt 字段提交至测试实例。模板复现连接，不能复现原始内容。

## 构建

在本目录运行，需要 nvcc、PyTorch 和 requests。构建脚本针对固定版本，保留 [FlashAttention 许可](H3FusedAudio/LICENSE.flash-attn)。

    python prepare.py
    python H3FusedAudio/build.py fa
    cd r5
    python generate.py v33 33 128 64 8
    python check.py v33
    cp v33/audio.so H3FusedAudioR5/dual/
    cp ../H3FusedAudio/audio.so H3FusedAudioR5/bias/

分别复制构建后的 H3FusedAudio 和 r5/H3FusedAudioR5 到 ComfyUI/custom_nodes 并重启测试实例。每次只接一个节点。回退时将 UNETLoader 直接接回 BasicScheduler 和 BasicGuider。禁用训练、StripeAttn 和其他覆盖 Attention 的补丁。

## 数据布局

transformer_options.minimax_h3_layout 提供各段边界。真实样本 QKV 共用 BF16 存储，形状 [1,56,71108,128]，步幅 [7168,128,21504,1]。生成音频区间 [8270,9476)，视频从 9476 开始。仅对生成视频 Query 应用音频控制，参考音频仍在其余键集合中。

只在隔离实例中临时加载 r4/capture_probe.py。它会捕获首层 QKV、输出和段表并主动中止。各探针只能单独加载，采集完必须移除。仅加载可信的本地张量文件。

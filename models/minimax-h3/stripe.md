# StripeAttn 对照

[WAS 实现](https://github.com/WASasquatch/was-node-suite-comfyui) 的 H3 Stripe Attention 节点，8 条带、窗口 1、路由 4%、锚点 25%、音频/文本/视频权重 0.4/0.3/0.3，start_percent 0.2。仅此对照启用稀疏路径。

RTX 6000D，1024×576、362 帧、20 步、种子 4568。一次客户端计时从 1244.35 秒降至 946.48 秒，约 1.315 倍。采样从 20:08 降至 15:11。750 次稀疏、250 次稠密。质量未做充分回归。

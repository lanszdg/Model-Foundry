# Cosmos FSDP 与 EMA 官方差异核对 · 2026-11-30

这份记录保留 v0.39 的官方审查依据。v0.40 已接入版本化 FSDP 参数存储与计算视图、独立 VAE、资源账本、恢复身份和理论实操，详见 [本轮验收](FSDP存储与理论实操验收.md)。v0.41 继续接入了独立 FP32 EMA、恢复与普通／EMA 评测和交付，见 [EMA 全链路验收](EMA训练评测与服务验收.md)。官方逐张量／逐块聚合与完整原生启动继续实施。

固定官方 [Nano 模型配置](https://github.com/NVIDIA/cosmos-framework/blob/a3fb34690e157972a9d04244c11b16022c9d6479/cosmos_framework/configs/base/experiment/sft/models/nano_model_config.py) 明确采用 BF16 计算与 FP32 持久主参数。实际 [模型构造和精度策略](https://github.com/NVIDIA/cosmos-framework/blob/a3fb34690e157972a9d04244c11b16022c9d6479/cosmos_framework/model/generator/omni_mot_model.py) 在训练中保留 FP32 参数，在前后向和聚合时按计算精度转换；默认梯度归约也使用 FP32。推理模式则可以直接保留 BF16 参数。

当前通用规划以计算精度计权重，再为训练参数计主权重和 Adam 状态。这与上述 FSDP 默认值有实际差别：冻结的骨干也有 FP32 持久参数，主参数与优化器访问的主权重还可能是同一份存储。下一步应区分持久参数、计算视图、动量、临时聚合以及独立 tokenizer；不能简单给所有状态套同一个字节数。

官方模型另外建立 FP32 `net_ema`。[实际更新器](https://github.com/NVIDIA/cosmos-framework/blob/a3fb34690e157972a9d04244c11b16022c9d6479/cosmos_framework/utils/generator/dtensor_helper.py) 遍历 net 的全部参数；外部 VAE tokenizer 不应据此算进同一副本。以实际构造与循环为依据，不能只从字段概述推定只复制优化器选中的参数。

EMA 的 `rate=0.1` 不是每一步固定的混合系数。模型先计算多项式根的最大实部为指数，再按迭代数与偏移求 beta；原始代码的默认指数为约 6.93720394，迭代位置 0 的 beta 为 0，位置 1 约为 0.00408003。更新发生在优化器和调度器之后、外层迭代计数增加之前。

官方 [检查点参数](https://github.com/NVIDIA/cosmos-framework/blob/a3fb34690e157972a9d04244c11b16022c9d6479/cosmos_framework/inference/common/args.py) 默认选择 EMA；[导出器](https://github.com/NVIDIA/cosmos-framework/blob/a3fb34690e157972a9d04244c11b16022c9d6479/cosmos_framework/scripts/export_model.py) 在模型未启用 EMA 时改用普通权重。因此，后续实现必须把普通权重、EMA 权重、检查点恢复与导出选择分别绑定，不能让界面选择覆盖历史来源。

[独立 CPU 参考](cosmos-ema-reference-v39.json) 执行未修改的官方 beta 方法、更新器和精度策略，记录多种 rate、逐步普通/EMA 参数和默认导出选择。它验证研发依据，不代表浏览器已经执行原生 FSDP 或 EMA，也不证明 CUDA collective 行为。

实施顺序是：版本化持久参数与计算视图，按模块推导资源，再接 EMA 状态、恢复与导出，最后将这些字段接进原生配置和启动入口。旧运行保留原执行方式；每一步仍需新训练、独立条件和实际服务证据。

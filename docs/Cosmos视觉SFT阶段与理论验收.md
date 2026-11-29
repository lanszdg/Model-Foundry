# Cosmos 视觉 SFT 阶段与理论验收 · v0.36.0

目标：没有 GPU 的使用者能够区分各领域的阶段配方，选择更新范围、推导逐卡状态，再实际执行并在新条件下复验。GR00T 已有的模块开关不能套给世界模型。

## 调研与固定来源

2026-11-30 核对官方 cosmos-framework main，固定 `a3fb34690e157972a9d04244c11b16022c9d6479`（提交日期 2026-11-21）。

- [官方视觉 SFT 配置](https://github.com/NVIDIA/cosmos-framework/blob/a3fb34690e157972a9d04244c11b16022c9d6479/cosmos_framework/configs/base/experiment/sft/vision_sft_nano.py)：选择 `moe_gen`、`time_embedder`、`vae2llm`、`llm2vae`，视觉路线关闭动作头。
- [Nano 配置](https://github.com/NVIDIA/cosmos-framework/blob/a3fb34690e157972a9d04244c11b16022c9d6479/cosmos_framework/configs/base/experiment/sft/models/nano_model_config.py)：视觉生成与声音配置、模型与混合精度基底分别有明确字段。
- [官方优化器](https://github.com/NVIDIA/cosmos-framework/blob/a3fb34690e157972a9d04244c11b16022c9d6479/cosmos_framework/utils/generator/optimizer.py)：按 net 内参数名的子串选择，未选择参数冻结。
- [官方转换器](https://github.com/NVIDIA/cosmos-framework/blob/a3fb34690e157972a9d04244c11b16022c9d6479/cosmos_framework/scripts/_convert_model_to_diffusers.py)：确认框架名与 checkpoint 名对应，例如 VAE 两个投影与生成注意力的重命名。

原模型容量继续采用已固定的 `nvidia/Cosmos3-Nano` revision `45666784803b3a7ad577e0def405f9afcc3bddb2` 的精确张量头；模型资产与框架代码的版本分别记录。

## 落地范围

- 新 Cosmos 视觉 SFT 工程使用 `visionSft: true` 结构：不创建视觉塔、动作头和声音头；理解分支与视频 VAE 保留。
- 四组选项同时驱动实际参数更新、梯度/Adam 归属和原模型逐 rank 资源角色。未选中的保留组件冻结；冻结与移除分别解释。
- 当前路线使用无适配器的所选模块更新；未实现的 Nano LoRA 组合、空选择与混合任意 freeze 前缀拒绝，避免配置名和执行不同。
- 旧工程保留原协议。明确采用新结构时先验证完整几何与容量，再改文件、使数据及后续完成状态失效；旧运行、产物与服务不改写。
- 理论根据模型调用各自的选项、配置与检查器；Cosmos 的独立任务可只留输出投影，不再提示 GR00T 的最后几层解冻。
- 保存空草稿后仍能重新勾选，不会把界面锁死；未保存的空草稿不改变工程文件。

## 独立官方方法参考

`tools/native-reference/reference-cosmos-vision-v36.py` 下载固定源文件，执行未修改的 `_build_params_with_metadata` 方法，使用官方导出器的名称映射。15 个非空选择子集覆盖 source / native 参数名，核对 27,915 次选择结果。

[官方方法输出](cosmos-upstream-selection-v36.json) · [选择与映射核对](cosmos-selection-reference-verification-v36.json)

这是命名参数 CPU 夹具上的优化器选择参考，不是完整模型输出、全部框架或官方权重能力对照。函数和来源 SHA-256 保留在记录中，没有把选择断言数当成工程完成度。

## 两卡实际数值与旧工程采用

[数值与理论记录](cosmos-vision-verification-v36.json)：较小执行几何共 157,352 参数，默认选择更新 30,808 个；仅输出投影的新条件完成新 SFT，冻结摘要、实际改变、逐卡归属与理论绑定通过。故意改变冻结参数会被拒绝。

[旧工程采用](cosmos-policy-adoption-v36.json)：旧协议完成实际 SFT 后采用新结构，原产物保留，完成状态重新建立；无效几何不会先改坏容量文件。空选择、适配器组合和混合前缀检查也有覆盖。

原模型资源在默认选择时有 6,965,486,784 个可更新参数，仅输出投影时为 786,624；被移除组件与冻结组件分别保留角色。

## 实际浏览器全链路

![阶段选择与新条件推演](../assets/cosmos-vision-v36.png)

载入既有基础设施存档，在界面新建 Cosmos 工程、编辑配方为 1 步、准备环境、检查数据，再进行预测和两次新的 SFT。导入存档原本暂停，已通过界面的继续时钟操作恢复；不把等待当成训练通过。

| 内容 | 默认四组选项 | 只选输出投影 |
| --- | ---: | ---: |
| 数值参数总数 | 839,256 | 839,256 |
| 参与更新 | 371,760 | 3,264 |
| 原模型 RANK 0 优化器规划 | 12.341 GiB | 约 0.001 GiB |
| 实际 SFT | run-1 | run-2 |

此浏览器工程保留所选源文本骨干的完整 36 层，执行宽度缩小；被该视觉阶段移除的组件没有假装执行。两卡夹具与浏览器工程的几何和计数分别记录，不混用。

随后 run-3 评测、run-4 导出，先完成直接服务视频请求，再在原版 MLflow 3.18 查看运行、不可变模块参数与检查资产，注册版本 1。注册发布验收发现模块策略没有沿冻结导出继续传递；修复普通阶段与注册快照两条路径后，run-7 / service-3 完成确切版本发布。

`request-2` 实际生成 video-frame，记录版本 1、service-3、run-7。重开后 7 次运行、7 份数值状态、模块策略、READY 服务、版本和请求编号保留。[完整浏览器记录](browser-cosmos-vision-v36.json)

解释尚未提交/复核，数值执行不替代个人掌握。一次更新和几条演示视频不能证明原模型生成能力或质量提升；本机计算和逻辑资源也不是 H100 实机吞吐。

## 按目标复盘：下一项真实差异

本轮关闭模块选择、所选结构、逐卡状态和理论迁移的阶段错配，并延续到注册服务。它没有覆盖整份上游训练配方：EMA、条件采样/噪声分布、packing、完整原生 TOML/启动器与资产获取仍需继续落实。

继续审查发现，数值执行器支持 Adam 参数，但新 Cosmos 工程的默认文件尚未采用该官方视觉配方的 beta2、epsilon、裁剪与调度设置。下一轮继续把官方配置文件及其生效值连接实际执行和事前推演，再处理 EMA 与条件采样；不能把模块筛选通过写成整份配方 100%。

其他模型、原版工具、故障与独立诊断继续分别验收，整体仍没有无依据的 100% 或完成百分比。

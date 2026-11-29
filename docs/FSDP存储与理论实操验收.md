# FSDP 存储与理论实操验收 · v0.40

本轮围绕一个具体学习目标：没有 GPU，也能分清“计算精度、持久参数、冻结参数、优化器动量与分片”，并用自己的新运行验证判断。

![存储配方、逐卡证据与工程推演](../assets/cosmos-fsdp-v40.png)

## 官方依据与实现

固定 Cosmos Framework 修订 `a3fb34690e157972a9d04244c11b16022c9d6479`。

| 官方行为 | HTML 中的实际实现 |
| --- | --- |
| [Nano 配置](https://github.com/NVIDIA/cosmos-framework/blob/a3fb34690e157972a9d04244c11b16022c9d6479/cosmos_framework/configs/base/experiment/sft/models/nano_model_config.py)：BF16 compute、FP32 master | 显式版本化 FSDP 存储配方；新 Cosmos 项目默认采用，旧项目需明确采用 |
| [精度策略与构造](https://github.com/NVIDIA/cosmos-framework/blob/a3fb34690e157972a9d04244c11b16022c9d6479/cosmos_framework/model/generator/omni_mot_model.py)：FP32 参数与归约、低精度计算视图 | 逐卡持有 FP32 net 分片，包含冻结成员；前向使用转换后的计算视图，梯度累积与最终归约保留 FP32 |
| [FSDP 包装](https://github.com/NVIDIA/cosmos-framework/blob/a3fb34690e157972a9d04244c11b16022c9d6479/cosmos_framework/model/generator/mot/parallelize_unified_mot.py)：参数本身就是 optimizer 的 master | 逻辑地址与数值一致性检查；GPU 账本只加两份 FP32 Adam 动量，不重复加 master |
| [Wan2.2 VAE](https://github.com/NVIDIA/cosmos-framework/blob/a3fb34690e157972a9d04244c11b16022c9d6479/cosmos_framework/model/generator/tokenizers/wan2pt2_vae_4x16x16.py)：独立冻结 BF16 tokenizer | 每张卡保留完整 VAE；不会随 net 的分片数缩小；不进入 Adam 状态 |

资源账本使用固定官方原尺寸张量清单；实际浏览器计算使用执行尺寸的参数。界面分别给出两个口径。JavaScript 存档中的 host 数组副本不冒充新的 GPU master 存储。

## 理论如何进入实际流程

1. 在“优化器与调度”写入 FSDP 存储配方，设置实际卡数和计算精度。
2. 打开“预测、操作与独立迁移”，填写当前原尺寸模型的每卡参数和 Adam 动量 GiB，并判断独立 VAE 如何存储。
3. 启动新 SFT。只能核验预测之后完成、文件条件一致的运行；旧训练不能充当新操作证据。
4. 对照冻结资源账本与执行尺寸逐卡数组，保存因果解释。开放文字仍需复核，程序不会凭关键词判定已经理解。
5. 换卡数或计算精度，重新预测并执行。不能用同一组条件反复绑定旧记录冒充迁移。

## 验证证据

- [PyTorch CPU 存储与 Adam 参考](fsdp-storage-reference-v40.json)：FP32 参数改变而 BF16 计算视图不变；optimizer 直接访问同一参数。参考工具在 [tools/native-reference](../tools/native-reference/reference-fsdp-storage-v40.py)。这没有执行 CUDA FSDP 或 NCCL。
- [数值与账本核验](cosmos-fsdp-verification-v40.json)：原尺寸 2/4 卡账本、VAE 副本、冻结参数、FP32 隐藏状态身份、检查点精确恢复、重复执行、评测与导出继承，以及两组实际学习记录。
- [FP32 训练到 BF16 评测](cosmos-fsdp-fp32-v40.json)：实际执行 FP32 SFT、独立 BF16 VAE、BF16 评测与导出，保留 FP32 主参数；计算精度变化也进入评测与模型身份。
- [浏览器操作记录](browser-cosmos-fsdp-v40.json)：页面操作、新 SFT、换条件、注册发布、请求与重开；解释状态按实际记录保留。
- [回归范围](regression-v40.json)：列出本轮实际运行的检查，不把历史全套检查说成本轮全部重新执行。
- [历史记录筛选保护](cosmos-fsdp-ui-history-v40.json)：真实优化器页面在 200 条带保护 getter 的历史记录中筛选，数值存档读取为 0。首轮浏览器验收曾暴露反复读取旧数值状态造成主线程拥堵，修复后继续原活动训练，再核验完整链路；该初次问题没有被当作通过。

## 上传后的目标复盘

| 目标 | 本轮补齐 | 仍有的差异及学习影响 | 接续落地 |
| --- | --- | --- | --- |
| 配置能改变真实执行 | 参数存储、计算精度、卡数、优化器状态与资源同时改变 | HSDP、CP、CPU offload 的模型专属组合还没有全部接入 | 按官方 mesh 与调度逐条接入，不套用通用 TP 拓扑 |
| 理论能指导操作 | 当前工程预测 → 新运行证据 → 开放解释 → 换条件验证 | 开放解释没有自动可靠评分；不能由通过操作推定个人掌握 | 保留待复核，继续增加独立故障与迁移场景 |
| 官方组件衔接 | net FP32、独立 BF16 VAE、master 别名、恢复与导出身份 | EMA 尚未启用，官方默认导出选择因此还未完整复现 | 接全 net FP32 EMA、迭代系数、恢复与普通/EMA 导出选择 |
| 资源与分布式因果 | 原尺寸存储公式、计算精度通信字节、执行逐卡状态 | 参数聚合仍按整个计算域保守预留；官方逐张量行切分、填充、逐块包装与重叠峰值尚未逐项外部对照 | 建立原生 FSDP 单元和生命周期，再核对切分、峰值与事件 |
| 专业软件操作 | 在当前工程中采用配置并追查冻结来源 | 原生 TOML、CLI、完整编辑脚本 API 和跨模型专业工具常用操作尚有缺口 | 按各阶段官方入口逐项实施，并做外部界面对照 |
| 全链路端到端 | 新训练继续评测、导出、注册与服务 | 其他模型的阶段专属环境、数据获取、服务压测等仍需分别验证 | 保留模型/阶段矩阵与实际证据，不给无依据的总百分比 |

这一轮完成一项有范围的改进，不代表整个项目已经达到全部目标。下一项从已核实的 EMA 差异继续实施；后续仍遵循“实现、验证、上传、按目标复盘、继续修复”。

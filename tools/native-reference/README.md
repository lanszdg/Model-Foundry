# 原生骨干独立参考

## v48 确定性入口与 rank 随机流

运行 `node verify-v48-determinism.cjs` 生成输入，再运行 `python tools/native-reference/reference-cosmos-determinism-v48.py` 和 `node verify-v48-reference.cjs`。研发参考需要 CPU PyTorch、NumPy 和 OmegaConf 2.3.0，版本记录在输出中；交付 HTML 不需要安装。

工具执行固定官方入口和随机种子方法的未修改 AST，使用真实 OmegaConf、CPU DataLoader 和无 Worker 迭代器；Torch 后端标志用记录适配，媒体/S3 用样本 ID 适配。核对 1440 次 rank 数据决策，不证明完整上游模型或 CUDA RNG 等价。源码及范围见 `docs/cosmos-determinism-reference-v48.json`。

## v47 原生启动参数

先运行 `node verify-v47-launch.cjs` 生成输入，再运行 `python tools/native-reference/reference-cosmos-launch-v47.py` 与 `node verify-v47-launch-parser.cjs`。参考工具只需 Python 标准库；首次按固定官方版本下载源码，执行未修改解析声明、actions 与枚举。输出源码摘要和参数结果，不启动 Cosmos、Torch 分布式系统或 GPU；不覆盖全部 CLI 缩写与环境默认值。HTML 无需这些研发工具。

## v45 数据计价、采样、预处理与损失

`reference-cosmos-packing-v45.py` 执行固定 SampleTokenCounter、装包循环、原生丢弃字段与 fit 方法；`reference-cosmos-sampler-v45.py` 在真实 Torch 的 0/2/4 Worker 下执行固定元数据迭代器，准备样本决策替代视频 IO。`node verify-v45-packing.cjs`、`node verify-v45-source.cjs` 对照计价、边界、RNG、顺序和预取恢复。

`node verify-v45-preprocess.cjs` 生成已解码帧案例，再调用 `reference-cosmos-preprocess-v45.py` 执行未修改的官方 process/tokenize 方法和 HF fast tokenizer；需要下方 CPU 环境及既有 tokenizer 缓存。FFmpeg/S3 为输入适配，不能据此宣称完成解码或插值复刻。`node verify-v45-loss.cjs` 将实际 HTML 数值图的预测交给官方 loss 函数，核对分母、遮罩和梯度比例；参考使用单位时间权重，尚不覆盖 Waver。

`node verify-v45-data.cjs` 验证实际新 SFT、不等大小包、本地平均、中途恢复、前台/Worker、迁移、评估、导出和服务。先 `node build.mjs`，并按下方说明准备基础存档。脚本不把数值通过等同于学习者掌握；详见[验收与范围](../../docs/数据打包与训练消费验收.md)。

`node verify-v45-compact.cjs`、`node verify-v45-storage.cjs` 和 `node verify-v45-run-state.cjs` 分别验证 v2 结构压缩、持久化 SHA/分段存档，以及完成状态的直接读取；这些不需要 Python。

## v44 配置加载顺序与数值投影

`node verify-v44-json.cjs` 检查直接物化、流式摘要与源对象所有权；`node verify-v44-reports.cjs` 检查完整报告、轻量摘要、原始 tracking 字节、缺失／篡改拦截和恢复。它们不将保留运行或通过操作检查等同于使用者已经掌握。

运行 `python tools/native-reference/reference-cosmos-config-v44.py`，需要 Pydantic 2（本轮参考为 2.10.6）及含 tomllib 的 Python。工具下载固定 Cosmos schema、helper 和官方 TOML，不下载模型权重。它执行未修改的加载器并捕获最终 composer 入参；不会把这个边界检查算成完整 Hydra compose。传 `--write-assets` 可重新导出 schema 与路由。

重建 HTML 内的解析器／校验器：将 `@ltd/j-toml@1.38.0`、`ajv@8.20.0`、`esbuild` 安装到 `.test-artifacts/v44-node`，再运行 `node tools/native-reference/build-config-v44.cjs`、`node build.mjs`。可用 `MF_CONFIG_VENDOR_ROOT` 指向另一隔离 node_modules。`node verify-v44-config.cjs` 验证新 SFT、覆盖值、旧记录与迁移；先按下方既有参考说明准备基础测试存档。

这些工具从仓库根目录运行，需完整仓库。交付 HTML 本身不需要 Python、PyTorch 或网络。

1. 先运行 `npm test`，生成基础设施与工程测试存档。
2. 按 `docs/native-backbone-sources-v17.json` 的固定 URL、SHA256 准备源码缓存；对应目录保留 URL 中模型与源码路径。DeepSeek 的 6 个推理源放在 `.test-artifacts/v12-evidence/deepseek-v4.1-flash-1017/inference/`；Transformers 和 V-JEPA 放在 `.test-artifacts/v12-evidence/sources/` 下相应仓库路径。参考脚本对这些路径有明确引用。
3. CPU 参考环境使用 Python 3.12、PyTorch 2.15.0+cpu、NumPy、SymPy 1.14.0、tokenizers 0.23.3。可将 PyTorch 及其依赖安装到 `.test-artifacts/v17-python`，tokenizers 和 Transformers/Jinja 安装到 `.test-artifacts/v16-python`；脚本优先读取这些隔离目录，也支持已安装依赖的环境。PyTorch 使用官方 CPU wheel 索引；不需要 CUDA。
4. DeepSeek 的 Engram 参考还需要固定版本 `tokenizer.json`，放入 `.test-artifacts/v16-evidence/deepseek-v4.1-flash-1017/`；来源、摘要见 `docs/原生Tokenizer来源.json`。

先生成同一随机种子、输入和权重快照，再由独立参考对所有输出及梯度逐元素核验：

```powershell
node tools/native-reference/probe-deepseek-v17.cjs
node tools/native-reference/probe-trunks-v17.cjs
node tools/native-reference/probe-vision-v17.cjs
node tools/native-reference/probe-jepa-v17.cjs
python tools/native-reference/reference-deepseek-v17.py
python tools/native-reference/reference-trunks-v17.py
python tools/native-reference/reference-vision-v17.py
python tools/native-reference/reference-jepa-v17.py
```

`verify-v17.cjs` 使用已冻结的 PyTorch 输出与梯度坐标，因此日常回归不需再次安装 PyTorch。`probe-worker-v17.cjs` 对比实际内联 Worker 与前台的损失和完整梯度；`verify-archive-v17.cjs` 检查新旧存档、数值字节、分块去重和损坏检测。

数值对照采用 float64 来核验计算与求导；默认 DeepSeek 软件低精度缓存/权重路径另有执行与缓存检查，不将 CPU 参考称作 CUDA 原生量化逐比特一致性证明。

后台生命周期可单独运行 `node verify-v17-async.cjs`：使用实际内联 Worker 计算，核验取消后的旧结果不提交、恢复后只更新一次。

## v0.18 组合骨干

`node verify-v18.cjs --kernels-only` 生成三条组合计算的权重与输入快照；`python tools/native-reference/reference-composite-v18.py` 对照全部输出和完整梯度。`node tools/native-reference/probe-wan-v18.cjs` 与 `python tools/native-reference/reference-wan-v18.py` 独立核验视频 VAE 编码与解码。输出金值保存在 docs，日常回归不需要 Python。

`node verify-v18-depth.cjs` 执行默认完整层数；`node verify-v18-worker.cjs` 对照实际内联 Worker。完整工程路线由 `node verify-v18.cjs` 验收。参考依赖与前述 v0.17 CPU 环境一致。

## v0.19 原生动力学

运行 `node verify-v19.cjs` 生成八个控制周期的 XML、完整初始状态与控制目标，再使用 `mujoco==4.0.1` 和 NumPy 运行 `python tools/native-reference/reference-mujoco-v19.py`。参考脚本使用原生官方 MuJoCo，独立步进后核验位置、速度与完整积分状态。HTML 本身不需要安装 Python；参考依赖不进入交付。

大工程存档可运行 `node --max-old-space-size=8192 tools/native-reference/probe-archive-v191.cjs <export.foundry.gz>`：直接解码、构建 World，逐文件和逐运行参数核对 SHA-256，同时检查可变参数未共享。工具报告主机的实际耗时和内存，不把单次通过推定为所有模型与并行工程均可在相同内存运行。
## v0.37：框架环境与原版实验筛选

`capture-cosmos-environment-v37.py` 读取固定官方修订的 pyproject.toml、uv.lock，以及 uv 0.11.29 frozen export 的 cu128-train / cu130-train 文本，过滤到 CPython 3.13 / Linux x86_64，并保留轮子或 Git 来源。输入放在脚本注明的 `.test-artifacts` 路径；环境元数据进入 HTML，不在用户电脑安装 CUDA 软件包。

`reference-pep440-v37.py` 使用 Python packaging 26.2 生成独立版本语义参考；`verify-v37-environment.cjs` 核对参考、实际新数值训练、独立迁移和冻结发布。上游 JavaScript 版本库与适配层分开保留，可用 `tools/native-vendor/build-pep440-v37.py --esbuild <固定0.28.2可执行文件>` 从校验的 npm 包重建。

`reference-mlflow-null-v37.py` 需安装 mlflow==3.18.0，使用 SQLite / Flask 实际 HTTP 捕获原版界面的实验标签空值查询；`verify-v37-mlflow-null.cjs` 对照状态、命中集合与错误类别。此范围不代表全部 SQL 搜索语义。

## v0.38：原生调度与优化器状态

`reference-cosmos-schedule-v38.py` 从固定官方修订取得原始调度器与视觉 SFT TOML，直接执行未修改的调度类，并以 CPU Torch LambdaLR / AdamW 记录前四次学习率、主权重和两阶动量。`verify-v38-optimizer.cjs` 核对参考、逐卡状态、非有限值拒绝、实际训练、检查点恢复、理论迁移和注册来源。参考不代表 FusedAdam CUDA 位级输出对照。

## v0.39：独立检查点上下文与 EMA 依据

`verify-v39-checkpoint.cjs` 检查新检查点的独立环境/优化器来源、恢复前环境拒绝、旧形状上下文来源和项目名称。`reference-cosmos-ema-v39.py` 从固定上游提取并执行未修改的 EMA beta、DTensor 更新器和精度策略，用 CPU 张量记录不同 rate 的结果及导出默认值；这是下一轮实现参考，不代表原生 FSDP/EMA 已在 HTML 中接通。

## v40 存储与计算视图

运行 `python tools/native-reference/reference-fsdp-storage-v40.py`，需要 CPU PyTorch。输出 `docs/fsdp-storage-reference-v40.json`，以 CPU 参数、BF16 转换与 AdamW 展示主参数变化但计算视图不变；不等同于 CUDA FSDP/NCCL 测试。HTML 无需这些研发依赖。

## v41 EMA 更新与偏移

运行 `python tools/native-reference/reference-cosmos-ema-v41.py`，需要 CPU PyTorch 和 NumPy。工具核对原始源码 SHA256、提取未修改的官方 beta／更新器，输出 6 组 rate／偏移及 48 次普通、EMA、冻结参数更新；不代表完整 CUDA/FSDP 模型的逐位等价。输出见 `docs/cosmos-ema-reference-v41.json`。


## v42 原生行分片与原尺寸持久状态

运行 `python tools/native-reference/reference-fsdp-shards-v42.py`，需要 CPU PyTorch。工具使用固定 PyTorch 2.10 源码的未修改切块和形状方法，输出不同形状、世界卡数、空片与补齐参考。首次运行按固定提交下载源码。研发 CPU PyTorch 版本记录在 JSON 中；这不替代原生 CUDA 测试，也不影响离线 HTML 使用。

`verify-v42-resources.cjs` 对照已提交的完整源尺寸 CPU meta 账本。重新生成此账本时，把固定工程编译后的 `spec`、`recipe`、`tensors` 写入 `.test-artifacts/fsdp-source-inventory-v42.json` 后再运行上述 Python；阶段角色映射属于另一项审查，不由 meta 张量切分证明。源码摘要、范围和结果见 `docs/fsdp-shard-reference-v42.json`、`docs/fsdp-capacity-reference-v42.json`。


## v43 阶段资产与有效绑权配置

先运行 `node verify-v43-resources.cjs --export-headers` 导出固定原始张量头，再在研发用的 CPU PyTorch 环境安装 `transformers==4.57.6`，运行 `python tools/native-reference/reference-cosmos-assets-v43.py`。这些研发依赖不进入 HTML，使用者无需安装。

参考按固定提交下载阶段配置、模型包装和基础 JSON；执行未修改的配置方法与 HF 绑权方法，使用真实 HF 配置、小尺寸 CPU 参数及正向对照。路由器元数据依赖为占位依赖，不执行完整 MoT。它区分包装属性、完整配置、有效 text config 和真实参数身份，输出源码 SHA256、资产路径统计与全源尺寸 meta 分片账本。`MF_REFERENCE_PROXY` 可选；结果见 `docs/cosmos-asset-reference-v43.json`。

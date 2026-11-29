# 原版 Studio 与物理控制推演验收

日期：2026-11-29；版本：v0.25.0。

目标是没有 GPU 也能在同一份模型工程内操作、理解和检验。原版画面、数据因果和学习证据分别验证。

## 实际接通

- 采用 [官方 MuJoCo Live](https://mujoco.readthedocs.io/en/stable/studio/web_viewers.html) 的 C++ Studio 浏览器构建。单线程 `bin/ios` 路径无需 COOP/COEP，适合独立 HTML。内嵌 32 个原始文件，共 32,185,586 字节；原始摘要见 [清单](studio-live-assets-v25.json)。gzip 仅用于封装，解压后的 JS、WASM、字体、材质不改写。
- 工程 `environment.xml` 载入原版 Studio；实际 Inspector Controls 位置伺服滑块、Run、Pause 和 Ctrl+C 导出经过浏览器操作。
- 本地虚拟剪贴板接收原生 `<key>`，不读写系统剪贴板。XML DOM 合并保留字段，候选进入 `/projects/.../scenes/`；真实 MuJoCo 编译、设备接口与关键帧检查全部成功后才能替换当前文件。保留前版本；旧来源、被编辑的候选和活动训练 / 部署均阻止覆盖。
- 原版网页构建在 `__EMSCRIPTEN__` 下没有桌面版 Save XML。当前实现已删除不存在的保存流程。结构、物理参数从工程 Code 编辑再重载；Inspector 临时模型编辑不宣称保存回工程。
- 关键帧可以在工作台通过 `mj_resetDataKeyframe` 和真实前向计算初始化。它包含原生公开复制字段，不包含完整求解器热启动状态；不能当作位级连续恢复。

## 理论进入操作

“物理控制、单位与时间步”跟随场景工作台。先预测目标 X 位移、物理步数和左执行器 ctrl，再执行真实物理控制。没有预测、场景已移动或来源变化都不能获得同一条执行证据。

本次条件：`vx=0.5`、速度尺度 0.25 m/s、控制周期 0.05 s、timestep 0.002 s、开度 0.25、关节行程 0–0.04 m、gear=1。

- 目标 X 位移 0.00625 m；实际约 0.00595804 m。
- 真实积分 25 步；左控制量 0.01。
- 迁移条件实际写入并编译控制周期 0.08 s，真实积分 40 步；必须重新预测并运行。
- 保留实际关节位置、接触与命令差异，解释待复核；不以填对公式认定掌握。

原理参照：[MuJoCo 计算与执行器](https://mujoco.readthedocs.io/en/stable/computation/index.html)、[MJCF keyframe](https://mujoco.readthedocs.io/en/stable/XMLreference.html#keyframe)。

## 验证证据

- [内核、资源、来源冲突及迁移检查](studio-physics-verification-v25.json)：`node verify-v25-studio.cjs`。
- [原版 UI 实际操作](browser-studio-v25.json)：滑块使原生 `ctrl=0.03`，Ctrl+C、候选编译与关键帧初始化后仍为 0.03。
- [浏览器理论执行](browser-physics-v25.json)：页面填写预测、执行与实际证据。
- [file:// 离线与生命周期](browser-studio-offline-v25.json)：HTTP/HTTPS 全部禁止，原版启动、关闭释放 iframe、重新打开均通过；四类非法 XML 片段被拒绝。
- `verify-v19-bundle.cjs`：全部可执行脚本语法、完整 XML、许可尾段、根和 dist HTML 字节一致。
- 原生场景接口、物理参考与已有行为运行相应回归，记录保留在版本证据中。

## 按目标复盘

| 目标维度 | 当前依据 | 实际差异与学习影响 |
| --- | --- | --- |
| 原版工具 | 原版 Studio 已实际运行与操作 | 其他工具尚未全部接入最新原版；MLflow 当前 3.0.1 与调研的 3.18.0 有差异 |
| 工程因果 | XML、原生关键帧、候选、编译、接口、备份和旧数据失效 | 多资产模型可在原版预览，外部依赖还没有整体进入工程资产仓库 |
| 理论与迁移 | 真实控制预测、执行、不同周期和证据 | 开放解释待复核；其他主题也不能由本次通过推定掌握 |
| 具身数据闭环 | 原有原生场景采集、训练、评测和服务，关键帧可初始化工作台 | 自定义示教轨迹与关键帧尚未成为可选采集起点，需继续落实 |
| 无 GPU 交付 | file:// 全禁 HTTP/HTTPS 实测成功 | 仍需要支持 WebAssembly / WebGL2 的现代浏览器；不推定任意设备性能相同 |

复盘不认定总目标 100% 达成。下一项继续把实际控制现场录为可回放、可检查的数据，并进入同一工程的数据阶段；同时继续最新原版工具差异核对。下载完整权重与重写原厂全部软件不是本项目验收的替代目标。

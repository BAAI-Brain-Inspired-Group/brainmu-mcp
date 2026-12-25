<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="images/mark-dark.svg">
    <img src="images/mark-light.svg" width="32" alt="">
  </picture>
  Brainμ MCP 使用手册
</h1>

[首页](../README_CN.md) · [English guide](guide.md) · [脑电示例](../examples/README_CN.md#representations) · [智能体使用指引](#skill)

| 任务 | 章节 |
|---|---|
| 配置服务 | [安装](#installation) · [权重](#weights) · [客户端](#clients) · [HTTP](#http) · [复核安装](#checks) |
| 准备神经记录 | [输入与单位](#inputs) · [工具一览](#tools) · [编码包与质检](#outputs) |
| 提取词元 | [五种表征](#representations) · [对齐事件](#alignment) · [筛选词元](#selection) · [fMRI 输入](#fmri) · [重建 BOLD](#fmri-reconstruction) |
| 使用 BrainRosetta | [查找与下载](#rosetta) · [读取本地归档](#reuse) |
| 分析表征 | [相似性](#similarity) · [预测](#readouts) · [复用结果](#continue) · [多会话比较](#cohort) · [解码检查](#decoding) |

<a id="installation"></a>

## 安装与权重配置

### 环境要求

支持 Linux 和 macOS，要求 Python 3.12 或更高版本。安装了 `uv` 时，脚本会在项目目录内准备 Python 3.12。自行提供的 Python 需要包含 `venv` 和 `ensurepip`。可用 CPU 或一张显卡。显存不足时可设 `BRAINMU_DEVICE=cpu`。

### 安装与接入

```bash
./scripts/setup_env.sh
```

脚本会为检测到的 Codex 和 Claude Code 客户端注册服务并安装配套使用指引，保留已有的 HTTP 连接、`python -m` 或 `uv run` 等自定义命令，以及 Brainμ 启动脚本的参数。更新后重新连接 MCP 服务，用 `server_status()` 返回的 `server_version` 核对运行版本。

- 只安装或更新环境时加 `--no-register`，脚本会跳过客户端注册和使用指引安装。
- 需要重建环境或原环境低于 Python 3.12 时，运行 `./scripts/setup_env.sh --reinstall`。
- 用 `--torch-index-url` 指定安装源。Linux x86-64 看不到 NVIDIA 显卡时，脚本默认安装 CPU 版 PyTorch。
- 需要图像、文本或视频依赖时加 `--vision`。

<a id="weights"></a>

### 获取 BrainToken 1221 权重

[团队代码仓库](https://github.com/BAAI-Brain-Inspired-Group/braintoken)提供 Python 包和示例数据。[Hugging Face 模型集合](https://huggingface.co/collections/baai-brain/braintoken-1221-6b267adf9fb1ac3abf066658)提供四个独立的模型。MCP 已内置推理代码，按任务下载所需的权重即可。

| 数据 | Hugging Face 仓库 | 本地子目录 |
|---|---|---|
| 人类神经信号 | [baai-brain/braintoken-1221-human](https://huggingface.co/baai-brain/braintoken-1221-human) | `human/` |
| 猕猴神经信号 | [baai-brain/braintoken-1221-monkey](https://huggingface.co/baai-brain/braintoken-1221-monkey) | `monkey/` |
| 小鼠神经信号 | [baai-brain/braintoken-1221-mouse](https://huggingface.co/baai-brain/braintoken-1221-mouse) | `mouse/` |
| 连续行为和生理信号 | [baai-brain/braintoken-1221-behavior](https://huggingface.co/baai-brain/braintoken-1221-behavior) | `behavior/` |

编码新记录前，先用 `server_status()` 查看本地目录、权重是否齐全和下载大小。调用 `download_braintoken_weights(route=...)` 时，按需选择 `human`、`monkey`、`mouse` 或 `behavior`。工具只下载所选模型的配置和权重，约 2.6 至 3.2 GB，校验 SHA-256 后即可使用。再次调用会校验本地文件。如果下载长时间停滞，可在服务环境中设置 `HF_HUB_DISABLE_XET=1`，重启后再试。读取 BrainRosetta 归档中的词元和码本向量无需下载模型。

- **目录**　每个子目录保留原名 `config.json` 和 `model.safetensors`。旧版 `ema.safetensors`、`encoding_spec.json`、`COMPLETE.json` 仍可整套使用。两种格式请分目录存放。公开配置以 1221 版为准，MCP 会拒绝未经验证的新配置。
- **路径**　启动 MCP 的进程需要读到环境变量。工具参数 `route_override` 直接指向一个模型目录。未指定时，MCP 按 `BRAINMU_WEIGHTS_DIR`、`BRAINTOKEN_WEIGHTS`、[配置文件](../configs/default_assets.toml)的顺序查找父目录。新安装默认使用 `~/.cache/braintoken/weights`。如果项目中已有 `assets/weights`，则优先沿用。桌面客户端可在 MCP 配置的 `env` 中填写绝对路径。
- **检查**　让智能体调用 `server_status()` 查看实际解析的路径、格式和配置中声明的 SHA-256。首次加载会校验权重文件。调用 `server_status(run_selftest=true, selftest_routes=["human"])` 可核对模型、输入画布和参考 ID 的一致率。若显示 `present=false`，先查看 `path` 和 `error`。不同设备上的浮点舍入可能影响个别 ID。需要逐项对照时，用[脑电样例](../examples/README_CN.md#representations)的 `--compare` 在同一台机器上复核。
- **设备**　`BRAINMU_DEVICE` 默认 `auto`，可指定 `cpu` 或 `cuda:0`。多路轮换时可设 `BRAINMU_MAX_RESIDENT_ROUTES=1` 限制常驻模型数。视觉编码的 `so400m` 与 `large` 分别读取 `BRAINMU_SIGLIP_DIR` 与 `BRAINMU_SIGLIP_LIGHT_DIR`。`auto` 优先使用本地模型，缺少时可下载配置中的备用模型。显式传入 `hf-hub:` 编号时使用指定仓库。

<a id="clients"></a>

## 连接客户端

使用默认安装方式后，在数据目录开启新会话即可检查工具。手动注册时，使用运行客户端的机器可访问的绝对路径。

### Codex

```bash
codex mcp add brainmu -- /path/to/brainmu-mcp/scripts/run_stdio.sh
```
使用自定义权重目录时，在服务的环境变量中设置 `BRAINTOKEN_WEIGHTS`。

建议在 `~/.codex/config.toml` 的 `[mcp_servers.brainmu]` 段补充超时参数，防止大批量窗口编码时客户端提前超时。

```toml
[mcp_servers.brainmu]
command = "/path/to/brainmu-mcp/scripts/run_stdio.sh"
startup_timeout_sec = 60
tool_timeout_sec = 3900
supports_parallel_tool_calls = false
```

执行 `codex mcp list`，确认 `brainmu` 已启用后开启新会话。

### Claude Code

```bash
claude mcp add --scope user brainmu -- /path/to/brainmu-mcp/scripts/run_stdio.sh
```

或者写入 `~/.claude.json`（团队共享项目也可写入项目根目录 `.mcp.json`）。

```json
{
  "mcpServers": {
    "brainmu": {
      "type": "stdio",
      "command": "/path/to/brainmu-mcp/scripts/run_stdio.sh"
    }
  }
}
```
在交互界面输入 `/mcp` 检查连接。

<a id="skill"></a>

### 更新使用指引

[内置指引（英文原文）](../skills/brainmu-neural-analysis/SKILL.md)通过资源 `brainmu://skill/brainmu-neural-analysis` 和提示 `brainmu_analysis_workflow` 提供。以下命令会更新检测到的客户端。只更新一个客户端时加 `--client codex` 或 `--client claude`。注册命令和安装脚本也支持此参数。

```bash
.venv/bin/brainmu-mcp --install-skill
```

### 选择可用工具

本地 stdio 服务默认提供 17 个工具。查看 `server_status` 返回的 `optional_tools`，了解各可选工具的用途和启用状态。用 `--all-tools` 同时启用[工具表](#tools)中的 7 个可选工具。

启动时加 `--read-only`，只提供不写分析文件的工具。用 `--tools` 后接空格分隔的工具名，可指定客户端能看到和调用的工具，其中可以包含可选工具。两个参数同时使用时取交集。服务进程仍使用当前系统账户的文件权限。查询在线目录时会访问 BrainRosetta。

<a id="http"></a>

### 在本机使用 HTTP

先在一个终端启动服务。路径以服务端为准。服务没有内置身份验证，本机使用时请保留回环地址。HTTP 默认提供 16 个工具，省去需要本机账号的数据集下载工具。要在启动时预加载人类模型，先下载权重，再加 `--preload human`。

```bash
.venv/bin/brainmu-mcp --transport streamable-http --host 127.0.0.1 --port 8765
```

在另一个终端运行所用客户端对应的命令。

```bash
codex mcp add brainmu --url http://127.0.0.1:8765/mcp
claude mcp add --scope user --transport http brainmu http://127.0.0.1:8765/mcp
```

<a id="inputs"></a>

## 支持的输入

智能体先按数据格式读取事件表、成像文件或电压记录，并用 `get_model_contracts` 核对字段，再将所需数组整理成 NPZ。保留原始行号、计量单位和时间起点，方便核对。

| 权重路线 | 条目键（`entry`） | 单位与输入要求 |
|---|---|---|
| **人类 `human`** | `human/eeg`、`human/ieeg` | 伏特 `V`（iEEG 另支持 `ieeg_au`），采样率 `128–1024 Hz`，画布 `256 × 3840` |
| | `human/meg` | 磁强计/轴向梯度计 `T`，平面梯度计 `T/m`，三槽同行，采样率 `300–1200 Hz` |
| | `human/fnirs` | 含氧 `hbo` 与脱氧 `hbr` 摩尔浓度 `M`，同一光源–探头对同行两槽，`4–10 Hz` |
| | `human/fmri_dynamic`、`human/fmri_static` | `MNI 2mm RAS (97×115×97)` 标准模板空间体积与配套脑掩膜 |
| **猕猴 `monkey`** | `monkey/eeg`、`monkey/ieeg` | 伏特 `V`，采样率 `128–1024 Hz` |
| | `monkey/spike` | 每格放电计数 `spike_count` 或放电率 `spike_rate`（需传 `bin_size_s`），`5–60 Hz` |
| | `monkey/calcium` | 仅接受推断钙事件 `event`（拒绝原始 `dff`），`1–30 Hz` |
| | `monkey/fmri_dynamic`、`monkey/fmri_static` | `MEBRAIN 1mm RAS (102×102×102)` 标准模板空间体积与配套脑掩膜 |
| **小鼠 `mouse`** | `mouse/eeg` | 伏特 `V`，单行画布 `1 × 5120`（多导联自动分块拼接） |
| | `mouse/calcium` | `dff`（槽 0）与 `event`（槽 1）按细胞名同行配对，`1–30 Hz` |
| | `mouse/spike` | 每格放电计数 `spike_count`（需传 `bin_size_s`），`5–60 Hz` |
| **行为 `behavior`** | `behavior/continuous` | 三物种共用的连续生理/行为时序（`emg`、`ecg`、`eog`、`eye_pos`、`running_speed`、`psg_spo2` 等 178 个变量） |

<a id="tools"></a>

## 工具一览

**默认工具（本地 stdio）**

| 工具名 | 功能说明 |
|---|---|
| `server_status` | 查看服务版本、推理设备、模型目录和下载大小，可选加载指定模型并与参考值核对 |
| `download_braintoken_weights` | 下载或校验一个 BrainToken 模型 |
| `get_model_contracts` | 查询 16 个条目的 `.npz` 字段规范、单位、采样率范围和 178 个行为变量 |
| `validate_prepared_input` | 检查输入字段、形状、幅度、光极配对和采样率。结合通道名和采集记录确认矩阵方向与单位 |
| `encode_neural` | 用 FP32 按窗编码并拼接分块结果，生成含词元、表征及物理时间或试次顺序的 `NeuralBundle` |
| `search_brainrosetta_datasets` | 查询平台数据集、访问要求和数据就绪状态 |
| `download_brainrosetta_dataset` | 在本地下载数据集并列出可用的 v1 归档 |
| `inspect_brainrosetta_dataset` | 查看本地 v1 数据集清单、样本编号和事件类型 |
| `import_brainrosetta_session` | 直接读取现成词元，按样本或事件生成 NeuralBundle |
| `inspect_neural_bundle` | 读取已保存的表征、时间范围、试次与归一化范围 |
| `align_to_neural_windows` | 按试次或神经窗口定位原表行号、匹配离散事件或汇总连续观测 |
| `select_neural_tokens` | 按试次、时间、通道、区域标签或体素掩膜取出词元和已保存的表征 |
| `decode_and_qc` | 重建信号并计算质量指标，在适用的频段比较重建误差功率与输入功率 |
| `reconstruct_fmri` | 联合解码动态和静态词元，还原整段或单个样本的 BOLD 强度 |
| `relate_neural_representations` | 比较各表征、归一化统计量和配对测量之间的相似性 |
| [`compare_neural_representations`](#readouts) | 用相同的试次和划分比较各表征及其组合对单个目标的预测效果 |
| `run_multivariable_decoding` | 多变量交叉验证、跨被试和跨会话分类、原始信号与词元的配对对照 |

**可选工具**

| 工具名 | 功能说明 |
|---|---|
| `assess_and_preprocess_signal` | 检查电压信号质量，保存有效采样点掩码和滤波结果 |
| `run_standard_neuro_analysis` | 分析各阶段相对基线的功率变化和频带包络 |
| `summarize_neural_bundle` | 标出振幅异常的通道和相邻窗口表征变化较大的时刻 |
| `analyze_neural_probe` | 跨模态超前—滞后曲线与循环时间错位检验 |
| `encode_visual_siglip` | 视频/图像抽帧提取时间对齐的 `SigLIP2` 特征与零样本语义匹配曲线 |
| `analyze_latent_trajectories` | 三维状态空间轨迹（含底面投影）、三维正交 Procrustes 共演化与 RDM/RSA 分析 |
| `interpret_task_representations` | 对比通道组与目标变量的关联，聚类并查看代表性窗口 |

<a id="outputs"></a>

## 读取编码包与质检结果

读取工具结果时，可直接用 `structuredContent`，也可解析一次 JSON 文本。调用失败时检查 `isError`。输入校验成功返回诊断结果后，检查 `status` 并修正输入错误，再开始编码。

`encode_neural` 输出目录内所有文件均为标准 NumPy/JSON 格式，可以用脚本直接读取。
- `manifest.json`：条目名称、权重 SHA-256、实际采样率、词元时间步长及通道名列表。
- `tokens_and_side.npz`：离散码本 `ids_flat [N_tokens, 8]`、网格坐标 `coordinates_flat`、逐词元物理时间 `token_times_s_flat`、逐窗时间 `window_times_s [W, 2]` 及还原物理量纲所需的 `physical_scale / physical_offset`。
- 对齐目标用 `window_times_s`。重采样读到窗外信号时，`window_source_times_s` 会记录扩展后的原始采样区间。交叉验证据此剔除与测试集共用信号的训练行，每折的 `shared_context_purged` 记录剔除数。旧版重采样数据需要从原始记录重新编码，再生成筛选结果和读出文件，才能使用这项检查。
- 本地编码的传感器和行为数据可用 `select_neural_tokens` 的 `representation=["ids", "side_info"]` 取出每窗、每槽、每行的均值 `window_mean` 和对数尺度 `window_log_scale`。对数尺度按 `log1p(abs(window_scale))` 计算。用 `np.searchsorted(z["source_window_indices"], z["window_indices"])` 查找每个词元对应的统计量。即使只取窗内一小段，统计量也覆盖整个编码窗口。新版文件含有效行标记 `window_row_valid` 和单位 `side_units`。按通道或脑区筛选时，未选位置的统计量填为 NaN。v1 归档按源编码段取统计量，功能磁共振使用整段扫描的统计图。
- `window_prequant_mean.npy`、`window_codevec_mean.npy` 保存每窗的 64 维均值。按需导出的 `window_encoder_mean.npy`、`window_decoder_mean.npy` 保存每窗的 1024 维均值。逐词元向量保存在 `<数组名>_flat.npy`，数组名见[五种表征](#representations)。

### 预处理后，哪个文件交给模型？

物理量相关系数按每个窗口内的每个通道计算，覆盖所有信号槽。原始与重建序列都要有变化，且至少有 9 个有效配对采样点。`qc_metrics.physical_domain.n_channel_windows` 给出纳入统计的通道与窗口组合数。 `qc_metrics.spectral_band_error_over_input` 在归一化信号上计算，用每个频段的重建误差功率除以该频段的输入功率，比值越小，相对误差越小。

重建质检用 `source_sha256` 核对参考输入。旧编码包缺少指纹时，请自行核对信号来源。保存物理量重建时，`window_<index>` 和可用的 `reference_<index>` 共用采样网格，文件同时保留采样率、单位和通道信息。

`assess_and_preprocess_signal` 为电压信号生成两份文件。请用 `input_unit` 或 `unit` 明确标注 `V` 或 `uV`。

`run_standard_neuro_analysis` 只使用通过质检的样本和完整有效的频谱帧。用 `baseline_window_s=[起点, 终点]` 指定相对记录起点的秒数，区间左闭右开。省略时优先使用首个阶段。重复阶段名下的 `blocks` 保留每段结果，并按有效数据汇总。

| 文件 | 用途 | 信号内容 |
|---|---|---|
| `brainmu_clean_input.npz` | 传给 `encode_neural` | 好道保留输入波形，统一换算为伏特。坏道和缺失采样点置为 `NaN` |
| `clean_neuro_signal.npz` | 传统频谱分析、解码中的频段功率基线 | 按设置滤波、重参考和回归眼电 |

此前生成的 `brainmu_clean_input.npz` 使用去噪波形。若要采用新版输入，请从原始数据重新预处理并编码到新目录。每次编码要求输出目录为空或尚未创建。下游工具依据 `manifest.json` 选择特征，忽略未声明的可选文件。

### 长记录需要手工分块吗？

按问题所需的时间范围和模型训练窗长选择 `window_s`，用 `stride_s` 指定步长。检查 `effective_window_s`、`effective_stride_s`、`n_partial_windows` 和逐窗的 `window_partial`。保留短尾窗时，若网格不一致，默认读出改用 `mean` 并返回 `layout_notice`。保留空间或时间位置需要相同网格。严格复现逐窗推理时，设置 `batch_strict_repro=true`。

单组信号用 `data`，多组信号用 `groups` 和对应的 `data_<组名>`。各组采样率可以不同，时长之差须在 1 微秒以内。

一个连续记录或一组预切窗可以直接交给 `encode_neural`。工具先确定时间范围，再按批准备模型输入、提取特征并写入同一个 NeuralBundle。需要作为独立样本的试次仍要在输入中保留边界。等 `manifest.json` 写完后再读取结果。按原采样率连续分窗时，工具将窗长换算为整数个采样点，末窗可以短于设定窗长。如果有实测时间戳和末格结束时间，请传入 `timestamps_s` 和 `t_end_s`。

`decode_and_qc` 默认最多抽取 8 个窗口。需要完整重建时，将 `save_reconstructed_physical` 设为 `true`，将 `max_eval_windows` 设为编码包中的 `n_windows`。比较两路信号前，检查各自的 `all_windows_decoded`。重建文件会保存总窗数 `total_windows`、实际解码的窗号 `evaluated_windows` 和对应的 `window_times_s`。按原始时间配对，跳过 `window_<窗号>` 数组中用 NaN 填充的部分。

- 编码会将较大的 NPZ 成员解包到系统临时目录，按需映射读取。请给 `TMPDIR` 留出大数组解包后和待压缩字段所需的空间。正常结束和异常退出时自动清理临时文件。
- 输出仍是标准 NPY 和 NPZ。窗口均值适合先浏览整段记录。读取逐词元特征时可用 `np.load(path, mmap_mode="r")` 按行切片。大数组质检的 `abs_p99` 使用等间隔抽样，报告包含样本数和步长。有效值比例逐点统计。
- `manifest.encode_seconds` 从输入校验开始计时，包含模型加载和文件写入。比较运行速度时，请保持设备、权重加载状态、输入和所选表征一致。

<a id="examples"></a>
<a id="representations"></a>

## 提取和使用表征

调用 `encode_neural` 编码新记录，或用 `import_brainrosetta_session` 导入已有词元。两者都返回 `bundle_dir` 和表征清单。继续上一次分析时，把这个目录交给 `inspect_neural_bundle`。用 `token_representations` 查看逐词元表征，用 `window_features` 查看逐窗均值。`clock_source`、`has_trial_ids` 和 `normalization` 分别给出时钟、试次编号和归一化范围。

| 表征 | 每个词元的维度 | 含义 |
|---|---|---|
| `encoder_features` | 1024 | 编码器末层连续表征 |
| `prequant` | 64 | 量化前的投影向量 |
| `ids` | 8 | 八个码本各自的离散编号 |
| `codevec` | 64 | 量化后的码本向量 |
| `decoder_features` | 1024 | 解码器末层连续表征 |

编码时用 `representations=["encoder_features", "prequant", "decoder_features"]` 保存全部五种表征。提取时把所选名称作为 `representation` 传给 `select_neural_tokens`。各数组的同一行对应同一个词元。可按[脑电操作步骤](../examples/README_CN.md#representations)核对五种表征的时间和位置。

<a id="alignment"></a>

## 怎样对齐行为、视频与神经窗口？

每个文件只放同一条时间轴上的一段记录，时间单位为秒，区间含起点、不含终点。连续 EEG 等信号提供 `timestamps_s [T]` 后，工具按实测采样时刻计算窗口和词元边界。边界落在两个采样点之间时按采样位置线性插值，最后一点的右边界默认按一个采样周期推算。若知道末格实际结束时刻，随 `timestamps_s` 传入 `t_end_s`，恰好位于该时刻的事件归入下一段。遇到超过标称周期 1.5 倍的采样间隔，先分段或在缺失处补齐时间轴并把信号标成 NaN。

调用 `align_to_neural_windows` 时，在已有神经窗口 `bundle_dir` 和试次表 `trials_npz_path` 中选一个作为时间基准。试次表用唯一的 `trial_id`、`onset_s` 和正的 `duration_s`，可以加重复的 `stimulus_id`。整理事件表时，把刺激类别和刺激编号分列保留，避免同类刺激或重复呈现被合并。传入 `trial_window_s` 时，窗口相对各试次起点计算。例如，同一张表可以用刺激呈现期筛帧，用更长的响应窗口匹配按键。具体操作见[对齐检查](../examples/verify_mcp.py)。

| `samples_npz_path` 的内容 | 工具如何处理 |
|---|---|
| 只有递增的 `timestamps_s` | 给出每窗在原表的行号范围，适合先定位视频帧或眼动样本 |
| 另有数值 `values [N]` 或 `[N,D]` | 输出每窗均值 `targets`。空窗保留 NaN，拟合前核对 `nonfinite_windows` |
| 带唯一的 `event_id [N]`，可选 `values` | 按离散事件处理，允许同刻多条。保留全部原始顺序和标签，报告窗外事件数 `unmatched_events` 和多个窗共用的事件数 `shared_events` |

时间信息 `clock_json` 是标量，用 `json.loads(z["clock_json"].item())` 读取。所有窗口均左闭右开。读取第 `i` 个试次时，用 `lo, hi = z["sample_ranges"][i]` 得到原表切片 `[lo:hi]`。`sample_counts[i]` 为零时仍保留该试次。离散事件可按同一切片取 `event_id`、`event_times_s` 和可选 `event_values`，从匹配时间减去 `onset_s[i]` 即得到相对时间。

三个工具 `align_to_neural_windows`、`encode_visual_siglip` 和 `select_neural_tokens` 都接受 `sync_points_s`。每一对是同一事件的 `[外部时刻, 目标时刻]`（秒）。目标通常是神经记录的时钟。直接对齐到试次表时，目标是试次表的时钟。同钟可省略，一对校正起点，两对及以上拟合线性漂移。三对及以上才能用拟合残差检查锚点是否吻合。默认最大残差为 0.01 秒，可用 `max_residual_s` 调整。两个及以上锚点时，`extrapolated_points` 统计锚点范围外的采样点或试次起点。时钟重置前后要分别处理。

<a id="selection"></a>

### 怎样取出某个试次的词元？

用 `inspect_neural_bundle(describe=true)` 查看 `description.channel_names` 和可用的 `region_labels`。按原名选择通道或脑区。名称列表最多展示 128 项。

用 `select_neural_tokens` 读取已有 NeuralBundle，无需加载模型。试次表 NPZ 用唯一的 `trial_id`、`onset_s` 和正的 `duration_s`。重复出现的刺激需要独立试次编号，可用 `stimulus_id` 保留原刺激编号。提供 `trial_window_s` 后，按映射后的事件起点加上这段相对时间，覆盖原始持续期。`trial_match="auto"` 在词元包有试次编号时按编号匹配，否则按时间匹配。用 `"id"` 要求编号一致，或用 `"time"` 在共同的物理时钟上按时间匹配。

- `time_range_s` 在神经记录的绝对时钟上裁剪范围。`time_mode="overlap"` 取与区间有交集的词元，`"center"` 按词元中心归属，`"contained"` 要求整个词元都在区间内。轨迹和表征解释工具的 `stages` 用相对首窗起点的秒数，未覆盖的时刻单独计数。
- `trial_ids` 可选部分试次。给预切窗编码时可传 `trial_id [W]`。相同试次的多个窗可复用一个编号。若还要按物理时间查询或与外部信号对齐，请同时传 `window_times_s [W,2]`，每窗时长应与采样数和采样率一致。
- `channels` 使用原始通道名，`regions` 使用编码时传入的 `channel_regions [C]`。坐标用 `channel_xyz [C,3]` 配合 `space` 和 `xyz_unit`（m、cm 或 mm）。多传感器组为数组字段添加组名后缀，如 `channel_xyz_mag`。查询只匹配该词元内实际有观测的通道。多个传感器可能共享同一词元，传感器坐标和皮层源位置要分开解释。
- 查询结果里的 `token_sensor_bits` 记录每个词元中实际有观测的通道。用 `np.unpackbits(z["token_sensor_bits"], axis=1, bitorder="big")` 展开。在同一位置块内，通道对应的位索引为 `channel_slots * patch_shape[0] + channel_rows % patch_shape[0]`。
- fMRI 使用 `roi_npz_path`，文件包含原图网格上的二值 `roi_mask [X,Y,Z]`、`affine` 和 `space`。可再传同格式的 `support_npz_path` 限制在两种分析共同覆盖的体素内。工具核对坐标系和网格，再按画布裁剪位置映射。输出含原图上的 `voxel_bounds`、`frame_pairs`、块内命中的 `roi_voxel_count` 和整块有效脑体素数 `valid_voxel_count`。一个词元常混合 ROI 内外信号。动态查询按帧的物理时间匹配，血氧反应的延迟由实验设计决定，工具不自动平移。静态词元只能按整段取。
- 默认返回 `ids`，可另选 `encoder_features`、`prequant`、`codevec` 或 `decoder_features`，也可以传入名称列表。同一个词元命中多个试次时只存一份，用 `trial_offsets` 和 `trial_token_indices` 查每个试次的局部行号。重叠编码窗中来自不同上下文的词元保留各自的全局 `token_indices`。没有匹配的试次仍有一行索引，查看 `empty_trials`。输出路径必须是新文件。
- 旧包仍可按已有的时间信息取词元。需要新增的通道观测位图或 fMRI 空间信息时，用原始输入重新编码到新目录。

<a id="fmri"></a>

## fMRI 应该按整段还是按事件输入？

**时间起点。** 如果扫描做过切片时间校正，将配套说明文件中的 `StartTime` 以原名或 `t_start_s` 写入输入文件。原始帧号从 0 算起，第 i 帧的校正参考时刻为 `t_start_s + i * tr_s`。名义采集起点则为 `i * tr_s`。工具会在 `time_origin_source` 中标明采用的字段。未提供时会提示使用零起点。两路编码使用同一份输入，静态编码也要保留原始帧号和信号。

**每次扫描单独输入。** 动态表征和静态表征都使用整个 run 的体素统计量。只研究几个事件时，保留完整的 `run`，通过 `frame_pairs` 指定需要编码的帧。这样同一帧在不同事件中有相同的归一化基准。按事件划分训练集和测试集时，也应考虑它们共享的整段统计量。

1. 把四维数据整理成 `[T, X, Y, Z]`，并核对原图与模板掩膜的 affine、方向和体素大小。要按 ROI 查询，编码时请传 `space` 和 `affine`（4×4，体素坐标到世界坐标，单位 mm）。提供 `template_affine` 后还会核对模板与原图的网格是否一致。
2. 从采集记录、配套 BIDS JSON 和任务代码核实 `tr_s`。时间原点 `t_start_s` 默认是 0，应与事件表使用同一时钟。已做切片时序校正的数据要检查上游是否已经处理过时间偏移。
3. 动态窗口默认每两帧一组，奇数帧时保留最后一帧。可用整数 `frame_pairs [W, 2]` 选取一帧或相邻两帧，含起点、不含终点。例如 TR 为 1.75 秒且时间从零开始时，`[[3, 5], [5, 7]]` 对应 5.25–8.75 秒和 8.75–12.25 秒。静态词元描述整段的均值和对数尺度图，时间范围覆盖整个 run。两种模式都省略 `window_s` 和 `stride_s`。
4. 回填解码体素时，用 `manifest.volume_placement.destination` 选出模型画布中的有效区域，放回模板的 `source` 区域。每个轴的范围均为左闭右开。空间位置映射与恢复 BOLD 原始强度是两个独立步骤。

**只有公开片段时**，可直接输入 [BrainToken 的 human_fmri.npz](https://github.com/BAAI-Brain-Inspired-Group/braintoken/blob/main/examples/data/README.md#human-fmri)。文件用 `frames [K,X,Y,Z]`、递增的原始帧号 `frame_indices [K]` 和总帧数 `n_frames` 标记片段，并提供整段的 `brain_mask`、`mean_volume`、`std_volume`、`std_floor`、`global_mean`、`global_std` 和 `tr_s`。直接把两帧当成完整 run 会改变归一化结果。编码时会核对掩膜内统计量，在帧号不连续处拆窗。若要复现原有双帧词元，请保留原来的帧配对。按 ROI 查询前，请从数据来源核实并补上空间名称。

<a id="fmri-reconstruction"></a>

### 怎样从两组 fMRI 词元恢复 BOLD？

`reconstruct_fmri` 将静态词元解出的均值和尺度图用于动态信号的反归一化。提供新文件名 `output_npz_path`，再按数据来源选择输入。

- **完整 run**　提供 `dynamic_bundle_dir` 和 `static_bundle_dir`。两包需由同一份完整输入生成，动态窗口必须恰好覆盖每一帧一次。工具核对数据指纹、权重、时钟、掩膜和空间位置，输出原网格上的 `run [T,X,Y,Z]` 与 `brain_mask`。完整扫描和片段的重建文件都保存按原始时间排序的 `frame_pairs`。旧包缺失指纹或强度统计量时需要重新编码。评价动态保真度时请报告逐体素时间相关，并与重复均值图的空间相关比较。
- **带原始帧号的片段**　动态包和静态包使用同一份片段及整段统计量。输出 `frames`、`frame_indices` 和 `n_frames`，跳过的帧不会补零。用 `t_start_s + frame_indices * tr_s` 取各帧时刻。返回值 `output_key` 和 `output_shape` 给出实际数组名和形状，`run_shape` 指原始扫描。
- **BrainRosetta 样本**　提供本地 `dataset_dir`、`session_id`、`sample_id`。输出 `cropped_run`、`frame_times_s` 和 `patch_mask`。最后一组若只有一帧，输出中会去掉填充帧。块级掩膜只能标识含信号的空间块。精确 ROI 统计需要原始体素掩膜和 affine。样本间可有重叠和缺帧，拼接前要按源帧核对覆盖范围，并确认 BIDS 时间原点。

<a id="rosetta"></a>

## 怎样从 BrainRosetta 获取数据？

用 `search_brainrosetta_datasets(query=...)` 搜索数据集。再单独传入选中条目的 `uri_name`，查看 `data_ready`、许可、平台标注的大小和预览页。下载 Open Access 数据也要登录。标有 Request Access 的数据集还要先在详情页申请，获批后才能下载。

安装脚本会装好[官方下载器](https://pypi.org/project/brainrosetta-downloader/)。请在 [BrainRosetta](https://brainrosetta.baai.ac.cn/home) 注册，通过 **View Access Key** 获取个人密钥，在仓库根目录的 Bash 终端登录一次。客户端会将凭据保存到 `~/.brainrosetta/config.json`。请勿在对话或工具参数中填写密钥。

```bash
(
  umask 077
  .venv/bin/python -c 'from getpass import getpass; from brainrosetta_downloader.sdk import login; login(getpass("BrainRosetta AK: "), getpass("BrainRosetta SK: "))'
)
```

在本地 stdio 服务中调用 `download_brainrosetta_dataset(uri_name=..., output_dir=...)`，指定一个新目录。工具使用本机账号下载完整数据集，核对 v1 归档的会话元数据和码本，检查分片是否存在且非空。返回的 `archives[].dataset_dir` 可能有多个。HDF5 等其他格式只统计文件数和大小。下载时间可能超过一小时或客户端超时时限时，可用 `search_brainrosetta_datasets(uri_name=...)` 查询已就绪的数据集，在激活环境后执行返回的 `datasets[0].download_command`。HTTP 服务不提供账号下载工具。

目录查询和文件传输使用不同的域名。如果使用代理，请检查服务进程的 `HTTPS_PROXY` 和 `HTTP_PROXY`。官方传输程序可能通过 HTTP 下载文件，请使用可信的网络和代理。

按关键词搜索时，`total` 是名称、URI 和简介筛选后的命中数，`catalog_total` 是平台返回的条目数。下载成功后，即使清单校验失败也保留文件。查看 `warnings` 和通过校验的 `archives`。传输失败时，错误信息会标明已保留的部分文件目录。

<a id="reuse"></a>

### 怎样使用 BrainRosetta 归档？

- 将本地 `neurotoken_dataset_v1` 目录交给 `inspect_brainrosetta_dataset`。按 `next_local_offset` 翻页读取 `local_session_ids`。完整目录用 `next_offset`。指定 `event_type` 后，逐页核对各人、各会话、各划分和各模态通过样本质检后的标签计数及 `omitted_entries`。指定 `session_id` 可查看单个会话。
- 选择模态后导入到空目录。默认每个有效样本一窗。指定 `event_type` 后，每个样本内的匹配事件条目占一行。一个实验事件可能被切到多个样本。检查 `incomplete_windows` 计数和逐窗的 `window_incomplete`。多会话评分排除不完整的事件窗。跨事件类型配对时核对样本编号、事件身份和各自可用的时间范围。
- `event_targets_npz_path` 指向与导入行对齐的目标。类别标签用 `target_kind="classification"`，连续数值用 `"regression"`。从原始标注核实数值的含义和单位。
- 已有词元可以直接取 `ids` 和 `codevec`。归档保留分段统计量时，用 `representation="segment_stats"` 提取。用每个词元的 `segment_indices` 索引 `segment_mean`、`segment_scale`、`segment_channel_valid` 和 `segment_times_s`。统计量覆盖整个编码段，可能包含查询时段之后的信号。

<a id="similarity"></a>

## 没有指定预测目标时，怎样探索表征之间的关联？

用 `inspect_neural_bundle(describe=true)` 核对窗长、间隙、词元数和归一化统计量的有效范围。把编码包目录、筛选结果 NPZ 或保存了特征的读出文件作为 `source_path` 传给 `relate_neural_representations`。在 `representations` 中列出至少两项表征或组合。读出文件有多个时间窗时用 `feature_window` 指定一个。

其他模态用下文相同的 `paired_npz_paths` 配对。可以直接使用 `align_to_neural_windows` 输出的数值文件，也可使用 `encode_visual_siglip` 设置 `align_to_bundle` 后返回的 `paired_npz_path`。先处理空窗。轨迹分析也可使用这两种文件。

线性 CKA 比较中心化后的相似性，Spearman RSA 比较观测间平方距离的排序。每条观测使用词元向量均值或各码本的编号频率。其他特征按列标准化，缺失的统计量用该列均值填补。组合时各成分的总方差相同。计算覆盖传入的全部观测，包括测试行。共享成分、高维特征和重复观测都可能抬高相似性。探索前应留出独立数据做验证。

观测少而维度高时，独立数据的线性 CKA 也可能接近 1。此时优先查看 `debiased_linear_cka`。它用 U 中心化校正偏差，结果可能为负。无法计算时返回 `null`。如果两边都是外部测量，`scope` 会标明这项比较只用了两份测量值。

<a id="readouts"></a>

## 怎样在同一批试次上比较不同表征？

1. 确定观测单位，用 `align_to_neural_windows` 对齐行为、视频或其他测量。检查试次编号、时间、缺失和重复匹配。
2. 在 `compare_neural_representations` 中传入 `bundle_dir` 比较整份数据。只分析部分时间、试次或通道时，用 `select_neural_tokens` 一起导出所需表征和统计量，然后将返回的文件路径传给 `selection_npz_path`。两个入口选一个。筛选结果只支持 `layouts=["mean"]`，按试次或源窗口取均值。整份编码包的网格固定时，还可比较 `grid`、`space` 和 `time`。先处理没有词元的试次。
3. 同时传入 `targets_npz_path` 和 `task_type`。分类用 `task_type="classification"`，目标 NPZ 放入 `labels`。回归用 `task_type="regression"`，目标 NPZ 放入一列 `targets`。文件中同时保存试次编号或物理时间。筛选后可直接传入完整表，按唯一的 `trial_id` 匹配。若共用物理时钟，也可按唯一区间匹配，起止时间各允许 1 微秒误差。独立时钟用 `recording_ids` 区分。
4. 把各个表征及其组合一起列入 `representations`。用 `+` 连接要合用的成分。其他模态也可作为预测变量。用 `paired_npz_paths` 给每份对齐的文件命名，再把这些名称写入组合。文件中的 `targets` 存放一列或多列数值。预测变量须与结果分开，排除预测时尚不可知的信息。
5. 在目标 NPZ 中用 `groups` 指定整组留出的单位，或用 `fold` 指定每行的测试折，−1 表示该行只用于训练。工具会从训练集剔除与测试集共享时间或编码上下文的观测。输出文件中的 `fold` 和 `fold_train` 记录每行的测试折和每折实际使用的训练行。

分类时，`recall_by_class` 按 `classes` 的顺序列出各类召回率。多个类别得分并列最高时平分权重。

连续记录可设置 `gap_s`，在同一时钟上额外排除靠近测试窗的训练窗。回归主指标 `r2_vs_train_mean` 将全部测试行的平方误差之和与各折使用训练均值预测时的平方误差之和相比。持平为 0，更差为负，基准误差为 0 时返回 `null`。同时看 `mae`、合并相关 `pearson_r` 和折内平均相关 `mean_fold_r`。折间均值差也会影响合并相关。加入成分会改变岭回归的正则化效果。先检查不同 `alpha` 下增益是否稳定，再用独立数据确认选中的结果。

| 数据来源 | 导出时选择 | 可单独读出 | 合并读出 |
|---|---|---|---|
| 本地编码的传感器或行为记录 | `side_info` | `window_mean`、`window_log_scale` | `side_info` |
| 保留归一化参数的 BrainRosetta 归档 | `segment_stats` | `segment_mean`、`segment_scale`、`segment_log_scale` | `segment_stats` |

合并读出将均值和对数尺度视为一个成分。把两者用 `+` 连接时，各自占一个成分。每个有变化的成分在训练折上获得相同的总方差。原始尺度用 `segment_scale`，对数尺度按 `log1p(abs(scale))` 计算。当尺度远小于 1 时，这个值接近原始尺度的绝对值。一个观测涉及多个编码段时，先做对数变换，再对每个通道的有效段取平均，每段只计一次。导出文件保留原值、索引和有效性信息，供其他聚合方法使用。

统计量覆盖完整的编码窗口或编码段。短时查询也可能用到查询范围之后的信号。导入时查看 `encoding_context`。事件只有 `train` 和 `test` 两种划分时，目标文件沿用该划分。其他划分请核对 `event_target_split`。

网格一致时，`layouts` 可选 `grid`、`space`、`time` 和 `mean`，依次保留时空两轴、空间轴、时间轴或只取均值。窗口大小不同或使用选择结果时用 `mean`，各词元等权。离散编号按各码本内的类别频率统计。对同一批词元，码向量均值可由这些频率线性计算得到。

<a id="continue"></a>

### 怎样接着已有结果分析？

- **保存表征。** 单次比较时设 `export_features=true` 并指定 `output_npz_path`。多会话分析用 `cohort.export_features=true`。预测文件会同时保存拟合前的各个成分，包括离散编号的稀疏频率矩阵。单次比较保存 `mean` 布局。保存了合并的归一化信息，也可以单独取出均值和对数尺度。
- 查看已有结果时，调用 `compare_neural_representations`，只传 `features_npz_path`，指向预测文件。工具列出各时间窗的分数、预测数组名和可用成分。只保存了预测的文件也能查看。
- 重新汇总预测时，从 `readout_json` 核对指标、汇总方式和预测类型。特征、标签或目标值、预测都按 `observation_id` 排列。只统计 `fold >= 0` 的行。读取旧文件时先查 `prediction_alignment`，旧版多会话预测按测试折拼接。
- 文件里有特征时，加上 `representations` 就能继续比较。多个时间窗用 `feature_window` 选一个。用 `baseline` 指定基线，工具返回各项指标减去基线的差值，MAE 降低表示误差减小。工具在原观测和划分上沿用条件相同的预测，标为 `prediction_source="saved"`。新组合、改变目标或正则化强度时需要拟合，标为 `"fit"`。旧文件缺少预测校验信息时，工具用已有特征重新拟合。0.5.0rc2 之前的多会话分类也会重新拟合，以消除旧版按物理量大小筛选特征的影响。多会话分类的逐人平衡准确率可在 `by_subject` 或逐人测试折中查看，只对测试数据涵盖全部类别的参与者计算。
- 换目标时传入 `task_type` 和 `targets_npz_path`，文件中用 `labels` 或数值 `targets`。添加预测变量时用 `paired_npz_paths` 和数值 `targets`。用原文件中的全部 `observation_id` 匹配，每个编号出现一次，顺序可变。单个编码包的读出还可以用原试次编号或物理时间窗添加预测变量。
- 工具会核对所选预测变量的来源，发现与目标共用同一文件时停止拟合。请另行排查目标的副本和衍生变量。
- **使用其他方法。** 从 `feature_info_json` 查数组名、形状和存储格式。第 `i` 折用 `train_rows_i` 和 `test_rows_i` 取行，`i` 从 0 开始。仅用训练行估计填补缺失值和标准化所需的参数。跨次比较时核对 `rows_sha256`、`folds_sha256`、`target_sha256`，同时确认数据来源、时间范围和方法。

<a id="cohort"></a>

## 怎样在同一批试次上比较词元和原始信号？

做多会话分类时，调用 `run_multivariable_decoding`，将 `dataset_dir` 指向归档根目录，传入 `cohort`。只使用部分会话时指定 `session_ids`。用 `event_type` 选择事件标签。标签属于人时用 `subject_label`，先对每人的有效窗口求均值，每人只贡献一次预测。根据研究问题选择留出单位。

用 `cohort.representations` 指定 `ids`、`codevec`、归档均值和尺度、空间特征或配对信号。可用 `+` 组合。先核对跨场次的通道顺序、单位和有效性。多会话分类先逐列标准化，再平衡各成分的总方差。单份数据的词元读出只对词元特征组做中心化和总方差缩放。比较各成分时应使用同一个分析入口。

| `scheme` | 训练集和测试集如何划分 | 平衡准确率如何汇总 |
|---|---|---|
| `original` | 严格使用指定的两个原始划分 | 合并所有留出预测 |
| `within_subject` | 每人用自己的训练会话预测自己的测试会话 | 先按人计算，再取平均 |
| `cross_subject` | 轮流留出一人，用其他人的训练会话预测该人的测试会话 | 先按人计算，再取平均 |
| `subject` | 按被试重新分组，最多五折 | 合并每折留出的预测 |
| `session` | 按会话重新分组，最多五折，同一人可跨折出现 | 合并每折留出的预测 |

前三种方式的 `train_split` 默认是 `train`，`test_split` 需填写完整名称。其他划分不会混入训练。后两种方式使用所选会话中的全部有效观测，忽略原划分，适合另做探索性分析。若训练集和测试集共用同一个会话，固定划分评测会报错。

按人预测标签时使用 `original` 或 `subject`。对照不同时间段时，在 `windows_s` 中指定相对各样本内事件起点的区间，查看 `timing` 中的事件边界和编码上下文。`time_mode="contained"` 要求整个词元落在区间内，归一化仍使用源编码段。

核对不同运行的 `validation.observations_sha256` 与 `validation.folds_sha256`，确认观测行和划分一致。查看 `sampling_unit`、`features` 和排除计数，再按 `prediction_alignment` 对照留出预测。事件分类的 `subject_summary` 给出每人等权的汇总结果，只纳入留出样本包含全部类别的人，并报告纳入人数。`report_path` 和 `predictions_path` 分别指向报告和预测文件。

**原始信号对照**　可将 `clean_npz_path` 指向 EEG 目录，将 `cohort.control_dir` 指向眼电等辅助信号目录。每个目录按会话存放 `<session_id>.npz`，包含 `session_id`、`data [C,T]`、`fs` 和 `channel_names [C]`。用与事件相同的记录时钟，提供 `timestamps_s [T]` 或 `t_start_s`，默认从零计时。EEG 用伏特，按通道名配对，坏道使用当窗同一频带有效通道的中位数填充。辅助信号可以使用独立采样率和通道表。跨会话比较时保持各自的特征列对应一致。

| `scores` 字段 | 特征 |
|---|---|
| `mean`、`frequency` | 窗内 64 维码本向量均值、8 个码本各自的 ID 频率 |
| `spatial`、`spatiotemporal` | 设置 `time_bins` 后按传感器位置块取均值，大于 1 时同时按等长时间段取均值 |
| `bandpower` | 每个 EEG 通道五个频带的对数功率，频带边界为 1、4、8、13、30、45 Hz，Welch 窗最长 2 秒，重叠 50% |
| `temporal` | 每个辅助通道的十个等长分段均值，去掉该窗的均值 |

所有表征共享训练集、测试集和类别平衡的岭分类器。仅在训练折上估计方差，去除近似常数列，按标准差缩放后除以保留维数的平方根，固定 `alpha=1`。输出目录须为空。`multivariable_decoding_report.json` 记录每折人数、剔除计数和分数。`predictions.npz` 保存各时间窗共用的被试编号、测试折号和真实标签，事件任务还保留会话和试次编号。用各时间窗的 `prediction_keys` 查预测，用 `source_observation_row` 将原始条目对应到观测。

<a id="decoding"></a>

### 怎样检查解码时的时间与分组？

指定 `fold` 后省略 `groups`。循环平移对照只在同一记录、同一预设折内进行，包括仅训练的那一组。每组至少需要两行。无需平移对照时用 `compare_neural_representations`。

- 在目标 NPZ 中保留生成目标时使用的 `window_times_s [W, 2]`。单目标和多目标解码逐行核对起止时间，容差为 1 微秒。提供 `trial_id` 时还会逐行核对已有试次编号。`target_alignment` 标明配对依据。至少提供一种配对依据。只有试次顺序时，使用唯一的试次编号。此时工具不估计以秒为单位的时延。视频缺帧的窗口会计入 `windows_without_frames`，请先检查时钟起点和覆盖范围。
- `groups [W]` 指定要整组留出的试次、受试者或时间块。多段记录分别从零计时时，另传 `recording_ids [W]` 区分时钟。只传多个记录编号时，按记录留出。两者都省略时，按连续时间块划分。
- 每一折仅用训练数据拟合标准化和降维。查看 `cross_validation.folds` 中的训练、测试和排除窗口数。分类还要检查 `folds_missing_training_classes`。时差按同一记录内成对窗口的中心计算，`temporal_lag_details` 给出秒数范围和配对数。正值表示神经窗口在前。

### 旧脚本如何读取新版指标？

单次记录的 `run_multivariable_decoding` 报告用 `feature_tiers` 把表征名映射到 `feature_ladder` 中的显示名称。读取量化前向量得分时用 `scores[report["feature_tiers"]["prequant"]]`，其中 `scores` 是对应目标的 `feature_ladder`。旧报告中标作 `Encoder (64d)` 的是量化前向量。`primary_tier` 标明主结果是否拼接了窗口统计量。

`analyze_neural_probe` 对单列目标报告 Pearson r，对多列目标报告平均余弦相似度，具体指标见 `block_cv_ridge_metric`。`block_cv_ridge_r2` 替代 `block_cv_ridge_r2_pc1`，对有变化的原始坐标逐列计算 R² 后取平均。`run_multivariable_decoding` 对多列目标也改为逐列算 Pearson r 后取平均。比较历史实验时请用同一版本重算。

残差 CKA 描述去除其他因素的线性关联后，剩余变化与神经表征的相似程度。若某因素可被其他因素完全解释，`descriptive_similarity.residual_cka` 对应值为 `null`，图中显示 `N/A`。

<a id="checks"></a>

## 复核安装与源码包

安装项目时选用 `test` 依赖组。在项目根目录用 `python -m ruff check src tests scripts examples` 检查代码。运行 `python -m pytest tests vendor/inference/tests -q` 和 `python examples/verify_mcp.py`。这两项检查使用 CPU，无需权重。配好四条路线的权重后，可用 `.venv/bin/python tests/test_formal_4routes.py` 通过 MCP 检查推理。

在 Git 工作区运行 `python scripts/package_release.py`，脚本会从 `HEAD` 选取公开文件，生成源码包并输出 SHA-256 校验值。

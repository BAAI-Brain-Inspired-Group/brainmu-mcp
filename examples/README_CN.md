# 验证 MCP 连接

[中文首页](../README_CN.md) · [使用手册](../docs/guide_CN.md) · [English examples](README.md)

完成[安装](../README_CN.md#installation)后，在仓库根目录运行以下命令。脚本会启动本地服务，把模拟的按键记录与试次表对齐，检查落在时间窗边界的按键归入哪个试次。这一步无需模型权重。

```bash
.venv/bin/python examples/verify_mcp.py
```

<a id="representations"></a>

## 单个脑电试次的五种表征

下面的示例会找出运动提示后 500 毫秒内覆盖 C3 的词元，导出每个词元的五种表征，并保留试次编号和时间戳。

请先配置[人类模型权重](../docs/guide_CN.md#weights)。下面的命令会下载 [BrainToken 脑电示例](https://github.com/BAAI-Brain-Inspired-Group/braintoken/blob/main/examples/01_human_eeg.ipynb)中的第一段记录。数据来自 G. Schalk 在 [PhysioNet 上发布的运动和运动想象脑电数据集](https://doi.org/10.13026/C28G6P)，记录编号为 S001R03。

```bash
(
  set -eu
  tmp=$(mktemp -d)
  trap 'rm -f "$tmp/human_eeg.npz"; rmdir "$tmp"' EXIT
  curl -fL https://raw.githubusercontent.com/BAAI-Brain-Inspired-Group/braintoken/main/examples/data/human_eeg.npz -o "$tmp/human_eeg.npz"
  .venv/bin/python examples/verify_mcp.py --eeg "$tmp/human_eeg.npz" --output c3.npz
)
```

这段脑电有 64 个通道，每个通道以 160 Hz 采集了 1,328 个样本。每个词元覆盖 8 个通道和 8 个采样点，因此整段记录共生成 1,328 个词元。运动提示出现在第 4.2 秒。在随后的 500 毫秒内，包含 C3 的通道组有 10 个词元完整落在窗内。脚本也会核对整段记录中首个词元的 8 个码本编号。

`--output` 必须指向新文件。如果已有 `c3.npz`，请换一个文件名。脚本只保存筛选结果，运行结束后会删除临时编码包。下表中五个数组的同一行都对应同一个词元。用 `token_indices` 和 `token_times_s` 可以查到它在原记录中的编号和时间区间。

| 阶段 | 数组 | 本例形状 | 用途 |
|---|---|---|---|
| 编码器末层 | `encoder_features` | 10 × 1024 | 检查投影前的上下文表征。 |
| 量化前 | `prequant` | 10 × 64 | 与量化后的向量对照，检查离散化带来的变化。 |
| 码本编号 | `ids` | 10 × 8 | 为语言模型准备词元序列，或在各码本内统计编号频率。 |
| 量化后 | `codevec` | 10 × 64 | 根据编号查表，再将每个词元的 8 个码本向量拼接起来。 |
| 解码器末层 | `decoder_features` | 10 × 1024 | 检查模型按物理单位重建信号前的上下文表征。 |

`encode_neural` 默认保存码本编号、码本向量和量化前的向量。要保存全部五种表征，请传入 `representations=["encoder_features", "prequant", "decoder_features"]`。每多保存一种 1024 维的 float32 表征，每个词元就多占 4096 字节。用 `select_neural_tokens` 提取时，可以给 `representation` 传一个名称或一组名称。

这个试次可用来检查词元筛选结果。模型编码时会看到完整的输入窗口，其中包括查询区间以外的采样点。比较预测效果时，应在各码本内把编号当作类别，并对各表征使用相同的试次、数据划分和读出方法。

要和官方 BrainToken 逐项核对词元编号、坐标和四种连续表征，请使用公开的人类模型权重，在同一台设备上运行两个实现。将 `BT` 设为本地 BrainToken 仓库的路径。

```bash
BT=/path/to/braintoken
PYTHONPATH="$BT/src" .venv/bin/python examples/verify_mcp.py --eeg "$BT/examples/data/human_eeg.npz" --compare
```

<a id="readouts"></a>

## 在自己的试次上比较表征

每个试次对应一个窗口、各窗口使用相同的传感器网格时，可以将编码包目录作为 `bundle_dir` 传给 [`compare_neural_representations`](../docs/guide_CN.md#readouts)。如果窗口大小不同，请用 `layouts=["mean"]` 在每个窗口内独立取均值。用编码包或筛选结果拟合时，须同时传入目标文件路径 `targets_npz_path` 和任务类型 `task_type`。

| MCP 参数 | 目标 NPZ 中的数组 |
|---|---|
| `task_type="classification"` | `labels`，每个试次一个类别 |
| `task_type="regression"` | `targets`，每个试次一个数值 |

同一个 NPZ 文件中须包含试次编号 `trial_id` 或物理时间区间 `window_times_s`。要按参与者或实验区块整组留出，可以用 `groups` 指定分组。也可以用整数数组 `fold` 指定每行的测试折。取值为 −1 的行只能用于训练。如果该行与某折的测试数据重叠，工具就会将它从该折的训练集中剔除。

要比较部分词元的表征，请用 `select_neural_tokens` 一次选出所需的全部成分，确保每个试次至少有一个词元。将输出的 NPZ 文件作为 `selection_npz_path` 传入，省去 `bundle_dir`，并设定 `layouts=["mean"]`。

工具默认比较所有已保存的阶段。可以用 `representations` 指定要比较的阶段，用 `+` 连接要合并的成分名称。请在同一批留出试次上比较单个成分和成分组合的预测效果。对网格固定的完整编码包，可用 `layouts` 指定保留哪些轴。`grid` 保留时空两轴，`space` 和 `time` 分别保留空间轴和时间轴，`mean` 对两轴取均值。

如果归档保留了归一化参数，可以选择 `segment_stats` 导出原始的 `segment_mean` 和 `segment_scale`。读出时，工具会根据原始尺度计算 `segment_log_scale`，再与均值合并为 `segment_stats`。本地编码的传感器或行为记录用 `side_info` 合并 `window_mean` 和 `window_log_scale`。这些统计量覆盖整个编码窗口，可以单独使用，也可以与某个阶段的表征组合。工具在训练折上将各个有变化的成分缩放到相同的总方差，按各码本内的类别频率表示离散编号。岭回归使用固定的正则化系数，默认值为 1。

- **分类**时，工具会合并各折的测试结果计算平衡准确率。`recall_by_class` 按 `classes` 的顺序列出各类召回率。多个类别得分并列最高时平分召回率权重，并列次数单独统计，不计入 `predicted_counts`。二分类时，建议同时查看各折 ROC AUC 的平均值和测试集中包含两类的折数。
- **回归**时，`r2_vs_train_mean` 以各折训练集的目标均值作为预测基准。工具会合并各折的测试结果计算 Pearson 相关系数，也会对折内相关系数取平均。计算这个平均值时，每折至少要有 3 个观测，且目标值和预测值在该折内都要有变化。无法计算的相关系数返回 `null`。建议同时检查平均绝对误差 `mae` 和目标值恒定的折数 `constant_target_folds`。

可以将预测结果另存到新的 NPZ 文件，按 `decoder_features_space` 这类键名读取。分类结果按 `classes` 的顺序保存未经校准的决策分数。回归结果为每行一个预测值。只用于训练的行填入 NaN。

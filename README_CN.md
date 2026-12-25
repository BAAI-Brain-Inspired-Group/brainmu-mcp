<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/logo-horizontal-dark.svg">
    <img alt="Brainμ MCP" src="docs/images/logo-horizontal-light.svg" width="520">
  </picture>
</h1>

<p align="center">
  <a href="README.md">English</a> ·
  <a href="docs/guide_CN.md">使用手册</a> ·
  <a href="examples/README_CN.md">运行示例</a> ·
  <a href="docs/guide_CN.md#tools">工具一览</a> ·
  <a href="https://github.com/BAAI-Brain-Inspired-Group/braintoken">BrainToken</a>
</p>

**Brainμ MCP** 是面向 AI 智能体的神经科学研究工具。它通过模型上下文协议（MCP）连接 BrainToken 模型和 BrainRosetta 数据平台。神经科学研究者和 AI 开发者可以用自然语言提出问题，和智能体一起分析数据、检验假设。

智能体可以用 BrainToken 将神经记录转化为离散词元和连续表征，也可以直接复用 BrainRosetta 中已有的词元。研究者可以用这些表征训练模型，探索神经活动与外界刺激、行为之间的关系。要了解词元化保留了哪些与任务相关的信息，可以对原始信号和重建信号做同样的神经科学分析，比较两者的结果。

<a id="examples"></a>
<a id="representations"></a>

> 从这段脑电中，取出运动提示后 500 毫秒内覆盖 C3 的词元。导出五种表征，保留试次编号和时间戳。

在[脑电示例](examples/README_CN.md#representations)中，这个请求会选出 10 个词元。每个词元覆盖包括 C3 在内的 8 个通道。五种表征的行序一致，方便逐行比较同一段信号在编码、量化和解码各阶段的变化。

<a id="installation"></a>

## 第一次使用

在 Linux 或 macOS 的仓库根目录运行以下命令。脚本会用 `uv` 在项目内安装 Python 3.12。也可以自行准备带有 `venv` 和 `ensurepip` 的 Python 3.12 或更高版本。

```bash
./scripts/setup_env.sh --no-register
.venv/bin/python examples/verify_mcp.py
```

示例会启动本地服务，把模拟按键记录分配给三个试次。预期按键数为 `[1, 2, 0]`，另有一次按键落在窗外。用 CPU 就能验证，无需下载权重或配置客户端。

接入 **Codex** 或 **Claude Code** 时，运行 `./scripts/setup_env.sh`。脚本会为检测到的客户端注册服务并安装[智能体使用指引](docs/guide_CN.md#skill)。重新连接后，让智能体调用 `server_status()` 核对服务版本、设备和权重。其他客户端请看[手动配置和 HTTP 接入](docs/guide_CN.md#clients)。

<a id="tools"></a>

## 从手头的数据开始

| 你手里有什么 | 接下来可以做什么 |
|---|---|
| 新采集的记录 | 核对[输入单位和采样率](docs/guide_CN.md#inputs)，下载[对应模型的权重](docs/guide_CN.md#weights)，再将整理好的数组编码。 |
| <a id="rosetta"></a>BrainRosetta 词元 | [查找数据集](docs/guide_CN.md#rosetta)或[打开本地归档](docs/guide_CN.md#reuse)。用 CPU 直接读取词元编号和码本向量，无需下载权重。 |
| 事件、行为或视频 | [对齐试次和时间窗](docs/guide_CN.md#alignment)，再[筛选同时段的词元](docs/guide_CN.md#selection)。 |
| <a id="fmri-reconstruction"></a>需要重建的信号 | [检查重建质量](docs/guide_CN.md#outputs)，或用[两组 fMRI 词元还原 BOLD](docs/guide_CN.md#fmri-reconstruction)。其他 v1 归档的波形分析需要原始记录。 |
| <a id="readouts"></a><a id="cohort"></a>多种表征 | [探索相似性](docs/guide_CN.md#similarity)，在相同的留出试次上[比较预测效果](docs/guide_CN.md#readouts)，或跨会话[与原始信号对照](docs/guide_CN.md#cohort)。 |

本地 stdio 服务默认提供 17 个工具，另有 7 个可选工具。详见[工具一览](docs/guide_CN.md#tools)和[安装验证](docs/guide_CN.md#checks)。

## 许可证

Brainμ MCP 采用 [Apache License 2.0](LICENSE)。内置推理代码的来源和署名见 [NOTICE](NOTICE)。[BrainToken 代码和模型权重](https://github.com/BAAI-Brain-Inspired-Group/braintoken#license)也采用 Apache 2.0。权重单独下载，数据集和示例记录各自适用原有许可及署名要求。

## 引用

如果你的研究使用了 BrainToken、它的代码或预训练权重，请引用 **BrainMU 1.0**。

```bibtex
@misc{brainmu2026,
  title = {{BrainMU 1.0}},
  author = {{BrainMU Team}},
  year = {2026},
  url = {https://brainmu.com}
}
```

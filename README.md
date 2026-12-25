<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/logo-horizontal-dark.svg">
    <img alt="Brainμ MCP" src="docs/images/logo-horizontal-light.svg" width="520">
  </picture>
</h1>

<p align="center">
  <a href="README_CN.md">中文</a> ·
  <a href="docs/guide.md">User guide</a> ·
  <a href="examples/README.md">Examples</a> ·
  <a href="docs/guide.md#tools">Tools</a> ·
  <a href="https://github.com/BAAI-Brain-Inspired-Group/braintoken">BrainToken</a>
</p>

**Brainμ MCP** is a Model Context Protocol (MCP) server for neuroscience research. It connects AI agents to the BrainToken model and the BrainRosetta data platform. Neuroscientists and AI developers can ask questions in plain language and work with an agent to analyze data and test hypotheses.

Your agent can use BrainToken to turn neural recordings into discrete tokens and continuous representations, or reuse existing tokens from BrainRosetta. You can train models on these representations to explore how neural activity relates to stimuli and behavior. To study what information tokenization preserves for a given task, you can run the same neuroscience analysis on the original and reconstructed signals and compare the results.

> From this EEG recording, extract the tokens covering C3 in the first 500 ms after the motor cue. Save all five representations with the trial ID and timestamps.

The [EEG example](examples/README.md#representations) returns 10 tokens. Each covers a group of eight channels that includes C3. You can follow the same 10 rows from the encoder through quantization to the decoder.

<a id="installation"></a>

## First run

On Linux or macOS, start in the repository root. Setup uses `uv` to install Python 3.12 locally, or you can supply Python 3.12+ with `venv` and `ensurepip`.

```bash
./scripts/setup_env.sh --no-register
.venv/bin/python examples/verify_mcp.py
```

This starts a local server and matches synthetic key presses to three trials on CPU. Expect counts of `[1, 2, 0]` and one unmatched key. No model weights or client configuration are needed.

To connect **Codex** or **Claude Code**, run `./scripts/setup_env.sh` without the flag. It registers detected clients and installs the [agent skill](skills/brainmu-neural-analysis/SKILL.md). Reconnect and ask the agent to call `server_status()` to check the running version, device and weights. See [manual setup and HTTP](docs/guide.md#clients) for other clients.

<a id="tools"></a>

## Start with your data

| What you have | What to do next |
|---|---|
| A new recording | Check [input units and sampling rates](docs/guide.md#inputs), download [one model](docs/guide.md#weights) and encode the prepared arrays. |
| <a id="archive"></a><a id="rosetta"></a>BrainRosetta tokens | [Find a dataset](docs/guide.md#rosetta) or [open a local archive](docs/guide.md#reuse). Read IDs and codebook vectors on CPU without downloading weights. |
| Event logs, behavior or video | [Match observations](docs/guide.md#alignment) to trials, then [select tokens](docs/guide.md#selection) for the same intervals. |
| <a id="fmri-reconstruction"></a>Signals to reconstruct | [Check reconstruction quality](docs/guide.md#outputs) or [recover BOLD from paired fMRI tokens](docs/guide.md#fmri-reconstruction). For other v1 archives, use the source recordings for waveform analysis. |
| Multiple representations | [Explore similarity](docs/guide.md#similarity) or [compare predictions](docs/guide.md#readouts) on the same held-out trials. [Compare with the original signal](docs/guide.md#cohort) across sessions. |

The [tool reference](docs/guide.md#tools) covers the 17 default stdio tools and seven optional workflows. See [verification](docs/guide.md#checks) to reproduce the checks.

## License

Brainμ MCP uses the [Apache License 2.0](LICENSE). [NOTICE](NOTICE) credits the bundled inference code. [BrainToken code and weights](https://github.com/BAAI-Brain-Inspired-Group/braintoken#license) also use Apache 2.0. Weights are downloaded separately. Datasets and example recordings retain their own licenses and attribution requirements.

## Citation

If you use BrainToken, its code or its pretrained weights in your research, please cite **BrainMU 1.0**.

```bibtex
@misc{brainmu2026,
  title = {{BrainMU 1.0}},
  author = {{BrainMU Team}},
  year = {2026},
  url = {https://brainmu.com}
}
```

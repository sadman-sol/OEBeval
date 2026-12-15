# OEBeval: Small Language Models for Agentic Tasks on Edge Hardware

OEBeval measures how well small language models (0.6B to 4B parameters) work as agents on an
NVIDIA Jetson AGX Orin, and what that costs. Every model call is timed and metered for power, so
each result reports accuracy together with latency, energy, and memory.

The study has two parts:

| Part | Benchmark | What it measures | Script | Details |
|---|---|---|---|---|
| Single-turn tool use | BFCL v4 non-live (1,390 entries) | function-calling accuracy and per-request cost | `final_bfcl.py` | [README_BFCL.md](README_BFCL.md) |
| Multi-turn tool use | GAIA 2023 validation (165 tasks) | agent accuracy, behavior, and per-task cost under three context strategies | `gaia_eval.py` | [README_GAIA.md](README_GAIA.md) |

Both parts use the same seven models at the same pinned Hugging Face revisions, the same device
and power mode, and the same power measurement, so their numbers can be compared directly.

## Models

| Model | Hugging Face repository | Family | BFCL interface | GAIA interface |
|---|---|---|---|---|
| Qwen3-0.6B | `Qwen/Qwen3-0.6B` | Qwen3 | native FC handler | chat-template tool calls |
| Qwen3-1.7B | `Qwen/Qwen3-1.7B` | Qwen3 | native FC handler | chat-template tool calls |
| Qwen3-4B | `Qwen/Qwen3-4B` | Qwen3 | native FC handler | chat-template tool calls |
| xLAM-2-1b-fc-r | `Salesforce/xLAM-2-1b-fc-r` | xLAM-2 | native FC handler | chat-template tool calls |
| xLAM-2-3b-fc-r | `Salesforce/xLAM-2-3b-fc-r` | xLAM-2 | native FC handler | chat-template tool calls |
| TinyLlama-1.1B | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | generic | generic chat-template handler | JSON calls in the system prompt |
| TinyAgent-1.1B | `squeeze-ai-lab/TinyAgent-1.1B` | TinyAgent | generic handler and its own planner | its own planner (no examples) |

The exact commit of every model is pinned the first time it is downloaded
(`final_bfcl_results/env/model_shas.json`), and the GAIA script reuses those pins.

## Overall pipeline

```mermaid
flowchart TD
    A["Jetson AGX Orin 64 GB<br/>MODE_30W, Jetson Linux R39.2.1"] --> B["final_bfcl.py<br/>BFCL single-turn experiments E1-E8"]
    A --> C["gaia_eval.py<br/>GAIA multi-turn agent runs"]
    B --> D["final_bfcl_results/env/model_shas.json<br/>pinned model revisions"]
    D --> C
    B --> E["final_bfcl_results/summary/runs.csv<br/>per-run latency fit L = a n_in + b n_out + c"]
    E --> C
    B --> F["BFCL accuracy, failure modes,<br/>latency, power, energy, memory"]
    C --> G["GAIA accuracy, agent behavior, context growth,<br/>per-task energy, BFCL fit transfer"]
```

Both scripts handle one model at a time, in the same order:

```mermaid
flowchart LR
    P["Pin revision"] --> D["Download weights"] --> R["Run every planned<br/>configuration of this model"] --> S["Score and summarize"] --> X["Delete weights"] --> N["Next model"]
```

This keeps disk usage small and stops page-cache state from carrying over between models.

## Measurement, shared by both parts

- **Device.** One Jetson AGX Orin Developer Kit (64 GB) in `MODE_30W`: 8 CPU cores, all 8 GPU TPCs,
  1.3 GHz GPU clock ceiling. Both scripts refuse to run main experiments in any other power mode
  unless `--allow-any-mode` is given.
- **Power.** `tegrastats` at 100 ms. Each line is prefixed with host time. Module power is the sum
  of the `VDD_GPU_SOC`, `VDD_CPU_CV`, and `VIN_SYS_5V0` rails.
- **Energy.** Power integrated over time, with linear interpolation between samples, over each
  request (BFCL) or each model call (GAIA). A 10 s idle sample is taken before (and in BFCL also
  after) every run to compute net energy.
- **Timing.** For every call the server or agent records the start time, the time of the first
  generated token (after a CUDA synchronization), the end time, the input and output token
  counts, and the finish reason.
- **Statistics.** 95% Wilson intervals for accuracy. Exact McNemar tests for paired comparisons.
  t-based 95% half-widths for repeated runs.
- **Reproducibility.** Every run records the pinned model SHA, the board release, the kernel, the
  power mode and `pip freeze`. The script warns if the Python environment changes between
  sessions.

## Repository layout

```
OEBeval/
├── README.md              overview (this file)
├── README_BFCL.md         BFCL part: design, experiments, outputs
├── README_GAIA.md         GAIA part: agent design, strategies, outputs
├── final_bfcl.py          BFCL experiment runner and analysis
├── gaia_eval.py           GAIA agent runner and analysis
├── requirements.txt       Python packages and versions used in the paper
└── docs/figures/
    ├── bfcl_pipeline.png  BFCL evaluation pipeline
    └── gaia_agent_loop.png GAIA LangGraph agent loop
```

Both scripts must stay in the same folder. `gaia_eval.py` reads the pinned revisions and the BFCL
latency fits from `./final_bfcl_results/`, which `final_bfcl.py` writes.

## Quick start

```bash
# 1. environment (on the Jetson, with the JetPack-matched PyTorch wheel already installed)
pip install -r requirements.txt
sudo nvpmodel -m <id of MODE_30W>        # check with: nvpmodel -q

# 2. BFCL (run inside tmux or screen; takes days)
python final_bfcl.py --smoke             # 5 entries per category, all 7 models
python final_bfcl.py --exp E1 E2 E3 E4 E5 E6 E8
python final_bfcl.py --exp E7 --llamacpp-dir ~/llama.cpp

# 3. GAIA (needs the BFCL results folder for pins and the latency fit)
huggingface-cli login                    # GAIA is a gated dataset
python gaia_eval.py --check-only
python gaia_eval.py                      # 7 models x {baseline, S1, S2} + Qwen3-1.7B thinking
```

Re-running the same command resumes. Finished runs are skipped. See the two part READMEs for all
options.

## Requirements

- An NVIDIA Jetson AGX Orin 64 GB with JetPack and a CUDA-enabled PyTorch build.
- Passwordless `sudo` for `tegrastats`, `nvpmodel -q`, `jetson_clocks --show`, and dropping the page
  cache. Without it the runs still work, but loads are warm loads and some metadata is missing.
- About 30 GB of free disk. Only one model is on disk at a time, plus its GGUF copies for E7.
- For E7 only: llama.cpp built from source with `-DGGML_CUDA=ON`.
- For GAIA only: access to the gated `gaia-benchmark/GAIA` dataset on Hugging Face.

## Third-party material

`final_bfcl.py` reproduces the TinyAgent LLMCompiler planner prompt, plan-parsing regular
expressions, and default in-context examples verbatim from
[SqueezeAILab/TinyAgent](https://github.com/SqueezeAILab/TinyAgent) (MIT License,
Copyright (c) 2024 SqueezeAILab). BFCL is used through the `bfcl-eval` package. GAIA is
loaded from the Hugging Face Hub under its own terms. No benchmark data is included in this
repository.

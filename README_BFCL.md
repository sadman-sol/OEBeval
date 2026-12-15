# BFCL part: single-turn function calling on the Jetson AGX Orin

Script: `final_bfcl.py`. Results: `./final_bfcl_results/`.

This part runs the seven models on the non-live test split of the Berkeley Function Calling
Leaderboard (BFCL v4, 1,390 entries). It scores every output with BFCL's AST checker, and for
every single request it measures latency, tokens, power, and energy on the device.

![BFCL evaluation pipeline](docs/figures/bfcl_pipeline.png)

---

## 1. Design, step by step

### Step 1. Fix the workloads once

The script reads the entry IDs of the seven non-live categories from the installed `bfcl-eval`
package and checks their counts. It then writes three workloads to
`final_bfcl_results/workloads/workloads.json`. The file is never regenerated, so every run of the
campaign uses exactly the same entries.

| Workload | Entries | Content | Used for |
|---|---|---|---|
| FULL | 1,390 | Simple Python 400, Java 100, JavaScript 50, Multiple 200, Parallel 200, Parallel Multiple 200, Irrelevance 240 | E1, E5 |
| S300 | 300 | stratified sample with seed `20261123` (86 / 22 / 11 / 43 / 43 / 43 / 52), same category mix as FULL | E2, E3, E4, E7, E8 |
| S600 | 600 | all Simple Python + all Multiple | E6 (NF4) |
| SMOKE | 35 | first 5 entries of each category | `--smoke` pipeline check |

Subsets are generated with BFCL's `--run-ids` option and scored with `--partial-eval`.

### Step 2. Pin and download one model

For each model, the current Hugging Face commit is pinned on first use and stored in
`env/model_shas.json`. Only the weights, tokenizer and config files of that commit are
downloaded. TinyAgent ships without a tokenizer, so the TinyLlama tokenizer is fetched at its own
pinned commit.

### Step 3. Serve the model behind one lightweight endpoint

BFCL's default backends (vLLM, SGLang) are replaced by a small server, so that all seven models
use an identical serving stack and every request is timestamped by the server itself.

```mermaid
flowchart LR
    subgraph BFCL["bfcl-eval client (one worker thread)"]
        H["model handler<br/>native FC / generic / TinyAgent planner"]
    end
    subgraph S["Transformers server (internal mode --serve)"]
        E["/v1/completions<br/>one request at a time (lock)"]
        G["model.generate<br/>bfloat16 or NF4, batch 1"]
        L["requests.jsonl<br/>t_start, t_first, t_end, n_in, n_out, finish"]
    end
    subgraph Q["llama.cpp path for E7 (internal mode --proxy)"]
        PX["proxy<br/>same endpoint and log format"]
        LS["llama-server<br/>GGUF F16 or Q4_K_M, all layers on GPU"]
    end
    H -->|prompt, temperature, max_tokens| E --> G
    G --> L
    H -.->|E7 only| PX --> LS
    PX --> L
```

Server behavior:

- **Decoding.** BFCL's handlers request temperature 0.001, which the server runs as greedy
  decoding. For E4 the server ignores the client temperature and applies Qwen's recommended
  sampling (temperature 0.6, top-p 0.95, top-k 20, min-p 0) with a fixed seed.
- **Context cap.** Prompt plus generation is capped at 8,192 tokens or the model's
  `max_position_embeddings`, whichever is smaller (2,048 for TinyLlama). A prompt that already
  exceeds the cap gets an empty completion and is logged as `ctx_overflow`.
- **First-token time.** A streamer records the time of the first generated token after a CUDA
  synchronization, so prefill and decode can be separated.
- **Warm-up.** One 8-token generation runs before measurement, and PyTorch's peak-memory counter is
  reset after it.
- **Thinking off.** With `FINAL_BFCL_NOTHINK=1`, an empty think block is appended to every prompt
  built by BFCL's Qwen handler. This has the same effect as `enable_thinking=False`.
- **Models without a BFCL handler.** TinyLlama and TinyAgent are registered with BFCL's generic
  prompt handler, which formats the prompt with each model's own chat template. Qwen3-4B is
  registered by cloning BFCL's Qwen3-1.7B FC configuration.

### Step 4. Run and measure one configuration

Every configuration (a `RunSpec`: model, workload, thinking, backend, precision, sampling, seed,
repetition, interface) is one run, executed in this fixed order:

```mermaid
sequenceDiagram
    participant R as final_bfcl.py
    participant T as tegrastats (100 ms)
    participant S as server
    participant B as bfcl generate
    R->>R: drop page cache (cold load)
    R->>T: start logging with host timestamps
    R->>R: idle sample, 10 s
    R->>S: launch server (load_start)
    S-->>R: /v1/models answers (ready, load time)
    R->>B: generate selected categories (gen_start)
    loop every entry, strictly one at a time
        B->>S: /v1/completions
        S->>S: log t_start, t_first, t_end, n_in, n_out, finish
        S-->>B: completion
    end
    B-->>R: done (gen_end)
    R->>S: GET /stats, then stop server
    R->>R: wait 3 s, idle sample 10 s
    R->>T: stop
    R->>R: write meta.json, then bfcl evaluate, then DONE
```

If a run is interrupted, its folder is deleted and the run starts again from scratch. That way
every reported cost comes from one uninterrupted run (use `--resume-partial` to override).

### Step 5. Delete the model and move on

After all runs of a model finish, its weights and GGUF copies are deleted and the page cache is
dropped. If any run of that model failed, the weights are kept so the same command can retry.

### Step 6. Analyze

`report()` rebuilds every summary from the files on disk. You can also run it alone with
`--report-only`.

---

## 2. Experiments

| ID | Purpose | Models | Configuration | Entries/run | Runs |
|---|---|---|---|---|---|
| E1 | Full-split accuracy, thinking | Qwen3-4B | FULL, thinking on | 1,390 | 1 |
| E2 | Per-model cost | all 7 | S300, repetition 1 | 300 | 7 |
| E3 | Repeatability | all 7 | S300, repetitions 2-3 | 300 | 14 |
| E4 | Sampling vs. greedy | Qwen3-1.7B, Qwen3-4B | S300, thinking on, Qwen sampling, seeds 0-2 | 300 | 6 |
| E5 | Thinking off | Qwen3-0.6B, 1.7B, 4B | FULL, thinking off | 1,390 | 3 |
| E6 | NF4 vs. bfloat16 | Qwen3-1.7B, Qwen3-4B (thinking off), xLAM-2-3b | S600, bfloat16 and NF4 | 600 | 6 |
| E7 | Serving runtime and precision | Qwen3-1.7B (thinking off), xLAM-2-1b, xLAM-2-3b | S300, llama.cpp F16 and Q4_K_M, plus a Qwen3-1.7B Transformers thinking-off reference | 300 | 7 |
| E8 | TinyAgent native interface | TinyAgent-1.1B | S300, raw / chat / raw without examples | 300 | 3 |
| | | | | **Total** | **47** |

A configuration needed by several experiments is run once and shared. The xLAM-2 Transformers
references of E7 are the E2 runs, and the generic-handler reference of E8 is the TinyAgent E2 run.

The script also defines two experiments that the paper does not report:

- **E9** is a power-mode sweep, run once per `nvpmodel` mode. In `MODE_30W` its configurations
  are the same as existing E2 and E7 runs, so it adds no runs there.
- **E16** is an optional Qwen3-8B reference. It runs only when named explicitly.

### E7: llama.cpp path

```mermaid
flowchart LR
    W["pinned HF weights"] -->|convert_hf_to_gguf.py --outtype f16| F["f16.gguf"]
    F -->|llama-quantize Q4_K_M| Q["q4km.gguf"]
    F --> LS["llama-server -ngl 999 -c 8192 -np 1"]
    Q --> LS
    LS --> PX["proxy: cache_prompt off, greedy (temp 0, top-k 1),<br/>prefill time from llama.cpp timings,<br/>prompt re-counted with the HF tokenizer"]
```

The proxy logs requests in the same format as the Transformers server. It also counts how many
prompts get a different token count from llama.cpp than from the Hugging Face tokenizer
(`tok_mismatch_pct`); in the paper's runs this was 0%.

### E8: TinyAgent with its own interface

TinyAgent was trained to emit numbered LLMCompiler plans, not BFCL's call syntax. E8 therefore
adds a BFCL handler that speaks TinyAgent's own format:

```mermaid
flowchart TD
    A["BFCL entry: question + function schemas"] --> B["convert each schema to a TinyAgent tool description<br/>name(arg: type, ...) -> str, plus one line per argument"]
    B --> C["TinyAgent planner prompt, verbatim from its repository<br/>tool list replaced, date fixed to 2026-11-23"]
    C --> D{variant}
    D -->|ta-raw| E["raw completion, with in-context examples"]
    D -->|ta-chat| F["chat template, with in-context examples"]
    D -->|ta-raw-noex| G["raw completion, no examples"]
    E --> H["generate until END_OF_PLAN"]
    F --> H
    G --> H
    H --> I["parse with TinyAgent's plan regexes"]
    I --> J["map positional arguments to parameter names,<br/>drop empty optional fillers, stop at an unknown tool,<br/>render Java and JavaScript literals for BFCL's checkers"]
    J --> K["BFCL AST checker"]
```

The raw plan and the decoded calls are both stored in the BFCL result text, separated by
`<<TINYAGENT_DECODED>>`.

---

## 3. Metrics

| Metric | Definition |
|---|---|
| accuracy | BFCL AST correctness per entry; 95% Wilson interval |
| macro / micro Simple | unweighted mean over the three Simple languages / pooled over all Simple entries |
| positive-call accuracy | accuracy on entries that require a call (all but Irrelevance) |
| latency | `t_end - t_start` per request, server side |
| prefill time | `t_first - t_start` |
| decode throughput | `(n_out - 1)` divided by decode time |
| power | `VDD_GPU_SOC + VDD_CPU_CV + VIN_SYS_5V0` (module power, not wall power) |
| energy per entry | power integrated over the generation window, divided by the number of entries |
| net energy | energy minus mean idle power (two idle windows) times generation time |
| energy per correct entry | energy per entry divided by accuracy |
| weights / peak | PyTorch allocated memory after loading / PyTorch peak allocation after warm-up |
| RAM delta | peak unified-memory increase over idle, from `tegrastats` |
| cost model | least-squares fit of `L = a * n_in + b * n_out + c` over all requests of a run, with R² |
| paired test | exact McNemar test between two rep-1 runs of the same model that differ in exactly one factor (thinking, sampling, runtime or precision, or interface) |
| repeatability | mean and t-based 95% half-width across repetitions of the same configuration |

---

## 4. Output layout

```
final_bfcl_results/
├── env/
│   ├── hardware_<time>.json      JetPack release, kernel, nvpmodel, jetson_clocks, package versions
│   ├── pip_freeze_<time>.txt
│   └── model_shas.json           pinned revision of every model
├── workloads/workloads.json      entry IDs of FULL, S300, S600, SMOKE
├── plan_<time>.json              the planned runs of each invocation
├── runs/<power mode>/<model>/<backend>_<precision>_<think>_<sampling>_<workload>[_<iface>]/rep<k>/
│   ├── meta.json                 configuration, pinned SHA, time markers, server stats, clocks
│   ├── requests.jsonl            one line per request
│   ├── tegrastats.log            100 ms samples with host time
│   ├── result/  score/           BFCL generate and evaluate outputs
│   └── DONE
├── summary/
│   ├── runs.csv                  one row per run, all metrics
│   ├── requests_all.csv          every request with its integrated energy
│   ├── repeats.csv               mean and 95% CI across repetitions
│   ├── paired_tests.csv          exact McNemar for one-factor pairs
│   └── report.md                 tables per experiment
└── README.md                     written by the script
```

---

## 5. Usage

```bash
python final_bfcl.py --dry-run                     # print the plan, run nothing
python final_bfcl.py --smoke                       # 5 entries/category, all 7 models
python final_bfcl.py --exp E1 E2 E3 E4 E5 E6 E8    # everything except E7
python final_bfcl.py --exp E7 --llamacpp-dir ~/llama.cpp
python final_bfcl.py --exp E2 --models Qwen3-0.6B  # one experiment, one model
python final_bfcl.py --report-only                 # rebuild summaries from disk
```

| Option | Meaning |
|---|---|
| `--exp` | experiments to run (default E1-E9; E7 needs `--llamacpp-dir`) |
| `--models` | restrict to these model names |
| `--reps` | total repetitions for E2/E3 (default 3) |
| `--llamacpp-dir` | llama.cpp source tree with `build/bin/llama-server` and `llama-quantize` |
| `--ctx` | context cap (default 8192) |
| `--port`, `--llama-port` | server ports (default 8123 and 8133) |
| `--keep-models` | do not delete weights after a model finishes |
| `--resume-partial` | continue interrupted runs instead of restarting them |
| `--allow-any-mode` | allow non-E9 runs outside a 30 W mode |
| `--room-temp` | record the room temperature in `meta.json` |

Re-running a command resumes the campaign. Runs with a `DONE` marker are skipped.

## 6. Practical notes

- Run inside `tmux` or `screen`. The full campaign takes several days on the Orin.
- Build llama.cpp with CUDA (`cmake -B build -DGGML_CUDA=ON && cmake --build build -j`).
- The script checks that the installed `bfcl-eval` supports `--run-ids` and `--partial-eval`, and
  that every model has a local BFCL handler.
- Without passwordless `sudo`, the page cache cannot be dropped, so load times are warm loads.
  The script warns about this.

# GAIA part: multi-turn agents on the Jetson AGX Orin

Script: `gaia_eval.py`. Results: `./gaia_results/`.

This part puts each of the seven models in a tool-using agent loop on the full GAIA 2023 validation
set (165 tasks). It compares a full-history baseline with two training-free context strategies. As
in the BFCL part, every model call is timed and metered for energy.

![GAIA agent loop](docs/figures/gaia_agent_loop.png)

`gaia_eval.py` must sit in the same folder as `final_bfcl.py`. It reuses the BFCL pinned model
revisions (`final_bfcl_results/env/model_shas.json`), so both benchmarks evaluate the same
checkpoints. It also reuses the BFCL latency fits (`final_bfcl_results/summary/runs.csv`) to test
whether they transfer to multi-turn use.

---

## 1. Design, step by step

### Step 1. Freeze the dataset

GAIA is gated on Hugging Face. Accept its terms and run `huggingface-cli login` first. The script
pins the current dataset commit, downloads only `2023/validation/*` into
`gaia_results/data/gaia/`, and records the commit in `dataset_commit.json`. Every later run reads
this frozen local copy.

### Step 2. Tag every task once

From the `Tools` field of GAIA's annotator metadata and the attachment's file type, each task is
tagged once and written to `gaia_results/tasks.csv`:

| Tag | Rule |
|---|---|
| `needs_web` | the annotator tools mention web, browser, search, Google, internet, Wikipedia, URL, website, or online |
| `needs_media` | the annotator tools mention image, video, audio, speech, OCR, vision, recognition, YouTube, photo, picture, listen, watch, or color, or the attachment is an image, audio, or video file |
| `offline_solvable` | neither of the above, and the attachment (if any) is a type `read_file` can parse |

This gives 31 offline-solvable tasks out of 165. Accuracy is reported on all tasks and on this
subset.

### Step 3. Give every model the same three tools

The tools are defined once as LangChain `@tool` functions. Their JSON schemas come from the
function signatures and docstrings, so every model sees the same tool definitions.

| Tool | What it does | Safety limits |
|---|---|---|
| `calculator(expression)` | evaluates an arithmetic expression | AST-based parser that accepts only numbers, arithmetic operators, and a fixed list of `math` functions and constants; no names, imports, or attribute access; exponents above 1000 rejected |
| `read_file(path, start)` | returns the text of the task's own attachment, 4,000 characters per call from offset `start` | opens only the current task's attachment; parses PDF, Excel, CSV, Word, PowerPoint, text, JSON, XML, and the text files inside a ZIP; tells the model how many characters remain |
| `final_answer(answer)` | submits the answer and ends the task | |

There is no web access. Tool errors are returned to the model as `Error: ...` observations.

### Step 4. Load the model in-process and time every call

Unlike BFCL, there is no server. The model is loaded once in Transformers (bfloat16, GPU), and
every call goes through one `generate()` function that logs, for each call:

- start time, first-token time (after a CUDA synchronization), and end time
- input and output tokens, and the finish reason (`stop`, `length`, or `ctx_overflow`)

Decoding is greedy, with at most 512 new tokens per turn (4,096 with Qwen3 thinking). The context
window is the smaller of 32,768 tokens and the model's native length (2,048 for TinyLlama). A
prompt that does not fit ends the task as a context overflow and is never truncated silently.
Three untimed warm-up calls run after loading.

### Step 5. Talk to each model in the format it was trained on

```mermaid
flowchart LR
    V["canonical view<br/>summary + steps"] --> F{model family}
    F -->|Qwen3| Q["chat template with tools<br/>JSON calls in tool_call blocks<br/>results as tool messages"]
    F -->|xLAM-2| X["chat template with tools<br/>JSON list of calls<br/>results as tool messages"]
    F -->|TinyLlama| G["tool schemas + one-line JSON format<br/>in the system prompt<br/>one JSON object per call"]
    F -->|TinyAgent| T["LLMCompiler planner prompt, no examples<br/>numbered plan until END_OF_PLAN<br/>$k replaced by the result of action k"]
```

- All families share one system prompt. It describes the tools, states that there is no internet
  access, and asks for GAIA's short answer format, with at most 6 turns.
- If a model's chat template rejects tool messages, the history is re-rendered as plain text.
- Qwen3's `<think>` blocks are removed before parsing.
- A reply with no tool call is taken as the final answer, following LangGraph's standard
  convention. If the reply contains `FINAL ANSWER:`, the text after it is used; otherwise the
  first line is used.
- A reply that tries to call a tool but cannot be parsed gets a fixed format reminder as its
  observation, and that counts as a turn.

### Step 6. Run the agent as a LangGraph state graph

```mermaid
stateDiagram-v2
    [*] --> prepare
    prepare --> agent: model view for this turn
    agent --> finish: final answer, context overflow, or 6 turns reached
    agent --> tools: tool calls or an unparseable reply
    tools --> finish: final_answer called after other tools
    tools --> prepare: next turn
    finish --> [*]
```

| Node | Job |
|---|---|
| `prepare` | builds what the model sees this turn, according to the active strategy (S2 may call the model here to update its summary) |
| `agent` | renders the prompt in the model's own format, makes one timed model call, and parses it |
| `tools` | executes the parsed calls in the sandbox, or adds the format reminder |
| `finish` | records why the task ended (`final_answer`, `turn_cap`, or `context_overflow`) |

The full history is kept in the graph state and is never modified. Strategies change only the
view passed to the model.

### Step 7. Apply a context strategy

```mermaid
flowchart TD
    H["full history: step 1, step 2, ..., step t-1"] --> B["Baseline<br/>system + question + every step in full"]
    H --> C["S1 Context Clipping<br/>last 2 steps in full;<br/>older tool results replaced by<br/>'earlier result clipped: N chars'"]
    H --> D["S2 History Summarization<br/>from turn 3: all steps except the last<br/>folded into a running summary<br/>(extra model call, at most 150 tokens);<br/>summary + last step in full"]
```

- **S2's summary** is produced by the same model with greedy decoding. It records the tools called,
  the key facts found, and what is still missing, in at most five short lines.
- **Summary calls** do not count toward the 6-turn limit. They are logged as `s2_summary` and
  metered like every other call, and their cost is included in the task's cost.
- **Token saving.** For every non-baseline call, the script also counts the tokens the
  full-history prompt would have had at the same point, so the saving is measured exactly.

The script also offers two extra strategies (`--extra`) that the paper does not report:

- **S3** adds an observation-focused rule to the prompt.
- **S123** combines S2, S3, and clipping inside the kept step.

### Step 8. Score each task and move on

The answer is scored with GAIA's official quasi-exact-match logic, reimplemented verbatim as
`question_scorer`:

- numbers are compared after removing `$`, `%`, and `,`
- lists are compared element by element
- strings are compared after lower-casing and removing whitespace and punctuation

Each finished task is appended to `tasks.jsonl` immediately. If one task fails, it is logged as
an `error` and the run continues. When all runs of a model are done, its weights are deleted.

---

## 2. Run matrix

| Runs | Models | Strategy | Thinking | Tasks |
|---|---|---|---|---|
| 21 | all 7 | baseline, S1, S2 | off | 165 each |
| 1 | Qwen3-1.7B | baseline | on (up to 4,096 new tokens per turn) | 165 |
| **22** | | | | **3,630 task attempts** |

---

## 3. What is measured

| Metric | Definition |
|---|---|
| accuracy | correct tasks out of 165 with a 95% Wilson interval, per level, and on the 31 offline-solvable tasks |
| latency per task | sum over all model calls of the task, including S2 summaries; tool time is logged separately |
| energy per task | module power integrated over each call's time window, summed per task |
| energy per solved task | total energy divided by solved tasks |
| prefill share | prefill time divided by model-call time |
| token saving | `1 - sum(n_in) / sum(n_in_full)` over agent turns |
| S2 share | share of latency and of energy spent in summary calls |
| task endings | final answer, turn cap, context overflow, or error (%) |
| unparseable / plain-text turns | share of agent turns that could not be parsed or answered in plain text |
| tool error rate | share of executed tool calls (and format reminders) that returned an error |
| Conversational Inertia proxy | among turns that follow a failed step (a tool error or a format reminder), the share that repeat the identical call (same tool and arguments) |
| paired tests | exact McNemar test of each strategy (and thinking) against the same model's baseline on the same tasks |
| BFCL fit transfer | each model's BFCL latency fit (Transformers, bfloat16, greedy, thinking off, S300 if available, else FULL) predicts every GAIA call from its token counts; median and 90th-percentile absolute error, and whole-run error |
| GAIA fit | the same `L = a * n_in + b * n_out + c` model fitted to the GAIA calls themselves, with R² |

The power rails, sampling interval, and idle sample are the same as in the BFCL part. Each resumed
segment of a run gets its own 10 s idle sample.

---

## 4. Output layout

```
gaia_results/
├── data/gaia/                   frozen dataset copy + dataset_commit.json
├── tasks.csv                    per-task tags (level, file type, needs_web, needs_media, offline_solvable)
├── env/                         hardware and package info, pip freeze, model_shas.json
├── runs/<power mode>/<model>/<strategy>[_think]_<taskset>/rep<k>/
│   ├── meta.json                configuration, pinned SHA, context window, segments with time markers
│   ├── calls.jsonl              every model call (agent turn or s2_summary) with timing, tokens, parse result, raw output
│   ├── tools.jsonl              every tool execution with arguments, status, and wall time
│   ├── tasks.jsonl              every task with answer, gold answer, correctness, end reason, turns
│   ├── tegrastats.log           100 ms samples with host time
│   └── DONE
└── summary/
    ├── runs.csv                 one row per run, all metrics
    ├── tasks_all.csv            one row per task attempt
    ├── calls_all.csv            one row per model call, with energy
    ├── paired_tests.csv         exact McNemar vs. baseline
    └── report.md
```

---

## 5. Usage

```bash
python gaia_eval.py --check-only            # mode, disk, packages, dataset, pins
python gaia_eval.py --dry-run               # print the plan
python gaia_eval.py --smoke                 # 5 tasks, Qwen3-1.7B, baseline/S1/S2
python gaia_eval.py --pilot                 # 10 fixed tasks x 7 models, baseline (time budget)
python gaia_eval.py                         # main matrix: 7 x {baseline, S1, S2} + Qwen3-1.7B thinking
python gaia_eval.py --models Qwen3-4B --strategies baseline S1
python gaia_eval.py --extra                 # add S3 and S123 (not in the paper)
python gaia_eval.py --repeat                # Qwen3-1.7B baseline on 30 tasks, repetition 2
python gaia_eval.py --report-only           # rebuild summaries from disk
```

| Option | Meaning |
|---|---|
| `--models` | restrict to these models |
| `--strategies` | restrict to these strategies (also skips the thinking run) |
| `--no-think` | skip the Qwen3-1.7B thinking run |
| `--fresh` | delete an unfinished run and start it again |
| `--keep-models` | do not delete weights after a model finishes |
| `--allow-any-mode` | allow a power mode other than 30 W |
| `--room-temp` | record the room temperature in `meta.json` |

Re-running a command resumes. Finished runs are skipped, and an unfinished run continues after
its last finished task.

## 6. Practical notes

- Run `final_bfcl.py` first, or at least its E2 and E5 runs. Without them, the GAIA script pins
  revisions itself (they may then differ from BFCL), and the BFCL fit transfer is skipped.
- The main matrix takes about 24 hours of generation on the Orin. Run it inside `tmux` or `screen`.
- LangSmith and LangChain tracing are turned off by the script, so nothing is sent off the device.

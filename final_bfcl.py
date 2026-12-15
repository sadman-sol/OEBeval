#!/usr/bin/env python3
"""
final_bfcl.py -- BFCL experiments (SIGMETRICS 2027 revision) on one Jetson AGX Orin.


Same strategy as before, one model at a time:
    download (pinned revision) -> run every planned configuration of that model
    (server + BFCL generate + tegrastats + per-request log) -> evaluate -> DELETE weights -> next model.
All outputs go to ./final_bfcl_results/ (raw runs, summaries, report, README). Run inside tmux/screen.


Experiments (protocol IDs):
  E1  Qwen3-4B, thinking, greedy, full 1,390 entries (clean, uninterrupted run)
  E2  all 7 models, S300 (300 stratified entries), per-request cost logging        (rep 1)
  E3  repeats of E2                                                              (rep 2..--reps)
  E4  Qwen3-1.7B / 4B, thinking, Qwen-recommended sampling, seeds 0,1,2, S300
  E5  Qwen3-0.6B / 1.7B / 4B, thinking OFF, full 1,390 entries
  E6  bitsandbytes NF4 vs bf16 (Qwen3-1.7B nothink, Qwen3-4B nothink, xLAM-2-3b), S600
  E7  llama.cpp F16 and Q4_K_M vs Transformers bf16 (xLAM-2-1b, xLAM-2-3b, Qwen3-1.7B nothink), S300
  E8  TinyAgent-1.1B with its OWN interface (SqueezeAILab/TinyAgent LLMCompiler planner prompt + plan parser), S300:
        ta-raw       planner prompt sent as raw completion (TinyAgent's vLLM code path), default examples
        ta-chat      same prompt through the tokenizer chat template (TinyAgent's local/OpenAI-chat code path)
        ta-raw-noex  raw completion without the in-context examples (what ToolRAG leaves when no example matches)
      compared with the generic-handler TinyAgent run of E2 on the same 300 entries
  E9 power-mode sweep: run once per nvpmodel mode (xLAM-2-1b, xLAM-2-3b, Qwen3-1.7B think/nothink), S300
  E16 optional larger reference: Qwen3-8B think + nothink, S300 (only when named)


Usage:
  python final_bfcl.py --smoke                     5 entries/category, all 7 models: checks the whole pipeline
  python final_bfcl.py --dry-run                   print the plan, run nothing
  python final_bfcl.py                             E1 E2 E3 E4 E5 E6 E8 E9 (+E7 if --llamacpp-dir is given)
  python final_bfcl.py --exp E2 E3 --reps 3        selected experiments only
  python final_bfcl.py --exp E7 --llamacpp-dir ~/llama.cpp
  sudo nvpmodel -m <id>; (reboot if asked); python final_bfcl.py --exp E9     once per power mode
  python final_bfcl.py --exp E16                   optional Qwen3-8B reference
  python final_bfcl.py --report-only               rebuild summaries/report from disk


Re-running the same command resumes: finished runs (DONE marker) are skipped. An interrupted run is
deleted and restarted from scratch (clean cost data) unless --resume-partial is given.
Internal modes: --serve (Transformers server), --proxy (llama.cpp proxy), --bfcl (bfcl CLI + registration).
"""
import argparse, dataclasses, importlib.metadata as md, json, math, os, random, re, shutil, signal, subprocess, sys, \
    threading, time, uuid
from itertools import combinations
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "final_bfcl_results"
MODELS_DIR = ROOT / "models"
PY = sys.executable
SELF = str(Path(__file__).resolve())
GB = 2 ** 30


CATS = ["simple_python", "simple_java", "simple_javascript", "multiple", "parallel", "parallel_multiple", "irrelevance"]
EXPECTED = {"simple_python": 400, "simple_java": 100, "simple_javascript": 50, "multiple": 200,
            "parallel": 200, "parallel_multiple": 200, "irrelevance": 240}
SIMPLE = CATS[:3]
S300_COUNTS = {"simple_python": 86, "simple_java": 22, "simple_javascript": 11, "multiple": 43,
               "parallel": 43, "parallel_multiple": 43, "irrelevance": 52}          # proportional, sums to 300
SMOKE_PER_CAT = 5
SUBSET_SEED = 20261123
MODULE_RAILS = ("VDD_GPU_SOC", "VDD_CPU_CV", "VIN_SYS_5V0")                       # same 3-rail sum as the paper
QWEN_SAMPLING = dict(temperature=0.6, top_p=0.95, top_k=20, min_p=0.0)            # Qwen3 model card, thinking mode
PATTERNS = ["*.json", "*.safetensors", "*.model", "*.txt", "*.py", "*.jinja", "tokenizer*"]
IDLE_S = 10


# smallest -> largest, so problems surface early; Qwen3-8B is only run when E16 is named
MODELS = [
    dict(name="Qwen3-0.6B", hf="Qwen/Qwen3-0.6B", dir="models/qwen3-0.6b", bfcl="Qwen/Qwen3-0.6B-FC", fc="native"),
    dict(name="xLAM-2-1b-fc-r", hf="Salesforce/xLAM-2-1b-fc-r", dir="models/xlam-2-1b-fc-r",
         bfcl="Salesforce/xLAM-2-1b-fc-r", fc="native"),
    dict(name="TinyLlama-1.1B", hf="TinyLlama/TinyLlama-1.1B-Chat-v1.0", dir="models/tinyllama-1.1b",
         bfcl="TinyLlama/TinyLlama-1.1B-Chat-v1.0", fc="prompt",
         reg=dict(url="https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0", org="TinyLlama")),
    dict(name="TinyAgent-1.1B", hf="squeeze-ai-lab/TinyAgent-1.1B", dir="models/tinyagent-1.1b",
         bfcl="squeeze-ai-lab/TinyAgent-1.1B", fc="prompt", tok_repo="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
         reg=dict(url="https://huggingface.co/squeeze-ai-lab/TinyAgent-1.1B", org="squeeze-ai-lab")),
    dict(name="Qwen3-1.7B", hf="Qwen/Qwen3-1.7B", dir="models/qwen3-1.7b", bfcl="Qwen/Qwen3-1.7B-FC", fc="native"),
    dict(name="xLAM-2-3b-fc-r", hf="Salesforce/xLAM-2-3b-fc-r", dir="models/xlam-2-3b-fc-r",
         bfcl="Salesforce/xLAM-2-3b-fc-r", fc="native"),
    dict(name="Qwen3-4B", hf="Qwen/Qwen3-4B", dir="models/qwen3-4b", bfcl="Qwen/Qwen3-4B-FC", fc="native",
         reg=dict(clone_from="Qwen/Qwen3-1.7B-FC")),
    dict(name="Qwen3-8B", hf="Qwen/Qwen3-8B", dir="models/qwen3-8b", bfcl="Qwen/Qwen3-8B-FC", fc="native",
         reg=dict(clone_from="Qwen/Qwen3-1.7B-FC"), optional=True),
]
BYNAME = {m["name"]: m for m in MODELS}
CORE7 = [m["name"] for m in MODELS if not m.get("optional")]
QWEN3 = ["Qwen3-0.6B", "Qwen3-1.7B", "Qwen3-4B"]
DEFAULT_EXPS = ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9"]


# ---- TinyAgent native interface (E8) ----
# Prompt text, plan regexes and the default in-context examples are copied verbatim from
# https://github.com/SqueezeAILab/TinyAgent (MIT License, Copyright (c) 2024 SqueezeAILab):
# src/llm_compiler/planner.py (generate_llm_compiler_prompt, JOIN_DESCRIPTION), src/llm_compiler/output_parser.py
# (THOUGHT_PATTERN, ACTION_PATTERN), src/tiny_agent/prompts.py (DEFAULT_PLANNER_IN_CONTEXT_EXAMPLES_PROMPT,
# generic part of get_planner_custom_instructions_prompt). Only the tool list is replaced by the BFCL functions.
TA_END_OF_PLAN = "<END_OF_PLAN>"
TA_THOUGHT_PATTERN = r"Thought: ([^\n]*)"
TA_ACTION_PATTERN = r"\s*\n*(\d+)\. (\w+)(\s*#\w+\n)?"
TA_DECODED = "\n<<TINYAGENT_DECODED>>\n"            # separates the raw plan from the decoded calls in BFCL results
TA_DATE = "Monday 2026-11-23 09:00"                 # fixed (TinyAgent uses datetime.now()) for reproducibility
TA_JOIN_DESCRIPTION = (
    "join():\n"
    " - Collects and combines results from prior actions.\n"
    " - A LLM agent is called upon invoking join to either finalize the user query or wait until the plans are executed.\n"
    " - join should always be the last action in the plan, and will be called in two scenarios:\n"
    "   (a) if the answer can be determined by gathering the outputs from tasks to generate the final response.\n"
    "   (b) if the answer cannot be determined in the planning phase before you execute the plans. "
)
TA_EXAMPLES = (
    "Question: Notify Lutfi Eren Erdogan about the upcoming Apple meeting that is going to start at 3PM on Friday.\n"
    '1. get_phone_number("Lutfi Eren Erdogan")\n'
    '2. send_sms(["$1"], "Hey Lutfi, just wanted to let you know about the upcoming Apple meeting. It\'s going to be at 3 PM on Friday.")\n'
    "Thought: I have succesfully found the contact and sent the message.\n"
    f"3. join(){TA_END_OF_PLAN}\n"
    "###\n"
    "Question: Create a zoom meeting for the upcoming Apple meeting with Eren Erdoğan.\n"
    '1. get_email_address("Eren Erdoğan")\n'
    '2. get_zoom_meeting_link("Apple Meeting", "2022-10-14 15:00:00", 60, ["$1"])\n'
    '3. create_calendar_event("Apple Meeting", "2022-10-14 15:00:00", "2022-10-14 16:00:00", "$2", [], "", None)\n'
    "Thought: I have succesfully created the calendar event.\n"
    f"4. join(){TA_END_OF_PLAN}\n"
    "###\n"
    "Question: Show directions to Apple Park.\n"
    '1. maps_show_directions("", "Apple Park", "d")\n'
    "Thought: I have succesfully shown the directions.\n"
    f"2. join(){TA_END_OF_PLAN}\n"
    "###\n"
    "Question: Send an email to Amir saying that the meeting is postponed to next week.\n"
    '1. get_email_address("Amir")\n'
    '2. compose_new_email(["$1"], [], "Meeting Postponed," "", [])\n'
    f"3. join(){TA_END_OF_PLAN}\n"
    "###\n"
)
TA_CUSTOM_INSTRUCTIONS = (
    " - You need to start your plan with the '1.' call\n"
    f" - Today's date is {TA_DATE}\n"
    " - Unless otherwise specified, the default meeting duration is 60 minutes.\n"
    " - Do not use named arguments in your tool calls.\n"
    " - You MUST end your plans with the 'join()' call and a '\\n' character.\n"
    " - You MUST fill every argument in the tool calls, even if they are optional.\n"
    " - The format for dates MUST be in ISO format of 'YYYY-MM-DD HH:MM:SS', unless other specified.\n"
    " - If you want to use the result of a previous tool call, you MUST use the '$' sign followed by the index of the tool call.\n"
    " - You MUST ONLY USE join() at the very very end of the plan, or you WILL BE PENALIZED.\n"
)
# iface -> BFCL registry key (no '_' allowed: BFCL maps '_' back to '/'), chat template on/off, examples on/off
TA_IFACES = {
    "ta-raw": dict(key="squeeze-ai-lab/TinyAgent-1.1B-native-raw", chat=False, examples=True),
    "ta-chat": dict(key="squeeze-ai-lab/TinyAgent-1.1B-native-chat", chat=True, examples=True),
    "ta-raw-noex": dict(key="squeeze-ai-lab/TinyAgent-1.1B-native-raw-noex", chat=False, examples=False),
}
ALL_EXPS = DEFAULT_EXPS + ["E16"]
EXP_TITLES = {
    "E1": "Clean full run of Qwen3-4B (thinking, greedy)",
    "E2": "Per-request cost characterization, 7 models, S300",
    "E3": "Repeats of E2 (run-to-run variation)",
    "E4": "Qwen3 with recommended sampling, seeds 0-2, S300",
    "E5": "Qwen3 with thinking off, full split",
    "E6": "bitsandbytes NF4 vs bf16, S600",
    "E7": "llama.cpp F16 / Q4_K_M vs Transformers bf16, S300",
    "E8": "TinyAgent-1.1B with its own LLMCompiler interface vs generic handler, S300",
    "E9": "Power-mode sweep (one invocation per nvpmodel mode), S300",
    "E16": "Optional larger reference: Qwen3-8B, S300",
    "SMOKE": "Pipeline smoke test",
}




# ============================== run identity ==============================
@dataclasses.dataclass(frozen=True)
class RunSpec:
    model: str
    workload: str            # FULL | S300 | S600 | SMOKE
    think: str               # think | nothink | na (non-Qwen3)
    backend: str = "hf"      # hf | llamacpp
    precision: str = "bf16"  # bf16 | nf4 (hf) ; f16 | q4km (llamacpp)
    sampling: str = "greedy" # greedy | qwen
    seed: int = -1
    rep: int = 1
    iface: str = "bfcl"      # bfcl (registered BFCL handler) | ta-raw | ta-chat | ta-raw-noex (TinyAgent native, E8)


    def tag(self):
        smp = self.sampling if self.seed < 0 else f"{self.sampling}{self.seed}"
        base = f"{self.backend}_{self.precision}_{self.think}_{smp}_{self.workload}"
        return base if self.iface == "bfcl" else f"{base}_{self.iface}"




def bfcl_key(spec, m):
    return m["bfcl"] if spec.iface == "bfcl" else TA_IFACES[spec.iface]["key"]




def S(model, wl, think=None, **kw):
    return RunSpec(model, wl, think or ("think" if model.startswith("Qwen3") else "na"), **kw)




def build_plan(exps, reps=3):
    plan = {}
    add = lambda e, s: plan.setdefault(s, set()).add(e)
    if "E1" in exps:
        add("E1", S("Qwen3-4B", "FULL"))
    if "E2" in exps:
        for n in CORE7: add("E2", S(n, "S300"))
    if "E3" in exps:
        for n in CORE7:
            for r in range(2, reps + 1): add("E3", S(n, "S300", rep=r))
    if "E4" in exps:
        for n in ("Qwen3-1.7B", "Qwen3-4B"):
            for sd in (0, 1, 2): add("E4", S(n, "S300", sampling="qwen", seed=sd))
    if "E5" in exps:
        for n in QWEN3: add("E5", S(n, "FULL", think="nothink"))
    if "E6" in exps:
        for n, th in (("Qwen3-1.7B", "nothink"), ("Qwen3-4B", "nothink"), ("xLAM-2-3b-fc-r", None)):
            for pr in ("bf16", "nf4"): add("E6", S(n, "S600", think=th, precision=pr))
    if "E7" in exps:
        for n, th in (("xLAM-2-1b-fc-r", None), ("xLAM-2-3b-fc-r", None), ("Qwen3-1.7B", "nothink")):
            add("E7", S(n, "S300", think=th))
            for pr in ("f16", "q4km"): add("E7", S(n, "S300", think=th, backend="llamacpp", precision=pr))
    if "E8" in exps:
        add("E8", S("TinyAgent-1.1B", "S300"))                      # generic-handler reference (= E2 run)
        for iface in TA_IFACES: add("E8", S("TinyAgent-1.1B", "S300", iface=iface))
    if "E9" in exps:
        for n, th in (("xLAM-2-1b-fc-r", None), ("xLAM-2-3b-fc-r", None), ("Qwen3-1.7B", "think"),
                      ("Qwen3-1.7B", "nothink")):
            add("E9", S(n, "S300", think=th))
    if "E16" in exps:
        for th in ("think", "nothink"): add("E16", S("Qwen3-8B", "S300", think=th))
    return plan




# ============================== internal mode 1: Transformers server ==============================
def serve(argv):
    import resource
    import torch, uvicorn
    from fastapi import FastAPI, Request
    from starlette.concurrency import run_in_threadpool
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from transformers.generation.streamers import BaseStreamer


    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--port", type=int, default=8123)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--quant", default="none", choices=["none", "nf4"])
    ap.add_argument("--sampling", default="greedy", choices=["greedy", "qwen"])
    ap.add_argument("--seed", type=int, default=-1)
    ap.add_argument("--reqlog", required=True)
    a = ap.parse_args(argv)
    assert torch.cuda.is_available(), "CUDA is not available"
    if a.seed >= 0:
        set_seed(a.seed)


    tok = AutoTokenizer.from_pretrained(a.model_dir)
    kw = dict(torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map={"": 0})
    if a.quant == "nf4":
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(a.model_dir, **kw).eval()
    native = int(getattr(model.config, "max_position_embeddings", None) or a.ctx)
    cap = min(a.ctx, native)
    weights_mb = torch.cuda.memory_allocated() / 2 ** 20


    eos_ids = set()
    for src in (tok.eos_token_id, model.generation_config.eos_token_id, model.config.eos_token_id):
        if src is not None:
            eos_ids.update(src if isinstance(src, (list, tuple)) else [src])
    pad = tok.pad_token_id if tok.pad_token_id is not None else (next(iter(eos_ids)) if eos_ids else 0)
    lock = threading.Lock()
    stats = dict(requests=0, prompt_tokens=0, new_tokens=0, gen_seconds=0.0, empty_due_to_ctx=0, hit_length_cap=0)
    logf = open(a.reqlog, "a", buffering=1)
    stop_strings_ok = [True]


    class FirstToken(BaseStreamer):          # 1st put() = prompt ids, 2nd put() = first generated token
        def __init__(self):
            self.calls, self.t = 0, None


        def put(self, value):
            self.calls += 1
            if self.calls == 2:
                torch.cuda.synchronize(); self.t = time.time()


        def end(self):
            pass


    def generate(body):
        prompt = body.get("prompt", "")
        if isinstance(prompt, list):
            prompt = prompt[0] if prompt else ""
        temperature = float(body.get("temperature") or 0.0)
        max_tokens = int(body.get("max_tokens") or 512)
        stop = body.get("stop") or []
        stop = [stop] if isinstance(stop, str) else list(stop)
        stop_ids = {int(x) for x in (body.get("stop_token_ids") or [])}
        skip_special = bool(body.get("skip_special_tokens", True))


        enc = tok(prompt, return_tensors="pt")
        n_in = enc["input_ids"].shape[1]
        room = cap - n_in
        if room <= 0:
            stats["empty_due_to_ctx"] += 1
            t = time.time()
            logf.write(json.dumps(dict(i=stats["requests"], t_start=t, t_first=t, t_end=t, n_in=n_in, n_out=0,
                                       finish="ctx_overflow")) + "\n")
            return "", "length", n_in, 0
        eos = sorted(eos_ids | stop_ids)
        gk = dict(max_new_tokens=max(1, min(max_tokens, room)), eos_token_id=eos or None, pad_token_id=pad)
        if a.sampling == "qwen":                         # E4: server-side override of the client temperature
            gk.update(do_sample=True, **QWEN_SAMPLING)
        elif temperature < 0.01:
            gk.update(do_sample=False)                   # BFCL default 0.001 -> greedy
        else:
            gk.update(do_sample=True, temperature=temperature)
        if stop and stop_strings_ok[0]:
            gk.update(stop_strings=stop, tokenizer=tok)     # stop at e.g. <END_OF_PLAN> (TinyAgent); BFCL handlers send none
        st = FirstToken()
        torch.cuda.synchronize(); t0 = time.time()
        with torch.no_grad():
            try:
                out = model.generate(input_ids=enc["input_ids"].to("cuda"),
                                     attention_mask=enc["attention_mask"].to("cuda"), streamer=st, **gk)
            except (TypeError, ValueError) as e:
                if "stop_strings" not in gk:
                    raise
                print(f"WARNING: stop_strings unsupported ({e}); stop strings only truncate the text", flush=True)
                stop_strings_ok[0] = False
                gk.pop("stop_strings"); gk.pop("tokenizer")
                st = FirstToken()
                torch.cuda.synchronize(); t0 = time.time()
                out = model.generate(input_ids=enc["input_ids"].to("cuda"),
                                     attention_mask=enc["attention_mask"].to("cuda"), streamer=st, **gk)
        torch.cuda.synchronize(); t1 = time.time()
        new = out[0, n_in:].tolist()
        finish, body_ids = "length", new
        if new and new[-1] in eos:
            finish, body_ids = "stop", new[:-1]
        text = tok.decode(body_ids, skip_special_tokens=skip_special)
        for s in stop:
            i = text.find(s)
            if i != -1:
                text, finish = text[:i], "stop"
        stats["requests"] += 1; stats["prompt_tokens"] += n_in; stats["new_tokens"] += len(new)
        stats["gen_seconds"] += t1 - t0; stats["hit_length_cap"] += int(finish == "length")
        logf.write(json.dumps(dict(i=stats["requests"], t_start=t0, t_first=st.t or t1, t_end=t1, n_in=n_in,
                                   n_out=len(new), finish=finish)) + "\n")
        return text, finish, n_in, len(new)


    def locked(body):
        with lock:
            return generate(body)


    with torch.no_grad():                                # warm-up, outside the measurements
        w = tok("Hello", return_tensors="pt").to("cuda")
        model.generate(input_ids=w["input_ids"], attention_mask=w["attention_mask"], max_new_tokens=8,
                       do_sample=False, pad_token_id=pad)
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    app = FastAPI()


    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": a.model_dir, "object": "model"}]}


    @app.post("/v1/completions")
    async def completions(request: Request):
        body = await request.json()
        text, finish, n_in, n_out = await run_in_threadpool(locked, body)
        return {"id": "cmpl-" + uuid.uuid4().hex[:12], "object": "text_completion", "created": int(time.time()),
                "model": body.get("model", "local"),
                "choices": [{"text": text, "index": 0, "logprobs": None, "finish_reason": finish}],
                "usage": {"prompt_tokens": n_in, "completion_tokens": n_out, "total_tokens": n_in + n_out}}


    @app.get("/stats")
    async def get_stats():
        return {**stats, "weights_mb": weights_mb, "peak_cuda_mb": torch.cuda.max_memory_allocated() / 2 ** 20,
                "rss_peak_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                "effective_ctx": cap, "native_ctx": native, "quant": a.quant, "sampling": a.sampling, "seed": a.seed}


    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")




# ============================== internal mode 2: llama.cpp proxy (E7) ==============================
def proxy(argv):
    import requests, uvicorn
    from fastapi import FastAPI, Request
    from starlette.concurrency import run_in_threadpool
    from transformers import AutoTokenizer


    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)       # HF tokenizer, only for the token-count check
    ap.add_argument("--upstream", required=True)        # http://127.0.0.1:<llama-server port>
    ap.add_argument("--port", type=int, default=8123)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--sampling", default="greedy", choices=["greedy", "qwen"])
    ap.add_argument("--seed", type=int, default=-1)
    ap.add_argument("--reqlog", required=True)
    a = ap.parse_args(argv)
    tok = AutoTokenizer.from_pretrained(a.model_dir)
    lock = threading.Lock()
    stats = dict(requests=0, prompt_tokens=0, new_tokens=0, gen_seconds=0.0, empty_due_to_ctx=0, hit_length_cap=0,
                 tok_mismatch=0)
    logf = open(a.reqlog, "a", buffering=1)


    def generate(body):
        prompt = body.get("prompt", "")
        if isinstance(prompt, list):
            prompt = prompt[0] if prompt else ""
        max_tokens = int(body.get("max_tokens") or 512)
        stop = body.get("stop") or []
        stop = [stop] if isinstance(stop, str) else list(stop)
        n_in_hf = len(tok(prompt)["input_ids"])
        room = a.ctx - n_in_hf
        if room <= 0:
            stats["empty_due_to_ctx"] += 1
            t = time.time()
            logf.write(json.dumps(dict(i=stats["requests"], t_start=t, t_first=t, t_end=t, n_in=n_in_hf, n_out=0,
                                       n_in_hf=n_in_hf, finish="ctx_overflow")) + "\n")
            return "", "length", n_in_hf, 0
        req = dict(prompt=prompt, n_predict=max(1, min(max_tokens, room)), cache_prompt=False, stop=stop)
        if a.sampling == "qwen":
            req.update(QWEN_SAMPLING, seed=a.seed)
        else:
            req.update(temperature=0.0, top_k=1)
        t0 = time.time()
        r = requests.post(a.upstream + "/completion", json=req, timeout=7200)
        r.raise_for_status()
        d = r.json()
        t1 = time.time()
        tm = d.get("timings") or {}
        n_in = int(tm.get("prompt_n") or d.get("tokens_evaluated") or n_in_hf)
        n_out = int(tm.get("predicted_n") or d.get("tokens_predicted") or 0)
        pre, dec = (tm.get("prompt_ms") or 0) / 1000, (tm.get("predicted_ms") or 0) / 1000
        finish = "length" if (d.get("stopped_limit") or d.get("stop_type") == "limit") else "stop"
        stats["requests"] += 1; stats["prompt_tokens"] += n_in; stats["new_tokens"] += n_out
        stats["gen_seconds"] += t1 - t0; stats["hit_length_cap"] += int(finish == "length")
        stats["tok_mismatch"] += int(abs(n_in - n_in_hf) > 1)
        logf.write(json.dumps(dict(i=stats["requests"], t_start=t0, t_first=t0 + pre, t_end=t1, n_in=n_in, n_out=n_out,
                                   n_in_hf=n_in_hf, prefill_s_server=pre, decode_s_server=dec, finish=finish)) + "\n")
        return d.get("content", ""), finish, n_in, n_out


    def locked(body):
        with lock:
            return generate(body)


    app = FastAPI()


    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": a.model_dir, "object": "model"}]}


    @app.post("/v1/completions")
    async def completions(request: Request):
        body = await request.json()
        text, finish, n_in, n_out = await run_in_threadpool(locked, body)
        return {"id": "cmpl-" + uuid.uuid4().hex[:12], "object": "text_completion", "created": int(time.time()),
                "model": body.get("model", "local"),
                "choices": [{"text": text, "index": 0, "logprobs": None, "finish_reason": finish}],
                "usage": {"prompt_tokens": n_in, "completion_tokens": n_out, "total_tokens": n_in + n_out}}


    @app.get("/stats")
    async def get_stats():
        return {**stats, "effective_ctx": a.ctx, "sampling": a.sampling, "seed": a.seed}


    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")




# ============================== TinyAgent native interface (E8) ==============================
def ta_safe_name(name):
    return re.sub(r"\W", "_", name)                     # TinyAgent's ACTION_PATTERN only matches \w+ names




def ta_type(p):
    t = (p or {}).get("type", "any")
    py = {"integer": "int", "float": "float", "number": "float", "string": "str", "boolean": "bool",
          "dict": "dict", "object": "dict", "tuple": "tuple", "any": "Any"}
    if t == "array":
        return f"list[{ta_type(p.get('items'))}]"
    return py.get(t, t)                                 # Java/JS types (String, ArrayList, ...) are kept as given




def ta_tool_description(f):
    """BFCL function schema -> TinyAgent tool description ('name(arg: type, ...) -> str' + ' - ' lines)."""
    params = (f.get("parameters") or {}).get("properties") or {}
    required = set((f.get("parameters") or {}).get("required") or [])
    sig = ", ".join(f"{k}: {ta_type(v)}" for k, v in params.items())
    lines = [f"{ta_safe_name(f['name'])}({sig}) -> str"]
    desc = " ".join(str(f.get("description", "")).split())
    if desc:
        lines.append(f" - {desc}")
    for k, v in params.items():
        d = " ".join(str(v.get("description", "")).split())
        extra = []
        if "enum" in v:
            extra.append(f"one of {v['enum']}")
        if k not in required:
            extra.append("optional; use an empty string or None if not applicable"
                         + (f"; default {v['default']!r}" if "default" in v else ""))
        lines.append(f" - {k}: {d}" + (f" ({'; '.join(extra)})" if extra else ""))
    return "\n".join(lines) + "\n"




def ta_system_prompt(functions, examples):
    """Same text as TinyAgent's generate_llm_compiler_prompt(tools, example_prompt, custom_instructions)."""
    prefix = ("Given a user query, create a plan to solve it with the utmost parallelizability. "
              f"Each plan should comprise an action from the following {len(functions) + 1} types:\n")
    for i, f in enumerate(functions):
        prefix += f"{i + 1}. {ta_tool_description(f)}\n"
    prefix += f"{len(functions) + 1}. {TA_JOIN_DESCRIPTION}\n\n"
    prefix += (
        "Guidelines:\n"
        " - Each action described above contains input/output types and description.\n"
        "    - You must strictly adhere to the input and output types for each action.\n"
        "    - The action descriptions contain the guidelines. You MUST strictly follow those guidelines when you use the actions.\n"
        " - Each action in the plan should strictly be one of the above types. Follow the Python conventions for each action.\n"
        " - Each action MUST have a unique ID, which is strictly increasing.\n"
        " - Inputs for actions can either be constants or outputs from preceding actions. "
        "In the latter case, use the format $id to denote the ID of the previous action whose output will be the input.\n"
        f" - Always call join as the last action in the plan. Say '{TA_END_OF_PLAN}' after you call join\n"
        " - Ensure the plan maximizes parallelizability.\n"
        " - Only use the provided action types. If a query cannot be addressed using these, invoke the join action for the next steps.\n"
        " - Never explain the plan with comments (e.g. #).\n"
        " - Never introduce new actions other than the ones provided.\n\n")
    prefix += f"{TA_CUSTOM_INSTRUCTIONS}\n\n"
    prefix += "Here are some examples:\n\n"
    prefix += TA_EXAMPLES if examples else ""
    return prefix




def ta_args(s):
    """Arguments of one plan action, parsed as a Python call (positional; keywords tolerated)."""
    import ast
    if not s.strip():
        return [], {}
    try:
        call = ast.parse(f"f({s})", mode="eval").body
        return [ast.literal_eval(x) for x in call.args], {k.arg: ast.literal_eval(k.value) for k in call.keywords}
    except Exception:
        return [s], {}                                   # TinyAgent also falls back to the raw string




def ta_parse_plan(text, functions, lang="python"):
    """TinyAgent LLMCompilerPlanParser regex -> BFCL calls [{orig_name: {param: value}}]."""
    by_safe = {ta_safe_name(f["name"]): f for f in functions}
    calls, n_actions, join = [], 0, False
    for _thought, _idx, name, args, _ in re.findall(rf"(?:{TA_THOUGHT_PATTERN}\n)?{TA_ACTION_PATTERN}", text + "\n"):
        n_actions += 1
        if name == "join":
            join = True
            break
        f = by_safe.get(name)
        if f is None:                                    # TinyAgent stops the plan at an unknown tool
            calls.append({name: {}})
            break
        props = list(((f.get("parameters") or {}).get("properties") or {}).keys())
        required = set((f.get("parameters") or {}).get("required") or [])
        pos, kw = ta_args(args)
        params = {}
        for i, v in enumerate(pos):
            params[props[i] if i < len(props) else f"_extra_arg_{i}"] = v
        params.update(kw)
        # "fill every argument, even if optional": drop the empty fillers of optional parameters
        params = {k: v for k, v in params.items() if k in required or v not in (None, "", [], {})}
        pinfo = (f.get("parameters") or {}).get("properties") or {}
        calls.append({f["name"]: {k: ta_lang_value(v, lang, pinfo.get(k)) for k, v in params.items()}})
    return calls, n_actions, join




JAVA_ELEM = {"integer": "int", "long": "long", "boolean": "boolean", "double": "double", "float": "float",
             "String": "String", "char": "char", "byte": "byte", "short": "short"}




def _num(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return v
    try:
        return int(str(v))
    except ValueError:
        try:
            return float(str(v))
        except ValueError:
            return None




def ta_java_scalar(v, t, quote_str):
    """One Java value in the literal form BFCL's java_type_converter parses."""
    n = _num(v)
    if t == "long" and n is not None:
        return f"{int(n)}L"
    if t in ("integer", "byte", "short") and n is not None:
        return str(int(n))
    if t == "float" and n is not None:
        return f"{float(n)}f"
    if t == "double" and n is not None:
        return str(float(n))
    if t == "boolean" and isinstance(v, bool):
        return "true" if v else "false"
    if t == "char" and len(str(v)) == 1:
        return f"'{v}'"
    if isinstance(v, bool):
        return "true" if v else "false"
    if v is None:
        return "null"
    if isinstance(v, str):
        return json.dumps(v) if quote_str else v
    if isinstance(v, (int, float)):
        return str(v)
    if isinstance(v, dict):
        return ta_java_value(v, "HashMap", None)
    if isinstance(v, (list, tuple)):
        return ta_java_value(v, "ArrayList", None)
    return str(v)




def ta_java_value(v, t, nested):
    if isinstance(v, str) and t in ("Array", "ArrayList", "HashMap"):
        return v                                         # a variable/expression name is passed through unchanged
    if t == "Array":
        items = v if isinstance(v, (list, tuple)) else [v]       # BFCL parse_array keeps quotes -> no quotes here
        return f"new {JAVA_ELEM.get(nested, 'Object')}[]{{" + ", ".join(
            ta_java_scalar(x, nested, False) for x in items) + "}"
    if t == "ArrayList":
        items = v if isinstance(v, (list, tuple)) else [v]       # parse_arraylist strips quotes of String items
        return "new ArrayList<>(Arrays.asList(" + ", ".join(
            ta_java_scalar(x, nested, nested == "String") for x in items) + "))"
    if t == "HashMap" and isinstance(v, dict):
        return "new HashMap<String, Object>() {{ " + " ".join(
            f'put("{k}", {ta_java_scalar(x, None, True)});' for k, x in v.items()) + " }}"
    return ta_java_scalar(v, t, False)




def ta_lang_value(v, lang, pinfo):
    """Java/JavaScript entries are checked against strings that BFCL's Java/JS converters parse."""
    if lang == "java":
        # BFCL rewrites Java params to type "string" and keeps the real type in the description hint
        pinfo = pinfo or {}
        t, nested, desc = pinfo.get("type", "any"), (pinfo.get("items") or {}).get("type"), pinfo.get("description", "")
        m = re.search(r"This is Java (\w+) type parameter", desc)
        if m:
            t = m.group(1)
        elif "any type of Java object" in desc:
            t = "any"
        m = re.search(r"list elements are of type (\w+)", desc)
        if m:
            nested = m.group(1)
        return ta_java_value(v, t, nested)
    if lang == "javascript":
        if isinstance(v, str):
            return v
        if isinstance(v, bool):
            return "true" if v else "false"
        if v is None:
            return "null"
        return str(v) if isinstance(v, (int, float)) else json.dumps(v)
    return v




def make_tinyagent_handler(chat, examples):
    from bfcl_eval.model_handler.local_inference.base_oss_handler import OSSHandler


    def override(f):            # mark for EnforceOverrides (the @overrides decorator cannot resolve a nested class)
        f.__override__ = True
        return f


    class TinyAgentNativeHandler(OSSHandler):
        @override
        def _pre_query_processing_prompting(self, test_entry):
            functions = test_entry["function"]
            self._ta_functions = functions
            tid = test_entry["id"]
            self._ta_lang = "javascript" if "javascript" in tid else ("java" if "java" in tid else "python")
            query = "\n".join(str(msg["content"]) for msg in test_entry["question"][0] if msg["role"] == "user")
            test_entry["question"][0] = [{"role": "system", "content": ta_system_prompt(functions, examples)},
                                         {"role": "user", "content": f"Question: {query}"}]
            return {"message": [], "function": functions}


        @override
        def _format_prompt(self, messages, function):
            if chat:                                     # TinyAgent "local" model type: OpenAI chat endpoint
                return self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            system = "".join(x["content"] for x in messages if x["role"] == "system")
            human = "".join(x["content"] for x in messages if x["role"] == "user")
            return system + "\n\n" + human               # TinyAgent BaseLLM (vLLM completions) path


        @override
        def _query_prompting(self, inference_data):
            prompt = self._format_prompt(inference_data["message"], inference_data["function"])
            inference_data["inference_input_log"] = {"formatted_prompt": prompt}
            n = len(self.tokenizer.tokenize(prompt))
            left = 1000 if self.max_context_length < n + 2 else min(4096, self.max_context_length - n - 2)
            t0 = time.time()
            r = self.client.completions.create(model=self.model_path_or_id, temperature=self.temperature,
                                               prompt=prompt, max_tokens=left, stop=[TA_END_OF_PLAN], timeout=72000)
            return r, time.time() - t0


        @override
        def _parse_query_response_prompting(self, api_response):
            text = api_response.choices[0].text
            calls, n_actions, join = ta_parse_plan(text, getattr(self, "_ta_functions", []),
                                                   getattr(self, "_ta_lang", "python"))
            packed = json.dumps(dict(calls=calls, n_actions=n_actions, join=join), default=str)
            return {"model_responses": text + TA_DECODED + packed,
                    "input_token": api_response.usage.prompt_tokens,
                    "output_token": api_response.usage.completion_tokens}


        @override
        def decode_ast(self, result, language, has_tool_call_tag):
            if TA_DECODED not in str(result):
                raise ValueError("no TinyAgent plan in output")
            d = json.loads(str(result).split(TA_DECODED, 1)[1])
            if d["n_actions"] == 0:
                raise ValueError("no parseable plan action")
            return [{n: p} for c in d["calls"] for n, p in c.items()]      # values already in the entry's language


        @override
        def decode_execute(self, result, has_tool_call_tag):
            out = []
            for c in self.decode_ast(result, "python", has_tool_call_tag):
                for n, p in c.items():
                    out.append(f"{n}({', '.join(f'{k}={v!r}' for k, v in p.items())})")
            return out


    return TinyAgentNativeHandler




# ============================== internal mode 3: bfcl CLI + registration ==============================
def bfcl_cli(argv):
    from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING, ModelConfig
    from bfcl_eval.model_handler.local_inference.base_oss_handler import OSSHandler
    from bfcl_eval.model_handler.local_inference.quick_testing_oss import QuickTestingOSSHandler


    for m in MODELS:
        reg, key = m.get("reg"), m["bfcl"]
        if not reg or key in MODEL_CONFIG_MAPPING:
            continue
        if "clone_from" in reg:
            MODEL_CONFIG_MAPPING[key] = dataclasses.replace(
                MODEL_CONFIG_MAPPING[reg["clone_from"]], model_name=key, display_name=m["name"])
        else:   # generic handler: prompt built with the model's own HF chat template
            MODEL_CONFIG_MAPPING[key] = ModelConfig(
                model_name=key, display_name=m["name"], url=reg.get("url", ""), org=reg.get("org", ""),
                license="unknown", model_handler=QuickTestingOSSHandler, input_price=None,
                output_price=None, is_fc_model=False, underscore_to_dot=False)
    for iface, cfg in TA_IFACES.items():                # E8: TinyAgent with its own planner prompt and parser
        if cfg["key"] not in MODEL_CONFIG_MAPPING:
            MODEL_CONFIG_MAPPING[cfg["key"]] = ModelConfig(
                model_name=cfg["key"], display_name=f"TinyAgent-1.1B ({iface})",
                url="https://github.com/SqueezeAILab/TinyAgent", org="squeeze-ai-lab", license="MIT",
                model_handler=make_tinyagent_handler(cfg["chat"], cfg["examples"]), input_price=None,
                output_price=None, is_fc_model=False, underscore_to_dot=False)


    if os.environ.get("FINAL_BFCL_NOTHINK") == "1":    # same effect as enable_thinking=False in Qwen3's template
        from bfcl_eval.model_handler.local_inference.qwen_fc import QwenFCHandler
        orig = QwenFCHandler._format_prompt


        def patched(self, *a, **k):
            return orig(self, *a, **k) + "<think>\n\n</think>\n\n"
        QwenFCHandler._format_prompt = patched


    ids_file = os.environ.get("FINAL_BFCL_IDS")
    if ids_file:                                        # subset workloads: bfcl generate --run-ids
        try:
            from bfcl_eval.constants.eval_config import TEST_IDS_TO_GENERATE_PATH as dst
        except ImportError:
            fail("bfcl_eval has no TEST_IDS_TO_GENERATE_PATH; this bfcl-eval version cannot run ID subsets")
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ids_file, dst)


    if argv[:1] == ["check-registry"]:
        bad = 0
        for m in MODELS:
            e = MODEL_CONFIG_MAPPING.get(m["bfcl"])
            h = getattr(e, "model_handler", None)
            local = isinstance(h, type) and issubclass(h, OSSHandler)
            print(("ok  " if local else "BAD ") + f"{m['name']:<16} {m['bfcl']:<40} handler={getattr(h, '__name__', h)}")
            bad += (not local)
        sys.exit(1 if bad else 0)


    sys.argv = ["bfcl"] + argv
    from bfcl_eval.__main__ import cli
    cli()




# ============================== helpers ==============================
def log(msg=""):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}" if msg else "", flush=True)




def fail(msg):
    print("ERROR: " + msg, flush=True)
    sys.exit(1)




def sh(cmd, timeout=60):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout).stdout.strip()
    except Exception:
        return ""




def drop_caches():
    return subprocess.run("sync; echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null 2>&1", shell=True).returncode == 0




def free_gb():
    return shutil.disk_usage(ROOT).free / GB




def disk_bytes(d):
    return sum(f.stat().st_size for f in Path(d).rglob("*") if f.is_file() and ".cache" not in f.parts)




def power_mode():
    out = sh("nvpmodel -q 2>/dev/null") or sh("sudo -n nvpmodel -q 2>/dev/null")
    m = re.search(r"NV Power Mode:\s*(\S+)", out)
    return m.group(1) if m else "UNKNOWN_MODE"




def run_path(spec, mode):
    return OUT / "runs" / mode / spec.model / spec.tag() / f"rep{spec.rep}"




class Tegra:
    """tegrastats at 100 ms, every line prefixed with host time.time(), streamed to a file."""


    def __init__(self, path):
        self.path, self.proc, self.ok = Path(path), None, False


    def _pump(self, p, f):
        try:
            for line in p.stdout:
                f.write(f"{time.time():.3f} {line}")
                self.ok = True
        except Exception:
            pass


    def start(self):
        if not shutil.which("tegrastats"):
            log("WARNING: tegrastats not found -> no power/memory data")
            return self
        self.f = open(self.path, "a", buffering=1)
        for prefix in ([], ["sudo", "-n"]):
            try:
                p = subprocess.Popen(prefix + ["tegrastats", "--interval", "100"], stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True, bufsize=1)
            except Exception:
                continue
            threading.Thread(target=self._pump, args=(p, self.f), daemon=True).start()
            time.sleep(2)
            if self.ok:
                self.proc = p
                return self
            try: p.kill()
            except Exception: pass
        log("WARNING: tegrastats produced no output -> no power/memory data")
        return self


    def stop(self):
        if self.proc is not None:
            try:
                self.proc.send_signal(signal.SIGINT); self.proc.wait(timeout=5)
            except Exception:
                try: self.proc.kill()
                except Exception: pass
            sh("sudo -n pkill -x tegrastats; pkill -x tegrastats", 15)
            self.proc = None
        try: self.f.close()
        except Exception: pass




def wait_http(url, proc, timeout=1800):
    import requests
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early (code {proc.returncode}); see messages above")
        try:
            if requests.get(url, timeout=3).status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(2)
    raise TimeoutError(f"{url} did not become ready")




def port_busy(port):
    import requests
    try:
        requests.get(f"http://127.0.0.1:{port}/", timeout=2)
        return True
    except requests.RequestException:
        return False




def stop_proc(p):
    if p is None or p.poll() is not None:
        return
    p.terminate()
    try: p.wait(60)
    except subprocess.TimeoutExpired:
        p.kill(); p.wait()




def run_bfcl(args, env):
    cmd = [PY, SELF, "--bfcl"] + args
    log("$ " + " ".join(cmd))
    subprocess.run(cmd, check=True, env=env, cwd=ROOT)




# ---- workloads ----
def dataset_ids():
    import bfcl_eval
    data = Path(bfcl_eval.__file__).resolve().parent / "data"
    ids = {}
    for cat in CATS:
        files = sorted(f for f in data.rglob("*.json") if re.fullmatch(rf"BFCL_v\d+_{cat}\.json", f.name))
        if not files:
            fail(f"BFCL data file for {cat} not found under {data}")
        rows = [json.loads(l) for l in files[-1].read_text().splitlines() if l.strip()]
        ids[cat] = [r["id"] for r in rows]
        if len(ids[cat]) != EXPECTED[cat]:
            fail(f"{files[-1].name}: {len(ids[cat])} entries, expected {EXPECTED[cat]}")
    return ids




def make_workloads(full):
    rng = random.Random(SUBSET_SEED)
    s300 = {}
    for c in CATS:
        pos = {x: i for i, x in enumerate(full[c])}
        s300[c] = sorted(rng.sample(full[c], S300_COUNTS[c]), key=pos.get)
    return {"FULL": full, "S300": s300,
            "S600": {"simple_python": full["simple_python"], "multiple": full["multiple"]},
            "SMOKE": {c: full[c][:SMOKE_PER_CAT] for c in CATS}}




def workloads():
    f = OUT / "workloads" / "workloads.json"
    if f.exists():
        return json.loads(f.read_text())         # never regenerated: S300 stays fixed for the whole campaign
    f.parent.mkdir(parents=True, exist_ok=True)
    w = make_workloads(dataset_ids())
    f.write_text(json.dumps(w, indent=1))
    log(f"workloads written to {f}")
    return w




def result_file(res_dir, cat):
    for f in Path(res_dir).rglob("*_result.json"):
        if re.fullmatch(rf"BFCL_v\d+_{cat}_result\.json", f.name):
            return f
    return None




def complete(res_dir, ids, cats):
    for c in cats:
        f = result_file(res_dir, c)
        if f is None or sum(1 for l in f.read_text().splitlines() if l.strip()) != len(ids[c]):
            return False
    return True




def repair_results(run_dir):                        # a hard power-off can leave a half-written last line
    for f in Path(run_dir).rglob("*_result.json"):
        lines = f.read_text().splitlines()
        while lines and not lines[-1].strip():
            lines.pop()
        if not lines:
            continue
        try:
            json.loads(lines[-1])
        except Exception:
            shutil.copy(f, str(f) + ".bak")
            f.write_text("\n".join(lines[:-1]) + ("\n" if len(lines) > 1 else ""))
            log(f"repaired truncated last line in {f}")




# ---- download (pinned) / gguf / delete ----
def pinned_sha(repo):
    f = OUT / "env" / "model_shas.json"
    shas = json.loads(f.read_text()) if f.exists() else {}
    if repo not in shas:
        from huggingface_hub import HfApi
        shas[repo] = HfApi().model_info(repo).sha
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(shas, indent=2))
        log(f"pinned {repo} @ {shas[repo]}")
    return shas[repo]




def need_bytes(repo, sha):
    try:
        from huggingface_hub import HfApi
        info = HfApi().model_info(repo, revision=sha, files_metadata=True)
        return sum((s.size or 0) for s in info.siblings if s.rfilename.endswith(".safetensors"))
    except Exception:
        return None




def download_one(m):
    from huggingface_hub import snapshot_download
    d = ROOT / m["dir"]
    d.mkdir(parents=True, exist_ok=True)
    sha = pinned_sha(m["hf"])
    need = need_bytes(m["hf"], sha)
    if need and free_gb() * GB < need * 3.2 + 2 * GB:   # room for HF weights + F16 and Q4 GGUF copies (E7)
        log(f"WARNING: low disk ({free_gb():.1f} GB free, weights {need / GB:.1f} GB)")
    log(f"downloading {m['hf']}@{sha[:12]} -> {d}")
    t0 = time.time()
    snapshot_download(repo_id=m["hf"], revision=sha, local_dir=str(d), allow_patterns=PATTERNS)
    if m.get("tok_repo") and not (d / "tokenizer_config.json").exists():
        snapshot_download(repo_id=m["tok_repo"], revision=pinned_sha(m["tok_repo"]), local_dir=str(d),
                          allow_patterns=["tokenizer*", "special_tokens_map.json", "*.model"])
    if not ((d / "config.json").exists() and (d / "tokenizer_config.json").exists() and any(d.glob("*.safetensors"))):
        raise RuntimeError(f"{m['name']}: download incomplete")
    log(f"{m['name']}: {disk_bytes(d) / GB:.2f} GB on disk, {(time.time() - t0) / 60:.1f} min")




def gguf_dir(m):
    return MODELS_DIR / (Path(m["dir"]).name + "-gguf")




def gguf_path(m, prec):
    return gguf_dir(m) / f"{prec}.gguf"




def prepare_gguf(m, precs, llama):
    gguf_dir(m).mkdir(parents=True, exist_ok=True)
    f16, q4 = gguf_path(m, "f16"), gguf_path(m, "q4km")
    if not f16.exists():
        log(f"{m['name']}: converting to GGUF F16")
        subprocess.run([PY, str(llama / "convert_hf_to_gguf.py"), str(ROOT / m["dir"]), "--outtype", "f16",
                        "--outfile", str(f16)], check=True)
    if "q4km" in precs and not q4.exists():
        log(f"{m['name']}: quantizing to Q4_K_M")
        subprocess.run([str(llama / "build" / "bin" / "llama-quantize"), str(f16), str(q4), "Q4_K_M"], check=True)




def delete_model(m):
    for d in (ROOT / m["dir"], gguf_dir(m)):
        d = d.resolve()
        if MODELS_DIR.resolve() not in d.parents:
            raise RuntimeError(f"refusing to delete {d}: not inside {MODELS_DIR}")
        if d.exists():
            gb = disk_bytes(d) / GB
            shutil.rmtree(d)
            log(f"{m['name']}: deleted {d.name} ({gb:.2f} GB); free disk {free_gb():.1f} GB")
    drop_caches()




# ============================== one run ==============================
def generate_run(spec, m, a, mode, W, rd):
    import requests
    ids = W[spec.workload]
    cats = [c for c in CATS if ids.get(c)]
    subset = spec.workload != "FULL"
    mdir = (ROOT / m["dir"]).resolve()
    (rd / "bfcl_root").mkdir(parents=True, exist_ok=True)
    ids_file = rd / "ids.json"
    ids_file.write_text(json.dumps({c: ids[c] for c in cats}))
    env = os.environ.copy()
    env.update(LOCAL_SERVER_ENDPOINT="127.0.0.1", LOCAL_SERVER_PORT=str(a.port), PYTHONUNBUFFERED="1",
               BFCL_PROJECT_ROOT=str(rd / "bfcl_root"), FINAL_BFCL_NOTHINK="1" if spec.think == "nothink" else "0")
    if subset:
        env["FINAL_BFCL_IDS"] = str(ids_file)
    reqlog = rd / "requests.jsonl"
    if port_busy(a.port) or (spec.backend == "llamacpp" and port_busy(a.llama_port)):
        raise RuntimeError("server port already in use")


    T, procs, stats, ok, weights_bytes = {}, [], {}, False, None
    cold = drop_caches()
    tg = Tegra(rd / "tegrastats.log").start()
    try:
        T["idle_pre"] = [time.time()]; time.sleep(IDLE_S); T["idle_pre"].append(time.time())
        T["load_start"] = time.time()
        if spec.backend == "hf":
            log(f"{spec.model} [{spec.tag()} rep{spec.rep}]: loading (Transformers)")
            procs.append(subprocess.Popen(
                [PY, SELF, "--serve", "--model-dir", str(mdir), "--port", str(a.port), "--ctx", str(a.ctx),
                 "--quant", "nf4" if spec.precision == "nf4" else "none", "--sampling", spec.sampling,
                 "--seed", str(spec.seed), "--reqlog", str(reqlog)], env=env, cwd=ROOT))
        else:
            gguf = gguf_path(m, spec.precision)
            weights_bytes = gguf.stat().st_size
            log(f"{spec.model} [{spec.tag()} rep{spec.rep}]: loading (llama.cpp {gguf.name})")
            llog = open(rd / "llama_server.log", "w")
            procs.append(subprocess.Popen(
                [str(a.llamacpp_dir / "build" / "bin" / "llama-server"), "-m", str(gguf), "-ngl", "999",
                 "-c", str(a.ctx), "-np", "1", "--host", "127.0.0.1", "--port", str(a.llama_port)],
                stdout=llog, stderr=subprocess.STDOUT))
            wait_http(f"http://127.0.0.1:{a.llama_port}/health", procs[-1])
            procs.append(subprocess.Popen(
                [PY, SELF, "--proxy", "--model-dir", str(mdir), "--upstream", f"http://127.0.0.1:{a.llama_port}",
                 "--port", str(a.port), "--ctx", str(a.ctx), "--sampling", spec.sampling, "--seed", str(spec.seed),
                 "--reqlog", str(reqlog)], env=env, cwd=ROOT))
        wait_http(f"http://127.0.0.1:{a.port}/v1/models", procs[-1])
        T["ready"] = time.time()
        log(f"{spec.model}: loaded in {T['ready'] - T['load_start']:.1f}s; generating {spec.workload}")
        T["gen_start"] = time.time()
        run_bfcl(["generate", "--model", bfcl_key(spec, m), "--test-category", ",".join(cats), "--skip-server-setup",
                  "--local-model-path", str(mdir), "--result-dir", str(rd / "result"), "--num-threads", "1"]
                 + (["--run-ids"] if subset else []), env)
        T["gen_end"] = time.time()
        try:
            stats = requests.get(f"http://127.0.0.1:{a.port}/stats", timeout=30).json()
        except Exception:
            stats = {}
        ok = complete(rd / "result", ids, cats)
    finally:
        for p in reversed(procs):
            stop_proc(p)
        time.sleep(3)
        T["idle_post"] = [time.time()]; time.sleep(IDLE_S); T["idle_post"].append(time.time())
        tg.stop()
        meta = dict(status="generated" if ok else "failed", spec=dataclasses.asdict(spec), mode=mode,
                    model_repo=m["hf"], model_sha=pinned_sha(m["hf"]), bfcl_key=bfcl_key(spec, m),
                    handler=m["fc"] if spec.iface == "bfcl" else f"tinyagent-native:{spec.iface}",
                    categories=cats, n_entries=sum(len(ids[c]) for c in cats), subset=subset, t=T,
                    cold_load=cold, server=stats, weights_bytes=weights_bytes, ctx=a.ctx,
                    resumed=bool(a.resume_partial and (rd / "requests.jsonl").exists()),
                    room_temp_c=a.room_temp, clocks=sh("sudo -n jetson_clocks --show 2>/dev/null"),
                    finished=time.strftime("%Y-%m-%d %H:%M:%S"))
        (rd / "meta.json").write_text(json.dumps(meta, indent=2))
    if not ok:
        raise RuntimeError("generation incomplete")
    return env, cats, subset




def execute(spec, m, a, mode, W):
    rd = run_path(spec, mode)
    if (rd / "DONE").exists():
        log(f"{spec.model} [{spec.tag()} rep{spec.rep}]: done -> skip")
        return
    ids = W[spec.workload]
    cats = [c for c in CATS if ids.get(c)]
    meta = json.loads((rd / "meta.json").read_text()) if (rd / "meta.json").exists() else {}
    repair_results(rd)
    if meta.get("status") == "generated" and complete(rd / "result", ids, cats):
        env = os.environ.copy()
        env.update(PYTHONUNBUFFERED="1", BFCL_PROJECT_ROOT=str(rd / "bfcl_root"))
        subset = spec.workload != "FULL"
    else:
        if rd.exists() and not a.resume_partial:
            log(f"{spec.model} [{spec.tag()}]: incomplete earlier attempt -> deleting and restarting (clean cost)")
            shutil.rmtree(rd)
        rd.mkdir(parents=True, exist_ok=True)
        env, cats, subset = generate_run(spec, m, a, mode, W, rd)
    log(f"{spec.model} [{spec.tag()} rep{spec.rep}]: evaluating")
    run_bfcl(["evaluate", "--model", bfcl_key(spec, m), "--test-category", ",".join(cats), "--result-dir", str(rd / "result"),
              "--score-dir", str(rd / "score")] + (["--partial-eval"] if subset else []), env)
    (rd / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))




# ============================== analysis ==============================
def wilson(k, n, z=1.959964):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * (c - h), 100 * (c + h))




def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)




def trapz(y, x):
    import numpy as np
    f = getattr(np, "trapezoid", None) or np.trapz
    return float(f(y, x))




def energy(ts, ps, t0, t1):
    """Joules between t0 and t1, linear interpolation between 100 ms samples."""
    import numpy as np
    if ts is None or len(ts) < 2 or t1 <= t0:
        return None
    inner = ts[(ts > t0) & (ts < t1)]
    grid = np.concatenate([[t0], inner, [t1]])
    return trapz(np.interp(grid, ts, ps), grid)




def parse_tegra(path):
    import numpy as np
    path = Path(path)
    if not path.exists():
        return None
    T, P, RAM, EMC, GPU, TMAX, src = [], [], [], [], [], [], None
    for line in path.read_text(errors="ignore").splitlines():
        parts = line.split(" ", 1)
        if len(parts) < 2:
            continue
        try:
            t = float(parts[0])
        except ValueError:
            continue
        body = parts[1]
        rails = {n: int(c) for n, c, _ in re.findall(r"(\w+) (\d+)mW/(\d+)mW", body)}
        if all(r in rails for r in MODULE_RAILS):
            p, src = sum(rails[r] for r in MODULE_RAILS) / 1000, "3-rail sum (GPU_SOC+CPU_CV+SYS_5V0)"
        elif "VDD_IN" in rails:
            p, src = rails["VDD_IN"] / 1000, "VDD_IN"
        elif rails:
            p, src = sum(rails.values()) / 1000, "sum of all rails"
        else:
            continue
        mr = re.search(r"RAM (\d+)/(\d+)MB", body)
        me = re.search(r"EMC_FREQ (\d+)%(?:@\[?(\d+)\]?)?", body)
        mg = re.search(r"GR3D_FREQ (\d+)%", body)
        temps = [float(x) for x in re.findall(r"\w+@(-?\d+(?:\.\d+)?)C\b", body)]
        T.append(t); P.append(p)
        RAM.append(float(mr.group(1)) if mr else np.nan)
        EMC.append(float(me.group(2)) if me and me.group(2) else np.nan)
        GPU.append(float(mg.group(1)) if mg else np.nan)
        TMAX.append(max(temps) if temps else np.nan)
    if len(T) < 2:
        return None
    return dict(t=np.array(T), p=np.array(P), ram=np.array(RAM), emc=np.array(EMC), gpu=np.array(GPU),
                tmax=np.array(TMAX), src=src)




def _win(tg, key, t0, t1):
    import numpy as np
    sel = (tg["t"] >= t0) & (tg["t"] <= t1)
    v = tg[key][sel]
    v = v[~np.isnan(v)] if v.dtype.kind == "f" else v
    return v




def load_run(rd):
    import numpy as np
    meta = json.loads((rd / "meta.json").read_text())
    spec = RunSpec(**meta["spec"])
    res = {}
    for f in (rd / "result").rglob("*_result.json"):
        mm = re.fullmatch(r"BFCL_v\d+_(.+)_result\.json", f.name)
        if not mm or mm.group(1) not in CATS:
            continue
        for l in f.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                res[r["id"]] = dict(cat=mm.group(1), lat=r.get("latency"), out=r.get("output_token_count"),
                                    reas=bool((r.get("reasoning_content") or "").strip()))
    failed = set()
    for f in (rd / "score").rglob("*_score.json"):
        mm = re.fullmatch(r"BFCL_v\d+_(.+)_score\.json", f.name)
        if not mm or mm.group(1) not in CATS:
            continue
        lines = [l for l in f.read_text().splitlines() if l.strip()]
        failed |= {json.loads(l).get("id") for l in lines[1:]}
    correct = {i: (i not in failed) for i in res}
    reqs = [json.loads(l) for l in (rd / "requests.jsonl").read_text().splitlines() if l.strip()] \
        if (rd / "requests.jsonl").exists() else []
    tg = parse_tegra(rd / "tegrastats.log")
    T = meta["t"]


    n = len(res)
    k = sum(correct.values())
    row = dict(mode=meta["mode"], model=spec.model, handler=meta["handler"], workload=spec.workload, think=spec.think,
               backend=spec.backend, precision=spec.precision, sampling=spec.sampling, seed=spec.seed, rep=spec.rep,
               iface=spec.iface, tag=spec.tag(), n_entries=n, correct=k, acc=100 * k / n if n else None)
    row["acc_lo"], row["acc_hi"] = wilson(k, n)
    for c in CATS:
        ci = [i for i, r in res.items() if r["cat"] == c]
        row[f"acc_{c}"] = 100 * sum(correct[i] for i in ci) / len(ci) if ci else None
    if all(row[f"acc_{c}"] is not None for c in SIMPLE):
        row["simple_macro"] = sum(row[f"acc_{c}"] for c in SIMPLE) / 3
        si = [i for i, r in res.items() if r["cat"] in SIMPLE]
        row["simple_micro"] = 100 * sum(correct[i] for i in si) / len(si)
    pos = [i for i, r in res.items() if r["cat"] != "irrelevance"]
    row["acc_positive"] = 100 * sum(correct[i] for i in pos) / len(pos) if pos else None
    row["reasoning_pct"] = 100 * sum(r["reas"] for r in res.values()) / n if n else None


    if reqs:
        L = np.array([q["t_end"] - q["t_start"] for q in reqs])
        nin = np.array([q["n_in"] for q in reqs], float)
        nout = np.array([q["n_out"] for q in reqs], float)
        pre = np.array([q["t_first"] - q["t_start"] for q in reqs])
        dec = L - pre
        row.update(n_requests=len(reqs), lat_mean_s=L.mean(), lat_p50_s=np.median(L), lat_p95_s=np.percentile(L, 95),
                   in_tok_mean=nin.mean(), out_tok_mean=nout.mean(), out_tok_p50=np.median(nout),
                   out_tok_p95=np.percentile(nout, 95), prefill_mean_s=pre.mean(),
                   prefill_share=pre.sum() / L.sum() if L.sum() else None,
                   decode_tok_s=(nout - 1).clip(min=0).sum() / dec.sum() if dec.sum() > 0 else None,
                   hit_len_cap=sum(q["finish"] == "length" for q in reqs),
                   ctx_overflow=sum(q["finish"] == "ctx_overflow" for q in reqs))
        if "n_in_hf" in reqs[0]:
            row["tok_mismatch_pct"] = 100 * float(np.mean([abs(q["n_in"] - q["n_in_hf"]) > 1 for q in reqs]))
        ok = L > 0
        if ok.sum() >= 10:                                  # L = n_in/R_pre + n_out*t_tok + c
            X = np.c_[nin[ok], nout[ok], np.ones(ok.sum())]
            coef, *_ = np.linalg.lstsq(X, L[ok], rcond=None)
            pred = X @ coef
            ss = ((L[ok] - L[ok].mean()) ** 2).sum()
            row.update(fit_s_per_in_tok=coef[0], fit_t_tok_s=coef[1], fit_c_s=coef[2],
                       fit_r2=1 - ((L[ok] - pred) ** 2).sum() / ss if ss > 0 else None)
    s = meta.get("server") or {}
    row.update(load_s=T["ready"] - T["load_start"] if "ready" in T else None, cold_load=meta.get("cold_load"),
               weights_mb=s.get("weights_mb") or ((meta.get("weights_bytes") or 0) / 2 ** 20 or None),
               peak_cuda_mb=s.get("peak_cuda_mb"))
    req_rows = []
    if tg is not None and "gen_start" in T:
        g0, g1 = T["gen_start"], T["gen_end"]
        idle_p = np.concatenate([_win(tg, "p", *T["idle_pre"]), _win(tg, "p", *T["idle_post"])])
        idle_w = float(idle_p.mean()) if len(idle_p) else None
        E = energy(tg["t"], tg["p"], g0, g1)
        ram_idle = _win(tg, "ram", *T["idle_pre"])
        ram_gen = _win(tg, "ram", g0, g1)
        emc, temp, gpu = _win(tg, "emc", g0, g1), _win(tg, "tmax", g0, g1), _win(tg, "gpu", g0, g1)
        row.update(power_src=tg["src"], idle_w=idle_w, gen_time_s=g1 - g0,
                   mean_w=E / (g1 - g0) if E is not None else None,
                   energy_j_per_entry=E / n if (E is not None and n) else None,
                   net_j_per_entry=(E - idle_w * (g1 - g0)) / n if (E is not None and idle_w is not None and n) else None,
                   ram_delta_mb=float(ram_gen.max() - ram_idle.mean()) if len(ram_gen) and len(ram_idle) else None,
                   gpu_util_pct=float(gpu.mean()) if len(gpu) else None,
                   emc_mhz_mean=float(emc.mean()) if len(emc) else None,
                   temp_max_c=float(temp.max()) if len(temp) else None)
        if row.get("energy_j_per_entry") and row["acc"]:
            row["j_per_correct"] = row["energy_j_per_entry"] / (row["acc"] / 100)
        for q in reqs:
            e = energy(tg["t"], tg["p"], q["t_start"], q["t_end"]) if q["t_end"] > q["t_start"] else 0.0
            req_rows.append(dict(mode=row["mode"], model=spec.model, tag=spec.tag(), rep=spec.rep, i=q["i"],
                                 n_in=q["n_in"], n_out=q["n_out"], latency_s=q["t_end"] - q["t_start"],
                                 prefill_s=q["t_first"] - q["t_start"], finish=q["finish"], energy_j=e,
                                 mean_w=e / (q["t_end"] - q["t_start"]) if e and q["t_end"] > q["t_start"] else None))
    return row, correct, req_rows




T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}




def report(show=True):
    import numpy as np, pandas as pd
    runs_root = OUT / "runs"
    dirs = sorted(p.parent for p in runs_root.rglob("DONE")) if runs_root.exists() else []
    if not dirs:
        if show: print("No finished runs yet.")
        return
    full_plan = build_plan(ALL_EXPS, reps=9)
    rows, corr, reqrows = [], {}, []
    for rd in dirs:
        try:
            row, c, rq = load_run(rd)
        except Exception as e:
            log(f"report: cannot read {rd}: {e}")
            continue
        spec = RunSpec(**json.loads((rd / "meta.json").read_text())["spec"])
        exps = sorted(full_plan.get(spec, {"SMOKE"} if spec.workload == "SMOKE" else {"ad hoc"}))
        row["experiments"] = " ".join(exps)
        rows.append(row); corr[rd] = (row, c); reqrows += rq
    sdir = OUT / "summary"
    sdir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(sdir / "runs.csv", index=False)
    pd.DataFrame(reqrows).to_csv(sdir / "requests_all.csv", index=False)


    # repeats: same configuration, different rep
    key = ["mode", "model", "tag"]
    rep_rows = []
    for k, g in df.groupby(key):
        if len(g) < 2:
            continue
        r = dict(zip(key, k), reps=len(g))
        for col in ("acc", "lat_mean_s", "decode_tok_s", "mean_w", "energy_j_per_entry", "load_s", "peak_cuda_mb"):
            if col in g and g[col].notna().sum() >= 2:
                v = g[col].dropna().astype(float)
                r[f"{col}_mean"] = v.mean()
                r[f"{col}_ci95"] = T975.get(len(v) - 1, 2.0) * v.std(ddof=1) / math.sqrt(len(v))
        rep_rows.append(r)
    pd.DataFrame(rep_rows).to_csv(sdir / "repeats.csv", index=False)


    # paired tests: same mode+model, rep 1, exactly one factor differs (thinking | sampling | runtime/precision)
    fac = lambda r: (r["think"], (r["sampling"], r["seed"]), (r["backend"], r["precision"]), r["iface"])
    names = ("thinking", "sampling", "runtime/precision", "interface")
    pair_rows = []
    items = [(rd, r, c) for rd, (r, c) in corr.items() if r["rep"] == 1 and r["workload"] != "SMOKE"]
    for (_, ra, ca), (_, rb, cb) in combinations(items, 2):
        if (ra["mode"], ra["model"]) != (rb["mode"], rb["model"]):
            continue
        diff = [nm for nm, x, y in zip(names, fac(ra), fac(rb)) if x != y]
        if len(diff) != 1:
            continue
        common = set(ca) & set(cb)
        if len(common) < 50:
            continue
        both = sum(ca[i] and cb[i] for i in common)
        oa = sum(ca[i] and not cb[i] for i in common)
        ob = sum(cb[i] and not ca[i] for i in common)
        na_ = len(common)
        pair_rows.append(dict(mode=ra["mode"], model=ra["model"], factor=diff[0], A=ra["tag"], B=rb["tag"],
                              common=na_, both=both, only_A=oa, only_B=ob, neither=na_ - both - oa - ob,
                              acc_A=100 * (both + oa) / na_, acc_B=100 * (both + ob) / na_,
                              mcnemar_p=mcnemar_exact(oa, ob)))
    pd.DataFrame(pair_rows).to_csv(sdir / "paired_tests.csv", index=False)


    write_readme()
    cols = ["mode", "model", "tag", "rep", "n_entries", "acc", "acc_lo", "acc_hi", "acc_positive", "lat_mean_s",
            "out_tok_p50", "out_tok_p95", "prefill_share", "decode_tok_s", "mean_w", "energy_j_per_entry",
            "net_j_per_entry", "j_per_correct", "peak_cuda_mb", "ram_delta_mb", "load_s", "fit_t_tok_s", "fit_r2"]
    fmt = lambda d: d[[c for c in cols if c in d.columns]].round(3).fillna("-").to_markdown(index=False)
    hw = sorted((OUT / "env").glob("hardware_*.json"))
    hwj = json.loads(hw[-1].read_text()) if hw else {}
    md_ = [f"# BFCL experiments on Jetson AGX Orin -- report", "",
           f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')} from {len(df)} finished runs.",
           f"Platform: {hwj.get('nv_tegra_release', '?')} | torch {hwj.get('torch', '?')} | "
           f"transformers {hwj.get('transformers', '?')} | bfcl-eval {hwj.get('bfcl_eval', '?')}", ""]
    for e in ALL_EXPS + ["SMOKE"]:
        sub = df[df["experiments"].str.split().apply(lambda xs: e in xs)]
        if len(sub):
            md_ += [f"## {e}: {EXP_TITLES[e]}", "", fmt(sub.sort_values(["mode", "model", "tag", "rep"])), ""]
    acc_cols = ["mode", "model", "tag", "rep"] + [f"acc_{c}" for c in CATS] + ["simple_macro", "simple_micro"]
    md_ += ["## Accuracy by category (%)", "",
            df[[c for c in acc_cols if c in df.columns]].round(2).fillna("-").to_markdown(index=False), ""]
    if rep_rows:
        md_ += ["## Repeats (mean and 95% CI half-width)", "",
                pd.DataFrame(rep_rows).round(3).fillna("-").to_markdown(index=False), ""]
    if pair_rows:
        md_ += ["## Paired comparisons (same entries, exact McNemar)", "",
                pd.DataFrame(pair_rows).round(4).to_markdown(index=False), ""]
    (sdir / "report.md").write_text("\n".join(md_))
    if show:
        print("\n".join(md_))
        log(f"saved: {sdir}/runs.csv, requests_all.csv, repeats.csv, paired_tests.csv, report.md")




def write_readme():
    (OUT / "README.md").write_text("""# final_bfcl_results


Produced by `final_bfcl.py` on one Jetson AGX Orin (64 GB). Layout:


- `env/` -- hardware_<time>.json (JetPack, nvpmodel, clocks, versions), pip_freeze_<time>.txt, model_shas.json (pinned revisions)
- `workloads/workloads.json` -- entry IDs of FULL (1,390), S300 (300 stratified, seed 20261123), S600 (simple_python + multiple), SMOKE
- `runs/<power mode>/<model>/<backend>_<precision>_<think>_<sampling>_<workload>/rep<k>/`
  - `meta.json` -- configuration, pinned SHA, host-time markers (idle_pre, load_start, ready, gen_start, gen_end, idle_post), server stats
  - `requests.jsonl` -- one line per request: t_start, t_first (first token), t_end, n_in, n_out, finish
  - `tegrastats.log` -- 100 ms samples, each line prefixed with host time
  - `result/`, `score/` -- BFCL generate / evaluate outputs; `DONE` -- run finished and scored
- `summary/runs.csv` -- one row per run (all metrics); `requests_all.csv` -- every request with its integrated energy
- `summary/repeats.csv` -- mean and 95% CI across repeats; `paired_tests.csv` -- exact McNemar for one-factor pairs
- `summary/report.md` -- tables per experiment (E1-E16)
- E8 runs (`..._ta-raw`, `_ta-chat`, `_ta-raw-noex`): BFCL result text = raw TinyAgent plan + `<<TINYAGENT_DECODED>>` + JSON of the decoded calls


Definitions:
- accuracy: BFCL AST per entry; acc_lo/acc_hi = 95% Wilson interval; acc_positive excludes irrelevance entries
- latency: t_end - t_start per request (server side); prefill = t_first - t_start; decode_tok_s = (n_out - 1) / decode time
- power: tegrastats VDD_GPU_SOC + VDD_CPU_CV + VIN_SYS_5V0 (module power, not wall power)
- energy_j_per_entry: power integrated over the generation window / entries; net subtracts idle power (mean of the two 10 s idle windows)
- j_per_correct = energy_j_per_entry / accuracy
- fit_*: least squares of latency = n_in*fit_s_per_in_tok + n_out*fit_t_tok_s + fit_c_s over the run's requests
- llama.cpp runs: t_first = t_start + server prompt time; tok_mismatch_pct = prompts whose llama.cpp and HF token counts differ by > 1
""")




# ============================== main ==============================
def record_env(mode, torch_info):
    e = OUT / "env"
    e.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    hw = {"date": ts, "nv_tegra_release": sh("head -1 /etc/nv_tegra_release"), "kernel": sh("uname -r"),
          "nvpmodel_mode": mode, "nvpmodel_q": sh("nvpmodel -q 2>/dev/null") or sh("sudo -n nvpmodel -q 2>/dev/null"),
          "jetson_clocks": sh("sudo -n jetson_clocks --show 2>/dev/null"), "free_mb": sh("free -m"),
          "torch": torch_info, "python": sys.version.split()[0]}
    for pkg in ("transformers", "bfcl-eval", "bitsandbytes", "accelerate", "huggingface_hub", "fastapi", "uvicorn"):
        try: hw[pkg.replace("-", "_")] = md.version(pkg)
        except Exception: hw[pkg.replace("-", "_")] = None
    (e / f"hardware_{ts}.json").write_text(json.dumps(hw, indent=2))
    freeze = sh(f"{PY} -m pip freeze", 120)
    (e / f"pip_freeze_{ts}.txt").write_text(freeze)
    first = sorted(e.glob("pip_freeze_*.txt"))[0]
    if first.read_text() != freeze:
        log(f"WARNING: Python environment differs from the first recorded one ({first.name}); "
            "results from different environments should not be mixed")




def check_bfcl_flags():
    env = dict(os.environ, COLUMNS="200", TERM="dumb", NO_COLOR="1")
    g = subprocess.run([PY, SELF, "--bfcl", "generate", "--help"], capture_output=True, text=True, env=env).stdout
    e = subprocess.run([PY, SELF, "--bfcl", "evaluate", "--help"], capture_output=True, text=True, env=env).stdout
    missing = [f for f, txt in (("generate --run-ids", g), ("evaluate --partial-eval", e)) if f.split()[1] not in txt]
    if missing:
        fail("this bfcl-eval version lacks " + ", ".join(missing) + " (needed for S300/S600 subsets)")




def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", nargs="+", default=None, help=f"subset of {ALL_EXPS}")
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--reps", type=int, default=3, help="total repeats for E2/E3 (rep 1 = E2)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--llamacpp-dir", type=Path, default=None)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--port", type=int, default=8123)
    ap.add_argument("--llama-port", type=int, default=8133)
    ap.add_argument("--keep-models", action="store_true")
    ap.add_argument("--resume-partial", action="store_true", help="continue interrupted runs (cost data then flagged)")
    ap.add_argument("--allow-any-mode", action="store_true", help="run non-E9 experiments outside a 30W mode")
    ap.add_argument("--room-temp", type=float, default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.report_only:
        report(); return


    exps = a.exp or list(DEFAULT_EXPS)
    bad = set(exps) - set(ALL_EXPS)
    if bad: fail(f"unknown experiment(s) {sorted(bad)}; choose from {ALL_EXPS}")
    if a.models and set(a.models) - set(BYNAME): fail(f"unknown model(s) {sorted(set(a.models) - set(BYNAME))}")
    mode = power_mode()
    plan = {S(n, "SMOKE"): {"SMOKE"} for n in CORE7} if a.smoke else build_plan(exps, a.reps)
    if a.models:
        plan = {s: e for s, e in plan.items() if s.model in a.models}
    if a.llamacpp_dir is None:
        dropped = [s for s in plan if s.backend == "llamacpp"]
        if dropped: log(f"no --llamacpp-dir: skipping {len(dropped)} llama.cpp runs (E7)")
        plan = {s: e for s, e in plan.items() if s.backend != "llamacpp"}
    else:
        a.llamacpp_dir = a.llamacpp_dir.expanduser().resolve()
        for need in (a.llamacpp_dir / "convert_hf_to_gguf.py", a.llamacpp_dir / "build/bin/llama-server",
                     a.llamacpp_dir / "build/bin/llama-quantize"):
            if not need.exists(): fail(f"missing {need} (build llama.cpp with -DGGML_CUDA=ON)")
    if "30W" not in mode and not a.allow_any_mode and not a.smoke:
        kept = {s: e for s, e in plan.items() if "E9" in e}
        if len(kept) < len(plan):
            log(f"power mode {mode}: only E9 runs allowed outside 30W -> {len(plan) - len(kept)} runs skipped")
        plan = kept


    order = {m["name"]: i for i, m in enumerate(MODELS)}
    specs = sorted(plan, key=lambda s: (order[s.model], s.backend, s.workload != "FULL", s.tag(), s.rep))
    log(f"power mode: {mode} | {len(specs)} runs planned | experiments: {' '.join(sorted({e for v in plan.values() for e in v}))}")
    for s in specs:
        st = "done" if (run_path(s, mode) / "DONE").exists() else "todo"
        print(f"   [{st}] {s.model:<16} {s.tag():<40} rep{s.rep}  <- {' '.join(sorted(plan[s]))}")
    if a.dry_run or not specs:
        return


    sh(f'pkill -f "{SELF} --serve"; pkill -f "{SELF} --proxy"; pkill -x llama-server'); time.sleep(2)
    code = ("import sys, torch\nok = torch.cuda.is_available()\n"
            "print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0) if ok else 'NO-CUDA')\n"
            "sys.exit(0 if ok else 1)")
    r = subprocess.run([PY, "-c", code], capture_output=True, text=True)
    torch_info = ((r.stdout or r.stderr).strip().splitlines() or ["?"])[-1]
    if r.returncode != 0:
        fail("PyTorch with CUDA is not available (install the JetPack-matched wheel): " + torch_info)
    log("torch/CUDA: " + torch_info)
    r = subprocess.run([PY, SELF, "--bfcl", "check-registry"], capture_output=True, text=True)
    print(r.stdout + r.stderr, end="", flush=True)
    if r.returncode != 0:
        fail("bfcl-eval import/registration check failed")
    if any(s.workload != "FULL" for s in specs):
        check_bfcl_flags()
    if not drop_caches():
        log("WARNING: no passwordless sudo -> page cache not dropped, load times are warm loads")
    record_env(mode, torch_info)
    W = workloads()
    (OUT / f"plan_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(json.dumps(
        [dict(dataclasses.asdict(s), experiments=sorted(plan[s]), mode=mode) for s in specs], indent=1))


    failed = []
    for name in sorted({s.model for s in specs}, key=order.get):
        m = BYNAME[name]
        todo = [s for s in specs if s.model == name and not (run_path(s, mode) / "DONE").exists()]
        print("\n" + "=" * 90, flush=True)
        log(f"{name}: {len(todo)} run(s) to do")
        print("=" * 90, flush=True)
        if not todo:
            if not a.keep_models and (ROOT / m["dir"]).exists():
                delete_model(m)
            continue
        model_failed = False
        try:
            download_one(m)
            precs = {s.precision for s in todo if s.backend == "llamacpp"}
            if precs:
                prepare_gguf(m, precs, a.llamacpp_dir)
        except Exception as e:
            log(f"{name}: preparation FAILED: {e}")
            failed.append(name); continue
        for s in todo:
            try:
                execute(s, m, a, mode, W)
            except Exception as e:
                log(f"{name} [{s.tag()} rep{s.rep}] FAILED: {e}")
                failed.append(f"{name}:{s.tag()}:rep{s.rep}"); model_failed = True
            try:
                report(show=False)
            except Exception as e:
                log(f"partial report failed: {e}")
        if model_failed:
            log(f"{name}: weights kept because a run failed (re-run the same command to retry)")
        elif not a.keep_models:
            delete_model(m)


    report()
    if failed:
        print("\nFAILED: " + ", ".join(failed))
    log("ALL DONE")




if __name__ == "__main__":
    if sys.argv[1:2] == ["--serve"]:
        serve(sys.argv[2:])
    elif sys.argv[1:2] == ["--proxy"]:
        proxy(sys.argv[2:])
    elif sys.argv[1:2] == ["--bfcl"]:
        bfcl_cli(sys.argv[2:])
    else:
        main()
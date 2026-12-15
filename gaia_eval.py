#!/usr/bin/env python3
"""
gaia_eval.py -- GAIA (2023 validation, 165 tasks) with the seven BFCL models on one Jetson AGX Orin.


Same strategy as final_bfcl.py, one model at a time:
    download (the SAME pinned revision as BFCL) -> load once in-process (transformers, BF16)
    -> run every planned strategy of that model through a LangGraph agent -> DELETE weights -> next model.
Every model call (agent turn or S2 summary) is timed in-process (prefill / decode / tokens) and tegrastats
logs power at 100 ms for the whole run, so latency and energy are measured exactly as in BFCL.
All outputs go to ./gaia_results/ (dataset copy, task tags, raw runs, summaries, report).


Sandbox: calculator + read_file (the task's own attachment) + final_answer. No web. 6 agent turns per task.
Strategies:  baseline  full history
             S1        keep the last 2 steps in full, older tool results clipped
             S2        from turn 3: running summary (extra model call, logged as s2_summary) + last step in full
             S3        baseline + observation-focused prompt                          (optional, --extra)
             S123      S2 + S3 + clipping inside the kept step                        (optional, --extra)


Usage (run inside tmux/screen, from the folder that holds final_bfcl.py):
  python gaia_eval.py --check-only                 preflight: mode, disk, dataset, packages, pinned revisions
  python gaia_eval.py --smoke                      5 tasks, Qwen3-1.7B, baseline/S1/S2 (check by hand)
  python gaia_eval.py --pilot                      10 fixed tasks x 7 models, baseline -> time budget
  python gaia_eval.py                              main: 7 models x {baseline,S1,S2} + Qwen3-1.7B thinking baseline
  python gaia_eval.py --extra                      add S3 and S123 for all models
  python gaia_eval.py --repeat                     Qwen3-1.7B baseline on 30 tasks, rep 2 (run-to-run variation)
  python gaia_eval.py --models Qwen3-4B --strategies baseline S1
  python gaia_eval.py --report-only                rebuild summaries/report from disk
Re-running a command resumes: finished runs (DONE) are skipped, unfinished runs continue after the last
finished task. --fresh deletes an unfinished run and starts it again.
"""
import argparse, ast, dataclasses, importlib.metadata as md, json, math, operator, os, random, re, shutil, signal, \
    string, subprocess, sys, threading, time, zipfile
from pathlib import Path
from typing import TypedDict


os.environ.setdefault("LANGSMITH_TRACING", "false")
os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "gaia_results"
DATA = OUT / "data" / "gaia"
MODELS_DIR = ROOT / "models"
BFCL_SHAS = ROOT / "final_bfcl_results" / "env" / "model_shas.json"
BFCL_RUNS = ROOT / "final_bfcl_results" / "summary" / "runs.csv"
PY = sys.executable
GB = 2 ** 30


MAX_TURNS = 6
MAX_NEW = 512                 # per agent turn (thinking off); a tool call or answer needs < 200 tokens
MAX_NEW_THINK = 4096          # per agent turn, Qwen3 thinking on
MAX_NEW_SUMMARY = 150
CTX_CAP = 32768               # upper bound on the prompt window used (memory safety); 2,048 for the 1.1B models
PAGE = 4000                   # read_file page size, characters
S1_KEEP = 2                   # S1: last k steps kept in full
S2_FROM = 3                   # S2: summary from this turn on
S123_CLIP = 1000              # S123: tool results in the kept step clipped to this many characters
PILOT_N = 10
SMOKE_N = 5
REPEAT_N = 30
TASK_SEED = 20261207
IDLE_S = 10
WARMUP = 3
MODULE_RAILS = ("VDD_GPU_SOC", "VDD_CPU_CV", "VIN_SYS_5V0")        # same 3-rail sum as BFCL
PATTERNS = ["*.json", "*.safetensors", "*.model", "*.txt", "*.py", "*.jinja", "tokenizer*"]
STRATEGIES = ["baseline", "S1", "S2"]
EXTRA_STRATEGIES = ["S3", "S123"]


MODELS = [   # same order, repos, folders and families as final_bfcl.py
    dict(name="Qwen3-1.7B", hf="Qwen/Qwen3-1.7B", dir="models/qwen3-1.7b", family="qwen3"),
    dict(name="Qwen3-4B", hf="Qwen/Qwen3-4B", dir="models/qwen3-4b", family="qwen3"),
    dict(name="xLAM-2-3b-fc-r", hf="Salesforce/xLAM-2-3b-fc-r", dir="models/xlam-2-3b-fc-r", family="xlam"),
    dict(name="xLAM-2-1b-fc-r", hf="Salesforce/xLAM-2-1b-fc-r", dir="models/xlam-2-1b-fc-r", family="xlam"),
    dict(name="Qwen3-0.6B", hf="Qwen/Qwen3-0.6B", dir="models/qwen3-0.6b", family="qwen3"),
    dict(name="TinyAgent-1.1B", hf="squeeze-ai-lab/TinyAgent-1.1B", dir="models/tinyagent-1.1b", family="tinyagent",
         tok_repo="TinyLlama/TinyLlama-1.1B-Chat-v1.0"),
    dict(name="TinyLlama-1.1B", hf="TinyLlama/TinyLlama-1.1B-Chat-v1.0", dir="models/tinyllama-1.1b", family="generic"),
]
BYNAME = {m["name"]: m for m in MODELS}


SYSTEM_PROMPT = (
    "You are a careful assistant that solves a question step by step using tools.\n"
    "Tools: calculator (arithmetic), read_file (the file attached to the question, if any), "
    "final_answer (submit your answer; this ends the task).\n"
    "Rules:\n"
    "- Call one tool at a time and wait for its result.\n"
    "- There is no internet access. Use only the question, the attached file and your own knowledge.\n"
    "- When you know the answer, call final_answer. The answer must be as short as possible: a number "
    "(no units, no thousands separators, unless asked), a few words, or a comma-separated list.\n"
    f"- You have at most {MAX_TURNS} turns."
)
S3_RULE = ("- After every tool result, first check it against what you expected. If it shows an error or "
           "contradicts your plan, change your approach instead of repeating the same call.")
S3_PREFIX = "Check this result against what you expected before acting again.\n"
FORMAT_REMINDER = ("Error: your last message was not a valid tool call. Call exactly one tool in the required "
                   "format, or call final_answer with your answer.")
SUMMARY_INSTRUCTION = ("Summarize the steps so far in at most 5 short lines: tools called, key numbers or facts "
                       "found, what is still missing. Do not answer the question.")




# ============================== small helpers ==============================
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




def free_gb():
    return shutil.disk_usage(ROOT).free / GB




def disk_bytes(d):
    return sum(f.stat().st_size for f in Path(d).rglob("*") if f.is_file() and ".cache" not in f.parts)




def power_mode():
    out = sh("nvpmodel -q 2>/dev/null") or sh("sudo -n nvpmodel -q 2>/dev/null")
    m = re.search(r"NV Power Mode:\s*(\S+)", out)
    return m.group(1) if m else "UNKNOWN_MODE"




def drop_caches():
    subprocess.run("sync; echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null 2>&1", shell=True)




def jdump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, default=str))




def append_jsonl(path, obj):
    with open(path, "a") as f:
        f.write(json.dumps(obj, default=str) + "\n")




def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    out = []
    for l in path.read_text(errors="ignore").splitlines():
        try:
            out.append(json.loads(l))
        except Exception:
            pass                                      # a hard power-off can leave a half-written last line
    return out




class Tegra:
    """tegrastats at 100 ms, every line prefixed with host time.time() (same as final_bfcl.py)."""


    def __init__(self, path):
        self.path, self.proc, self.ok, self.f = Path(path), None, False, None


    def _pump(self, p, f):
        try:
            for line in p.stdout:
                f.write(f"{time.time():.3f} {line}")
                self.ok = True
        except Exception:
            pass


    def start(self):
        if not shutil.which("tegrastats"):
            log("WARNING: tegrastats not found -> no power data")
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
        log("WARNING: tegrastats produced no output -> no power data")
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




# ============================== dataset ==============================
def download_gaia():
    from huggingface_hub import snapshot_download, HfApi
    DATA.mkdir(parents=True, exist_ok=True)
    meta = DATA / "dataset_commit.json"
    if meta.exists() and any((DATA / "2023" / "validation").glob("metadata*")):
        return json.loads(meta.read_text())["sha"]
    try:
        sha = HfApi().dataset_info("gaia-benchmark/GAIA").sha
    except Exception as e:
        fail(f"cannot reach gaia-benchmark/GAIA ({e}). Accept the dataset terms on huggingface.co with your "
             "account, then run: huggingface-cli login")
    log(f"downloading GAIA 2023 validation @ {sha[:12]} -> {DATA}")
    snapshot_download(repo_id="gaia-benchmark/GAIA", repo_type="dataset", revision=sha,
                      allow_patterns=["2023/validation/*"], local_dir=str(DATA))
    jdump(meta, dict(repo="gaia-benchmark/GAIA", sha=sha, downloaded=time.strftime("%Y-%m-%d %H:%M:%S")))
    return sha




def load_tasks():
    vdir = DATA / "2023" / "validation"
    rows = []
    if (vdir / "metadata.jsonl").exists():
        rows = read_jsonl(vdir / "metadata.jsonl")
    elif (vdir / "metadata.parquet").exists():
        import pandas as pd
        rows = pd.read_parquet(vdir / "metadata.parquet").to_dict("records")
    if not rows:
        fail(f"no GAIA metadata in {vdir}")
    tasks = []
    for r in rows:
        am = r.get("Annotator Metadata") or {}
        if isinstance(am, str):
            try: am = json.loads(am)
            except Exception: am = {}
        fn = (r.get("file_name") or "").strip()
        tasks.append(dict(task_id=r["task_id"], question=r["Question"], level=int(r["Level"]),
                          answer=str(r["Final answer"]), file_name=fn,
                          file_path=str(vdir / fn) if fn else "", tools_meta=str(am.get("Tools") or ""),
                          steps_meta=str(am.get("Number of steps") or "")))
    tasks.sort(key=lambda t: t["task_id"])
    return tasks




READABLE = {".pdf", ".xlsx", ".xls", ".csv", ".docx", ".pptx", ".txt", ".py", ".json", ".jsonld", ".xml", ".md",
            ".html", ".zip", ".pdb", ".tsv"}
WEB_WORDS = ("web", "browser", "search", "google", "internet", "wikipedia", "url", "website", "online")
MEDIA_WORDS = ("image", "video", "audio", "speech", "ocr", "vision", "recogni", "youtube", "photo", "picture",
               "listen", "watch", "color")




def tag_tasks(tasks):
    """needs_web / needs_media from the annotator's Tools field; offline_solvable = neither, readable file."""
    rows = []
    for t in tasks:
        tools = t["tools_meta"].lower()
        ext = Path(t["file_name"]).suffix.lower() if t["file_name"] else ""
        needs_web = any(w in tools for w in WEB_WORDS)
        needs_media = any(w in tools for w in MEDIA_WORDS) or ext in {".png", ".jpg", ".jpeg", ".mp3", ".wav",
                                                                      ".m4a", ".mp4", ".mov", ".gif"}
        file_ok = (not ext) or ext in READABLE
        rows.append(dict(task_id=t["task_id"], level=t["level"], has_file=bool(ext), file_type=ext.lstrip("."),
                         needs_web=needs_web, needs_media=needs_media,
                         offline_solvable=(not needs_web) and (not needs_media) and file_ok))
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tasks.csv", index=False)
    return {r["task_id"]: r for r in rows}




def pick_tasks(tasks, n, seed=TASK_SEED):
    """Fixed, level-stratified sample; about half with an attachment."""
    rng = random.Random(seed)
    by_level = {}
    for t in tasks:
        by_level.setdefault(t["level"], []).append(t)
    total = len(tasks)
    quota = {lv: max(1, round(n * len(v) / total)) for lv, v in by_level.items()}
    while sum(quota.values()) > n:
        quota[max(quota, key=quota.get)] -= 1
    while sum(quota.values()) < n:
        quota[min(quota, key=quota.get)] += 1
    out = []
    for lv in sorted(by_level):
        pool = by_level[lv][:]
        rng.shuffle(pool)
        with_f = [t for t in pool if t["file_name"]]
        no_f = [t for t in pool if not t["file_name"]]
        k = quota[lv]
        chosen = with_f[:k // 2] + no_f[:k - k // 2]
        chosen += [t for t in pool if t not in chosen][:k - len(chosen)]
        out += chosen
    return sorted(out, key=lambda t: t["task_id"])




# ============================== official GAIA scorer (question_scorer, verbatim logic) ==============================
def normalize_number_str(number_str):
    for char in ["$", "%", ","]:
        number_str = number_str.replace(char, "")
    try:
        return float(number_str)
    except ValueError:
        return float("inf")




def split_string(s, char_list=(",", ";")):
    return re.split(f"[{''.join(char_list)}]", s)




def normalize_str(input_str, remove_punct=True):
    no_spaces = re.sub(r"\s", "", input_str)
    if remove_punct:
        return no_spaces.lower().translate(str.maketrans("", "", string.punctuation))
    return no_spaces.lower()




def is_float(x):
    try:
        float(x)
        return True
    except ValueError:
        return False




def question_scorer(model_answer, ground_truth):
    if model_answer is None:
        model_answer = "None"
    model_answer = str(model_answer)
    if is_float(ground_truth):
        return normalize_number_str(model_answer) == float(ground_truth)
    if any(c in ground_truth for c in [",", ";"]):
        gt, ma = split_string(ground_truth), split_string(model_answer)
        if len(gt) != len(ma):
            return False
        comp = []
        for m_, g_ in zip(ma, gt):
            if is_float(g_):
                comp.append(normalize_number_str(m_) == float(g_))
            else:
                comp.append(normalize_str(m_, False) == normalize_str(g_, False))
        return all(comp)
    return normalize_str(model_answer) == normalize_str(ground_truth)




# ============================== tools (LangChain @tool -> JSON schemas) ==============================
_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}
_UN = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {k: getattr(math, k) for k in ("sqrt", "log", "log10", "log2", "exp", "sin", "cos", "tan", "asin", "acos",
                                        "atan", "floor", "ceil", "factorial", "fabs", "radians", "degrees")}
_FUNCS.update(abs=abs, round=round, min=min, max=max, sum=sum)
_CONST = {"pi": math.pi, "e": math.e}




def safe_eval(expr):
    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _BIN:
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and abs(b) > 1000:
                raise ValueError("exponent too large")
            return _BIN[type(n.op)](a, b)
        if isinstance(n, ast.UnaryOp) and type(n.op) in _UN:
            return _UN[type(n.op)](ev(n.operand))
        if isinstance(n, ast.Name) and n.id in _CONST:
            return _CONST[n.id]
        if isinstance(n, (ast.List, ast.Tuple)):
            return [ev(x) for x in n.elts]
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _FUNCS and not n.keywords:
            return _FUNCS[n.func.id](*[ev(a) for a in n.args])
        raise ValueError(f"unsupported expression element: {type(n).__name__}")
    expr = str(expr).replace("^", "**").replace("×", "*").replace("÷", "/").strip()
    v = ev(ast.parse(expr, mode="eval"))
    if isinstance(v, float) and v.is_integer() and abs(v) < 1e15:
        v = int(v)
    return v




def extract_text(path):
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".pdf":
        from pypdf import PdfReader
        r = PdfReader(str(p))
        return "\n".join(f"[page {i + 1}]\n{pg.extract_text() or ''}" for i, pg in enumerate(r.pages))
    if ext in (".xlsx", ".xls"):
        import pandas as pd
        sheets = pd.read_excel(p, sheet_name=None, header=None)
        return "\n".join(f"[sheet {n}]\n{df.to_csv(index=False, header=False)}" for n, df in sheets.items())
    if ext == ".docx":
        import docx
        d = docx.Document(str(p))
        parts = [para.text for para in d.paragraphs]
        for ti, tb in enumerate(d.tables):
            parts.append(f"[table {ti + 1}]")
            parts += [",".join(c.text for c in row.cells) for row in tb.rows]
        return "\n".join(parts)
    if ext == ".pptx":
        from pptx import Presentation
        out = []
        for i, s in enumerate(Presentation(str(p)).slides):
            out.append(f"[slide {i + 1}]")
            out += [sh_.text_frame.text for sh_ in s.shapes if getattr(sh_, "has_text_frame", False)]
        return "\n".join(out)
    if ext == ".zip":
        with zipfile.ZipFile(p) as z:
            out = ["[zip contents]"] + [f"{i.filename} ({i.file_size} bytes)" for i in z.infolist()]
            for i in z.infolist():
                if Path(i.filename).suffix.lower() in {".txt", ".csv", ".json", ".py", ".md", ".xml"}:
                    out += [f"[{i.filename}]", z.read(i).decode("utf-8", "replace")]
            return "\n".join(out)
    if ext in READABLE:
        return p.read_text(errors="replace")
    raise ValueError(f"unsupported file type ({ext or 'none'})")




def make_tools():
    """LangChain tools: the same three for every model; schemas come from signatures and docstrings."""
    from langchain_core.tools import tool
    from langchain_core.utils.function_calling import convert_to_openai_tool


    @tool(parse_docstring=True)
    def calculator(expression: str) -> str:
        """Evaluate an arithmetic expression and return the result. Supports + - * / // % ** and parentheses,
        and the functions sqrt, log, log10, log2, exp, sin, cos, tan, floor, ceil, round, abs, min, max, sum,
        factorial, and the constants pi and e. Example: '(3.5 + 2) * sqrt(16)'.


        Args:
            expression: the arithmetic expression to evaluate.
        """
        return str(safe_eval(expression))


    @tool(parse_docstring=True)
    def read_file(path: str, start: int = 0) -> str:
        """Read the text of the file attached to the question (PDF, Excel, CSV, Word, PowerPoint, text, JSON,
        ZIP). Returns at most 4000 characters starting at character 'start'; call again with a larger 'start'
        to read further.


        Args:
            path: the name of the attached file, as given in the question.
            start: the character offset to start reading from (default 0).
        """
        raise RuntimeError("bound per task")          # replaced by Sandbox.read_file


    @tool(parse_docstring=True)
    def final_answer(answer: str) -> str:
        """Submit the final answer to the question. This ends the task. The answer must be as short as
        possible: a number, a few words, or a comma-separated list.


        Args:
            answer: the final answer.
        """
        return answer


    tools = [calculator, read_file, final_answer]
    schemas = [convert_to_openai_tool(t) for t in tools]
    return tools, schemas




class Sandbox:
    """Executes tool calls for one task; read_file only opens that task's attachment."""


    def __init__(self, task):
        self.task = task
        self._cache = None


    def read_file(self, path="", start=0):
        if not self.task["file_name"]:
            raise ValueError("this question has no attached file")
        want = Path(str(path)).name
        if want and want != self.task["file_name"]:
            raise ValueError(f"only the attached file '{self.task['file_name']}' can be read")
        if self._cache is None:
            self._cache = extract_text(self.task["file_path"])
        try:
            start = max(0, int(start or 0))
        except Exception:
            start = 0
        txt = self._cache[start:start + PAGE]
        rest = len(self._cache) - (start + len(txt))
        if not txt:
            return f"[no text at offset {start}; file has {len(self._cache)} characters]"
        return txt + (f"\n[truncated: {rest} more characters; call read_file with start={start + PAGE}]" if rest > 0 else "")


    def run(self, name, args):
        t0 = time.time()
        status = "ok"
        try:
            if not isinstance(args, dict):
                args = {"_": args}
            if name == "calculator":
                expr = args.get("expression", next(iter(args.values()), ""))
                out = str(safe_eval(expr))
            elif name == "read_file":
                out = self.read_file(args.get("path", args.get("file", "")), args.get("start", 0))
            else:
                raise ValueError(f"unknown tool '{name}'; available tools: calculator, read_file, final_answer")
        except Exception as e:
            out, status = f"Error: {e}", "error"
        return out, status, time.time() - t0




# ============================== in-process timed model ==============================
class LocalModel:
    """One loaded model; every call goes through generate() and is timed like the BFCL server."""


    def __init__(self, m, model_dir, think=False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.m, self.family, self.think = m, m["family"], think
        self.torch = torch
        t0 = time.time()
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16,
                                                          low_cpu_mem_usage=True, device_map={"": 0}).eval()
        self.load_s = time.time() - t0
        native = int(getattr(self.model.config, "max_position_embeddings", 0) or 2048)
        self.ctx = min(CTX_CAP, native)
        self.weights_mb = torch.cuda.memory_allocated() / 2 ** 20
        eos = set()
        for src in (self.tok.eos_token_id, self.model.generation_config.eos_token_id, self.model.config.eos_token_id):
            if src is not None:
                eos.update(src if isinstance(src, (list, tuple)) else [src])
        self.eos = sorted(eos)
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else (self.eos[0] if self.eos else 0)
        self.stop_ok = True
        self.fallback_render = False


    def _add_bos(self, prompt):
        bos = self.tok.bos_token
        return bool(bos) and not prompt.startswith(bos)          # chat templates that already emit BOS keep one


    def n_tokens(self, prompt):
        return len(self.tok(prompt, add_special_tokens=self._add_bos(prompt))["input_ids"])


    def generate(self, prompt, max_new, stop=None):
        """-> dict(text, n_in, n_out, t_start, t_first, t_end, finish). No sampling (greedy)."""
        torch = self.torch
        from transformers.generation.streamers import BaseStreamer


        class FirstToken(BaseStreamer):          # 1st put() = prompt ids, 2nd put() = first generated token
            def __init__(self):
                self.calls, self.t = 0, None


            def put(self, value):
                self.calls += 1
                if self.calls == 2:
                    torch.cuda.synchronize(); self.t = time.time()


            def end(self):
                pass


        enc = self.tok(prompt, return_tensors="pt", add_special_tokens=self._add_bos(prompt))
        n_in = enc["input_ids"].shape[1]
        room = self.ctx - n_in
        if room <= 8:
            t = time.time()
            return dict(text="", n_in=n_in, n_out=0, t_start=t, t_first=t, t_end=t, finish="ctx_overflow")
        gk = dict(max_new_tokens=min(max_new, room), do_sample=False, temperature=None, top_p=None, top_k=None,
                  eos_token_id=self.eos or None, pad_token_id=self.pad)
        if stop and self.stop_ok:
            gk.update(stop_strings=stop, tokenizer=self.tok)
        st = FirstToken()
        torch.cuda.synchronize(); t0 = time.time()
        with torch.no_grad():
            try:
                out = self.model.generate(input_ids=enc["input_ids"].to("cuda"),
                                          attention_mask=enc["attention_mask"].to("cuda"), streamer=st, **gk)
            except (TypeError, ValueError) as e:
                if "stop_strings" not in gk:
                    raise
                log(f"WARNING: stop_strings unsupported ({e}); stop strings only truncate the text")
                self.stop_ok = False
                gk.pop("stop_strings"); gk.pop("tokenizer")
                st = FirstToken()
                torch.cuda.synchronize(); t0 = time.time()
                out = self.model.generate(input_ids=enc["input_ids"].to("cuda"),
                                          attention_mask=enc["attention_mask"].to("cuda"), streamer=st, **gk)
        torch.cuda.synchronize(); t1 = time.time()
        new = out[0, n_in:].tolist()
        finish, body = "length", new
        if new and new[-1] in self.eos:
            finish, body = "stop", new[:-1]
        text = self.tok.decode(body, skip_special_tokens=False)
        for s in (stop or []):
            i = text.find(s)
            if i != -1:
                text, finish = text[:i], "stop"
        for s in (self.tok.eos_token, "<|im_end|>", "<|endoftext|>", "</s>"):
            if s:
                text = text.replace(s, "")
        return dict(text=text, n_in=n_in, n_out=len(new), t_start=t0, t_first=st.t or t1, t_end=t1, finish=finish)


    def warmup(self):
        for _ in range(WARMUP):
            self.generate(self.chat([{"role": "user", "content": "Say hello."}], tools=None), 8)
        self.torch.cuda.synchronize()
        self.torch.cuda.reset_peak_memory_stats()


    def chat(self, messages, tools):
        kw = dict(add_generation_prompt=True, tokenize=False)
        if self.family == "qwen3":
            kw["enable_thinking"] = self.think
        if tools is not None:
            kw["tools"] = tools
        return self.tok.apply_chat_template(messages, **kw)




# ============================== per-family rendering and parsing ==============================
# canonical step: {"text": raw model output, "calls": [{"name","arguments"}], "results": [str], "kind": "calls"|"bad"}
def _json_candidates(text):
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S)
    yield text
    for opener, closer in (("[", "]"), ("{", "}")):
        i = text.find(opener)
        j = text.rfind(closer)
        if i != -1 and j > i:
            yield text[i:j + 1]




def _as_call(d):
    if not isinstance(d, dict):
        return None
    name = d.get("name") or d.get("tool") or d.get("function")
    if isinstance(name, dict):
        d, name = name, name.get("name")
    args = d.get("arguments", d.get("parameters", d.get("args", {})))
    if isinstance(args, str):
        try: args = json.loads(args)
        except Exception: args = {"_": args}
    if not isinstance(name, str) or not name:
        return None
    return dict(name=name, arguments=args if isinstance(args, dict) else {"_": args})




def strip_think(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    return re.sub(r"^.*?</think>", "", text, flags=re.S).strip()




def answer_from_text(text):
    t = text.strip()
    m = re.search(r"FINAL ANSWER\s*[:：]\s*(.+)", t, flags=re.I | re.S)
    if m:
        t = m.group(1).strip()
    return t.splitlines()[0].strip() if t else ""




def parse_output(family, text):
    """-> ("calls", [calls]) | ("answer", str) | ("bad", None)."""
    if family == "qwen3":
        body = strip_think(text)
        blocks = re.findall(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", body, flags=re.S)
        if blocks:
            calls = []
            for b in blocks:
                for cand in _json_candidates(b):
                    try:
                        c = _as_call(json.loads(cand)); break
                    except Exception:
                        c = None
                if c:
                    calls.append(c)
            return ("calls", calls) if calls else ("bad", None)
        return ("answer", answer_from_text(body)) if body.strip() else ("bad", None)
    if family in ("xlam", "generic"):
        body = text.strip()
        for cand in _json_candidates(body):
            try:
                obj = json.loads(cand)
            except Exception:
                continue
            objs = obj if isinstance(obj, list) else [obj]
            calls = [c for c in (_as_call(o) for o in objs) if c]
            if calls:
                return "calls", calls
        if body.startswith(("[", "{")) or '"name"' in body or '"tool"' in body:
            return "bad", None
        return ("answer", answer_from_text(body)) if body else ("bad", None)
    raise ValueError(family)




def tool_schemas_for(family, schemas):
    if family == "qwen3":
        return schemas                                  # OpenAI format {"type":"function","function":{...}}
    return [s["function"] for s in schemas]             # xLAM / generic: {"name","description","parameters"}




def generic_system(schemas, extra_rule=""):
    tools = json.dumps([s["function"] for s in schemas], indent=1)
    return (SYSTEM_PROMPT + (("\n" + extra_rule) if extra_rule else "") +
            "\n\nAvailable tools (JSON schema):\n" + tools +
            '\n\nTo call a tool, reply with ONLY one JSON object and nothing else, for example:\n'
            '{"tool": "calculator", "arguments": {"expression": "2 + 2"}}\n'
            'To finish, call final_answer: {"tool": "final_answer", "arguments": {"answer": "42"}}')




def question_text(task):
    q = task["question"]
    if task["file_name"]:
        q += f"\n\nAttached file: {task['file_name']} (read it with read_file)."
    return q




def render(lm, schemas, task, view, strategy):
    """Canonical view -> prompt string in the model's own format."""
    fam = lm.family
    extra = S3_RULE if strategy in ("S3", "S123") else ""
    summary, steps = view["summary"], view["steps"]


    def result_text(r):
        return (S3_PREFIX + r) if extra else r


    if fam == "tinyagent":
        return render_tinyagent(task, summary, steps, result_text, extra)
    if fam == "generic":
        msgs = [{"role": "system", "content": generic_system(schemas, extra)},
                {"role": "user", "content": question_text(task)}]
        if summary:
            msgs.append({"role": "user", "content": "Summary of earlier steps:\n" + summary})
        for s in steps:
            msgs.append({"role": "assistant", "content": s["text"].strip()})
            msgs.append({"role": "user", "content": "Tool result:\n" + "\n".join(result_text(r) for r in s["results"])})
        return lm.chat(msgs, tools=None)
    # native: qwen3, xlam
    sysmsg = SYSTEM_PROMPT + (("\n" + extra) if extra else "")
    msgs = [{"role": "system", "content": sysmsg}, {"role": "user", "content": question_text(task)}]
    if summary:
        msgs.append({"role": "user", "content": "Summary of earlier steps:\n" + summary})
    for s in steps:
        if s["kind"] == "calls" and not lm.fallback_render:
            msgs.append({"role": "assistant", "content": "",
                         "tool_calls": [{"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                                        for c in s["calls"]]})
            for c, r in zip(s["calls"], s["results"]):
                msgs.append({"role": "tool", "name": c["name"], "content": result_text(r)})
        else:
            msgs.append({"role": "assistant", "content": strip_think(s["text"]).strip() or "(no output)"})
            msgs.append({"role": "user", "content": "Tool result:\n" + "\n".join(result_text(r) for r in s["results"])})
    try:
        return lm.chat(msgs, tools=tool_schemas_for(fam, schemas))
    except Exception as e:
        if lm.fallback_render:
            raise
        log(f"WARNING: {lm.m['name']} chat template rejected tool messages ({e}); using plain-text history")
        lm.fallback_render = True
        return render(lm, schemas, task, view, strategy)




# ---- TinyAgent: its own LLMCompiler planner prompt (no in-context examples, the best BFCL variant) ----
TA_END_OF_PLAN = "<END_OF_PLAN>"
TA_ACTION = r"\s*\n*(\d+)\. (\w+)(\s*#\w+\n)?"
TA_TOOLS = (
    "1. calculator(expression: str) -> str\n"
    " - Evaluates an arithmetic expression (+ - * / ** sqrt log exp round ...) and returns the result.\n\n"
    "2. read_file(path: str, start: int) -> str\n"
    " - Reads the text of the file attached to the question, 4000 characters from offset start.\n\n"
    "3. final_answer(answer: str) -> str\n"
    " - Submits the final answer (as short as possible: a number, a few words or a comma-separated list) "
    "and ends the task.\n\n"
    "4. join():\n"
    " - Collects and combines results from prior actions.\n"
    " - join should always be the last action in the plan.\n\n")




def render_tinyagent(task, summary, steps, result_text, extra):
    p = ("Given a user query, create a plan to solve it with the utmost parallelizability. "
         "Each plan should comprise an action from the following 4 types:\n" + TA_TOOLS +
         "Guidelines:\n"
         " - Each action MUST have a unique ID, which is strictly increasing.\n"
         " - Inputs for actions can either be constants or outputs from preceding actions. In the latter case, "
         "use the format $id to denote the ID of the previous action whose output will be the input.\n"
         f" - Always call join as the last action in the plan. Say '{TA_END_OF_PLAN}' after you call join\n"
         " - Only use the provided action types. Never introduce new actions.\n"
         " - You need to start your plan with the '1.' call\n"
         " - Do not use named arguments in your tool calls.\n"
         " - When you know the answer, call final_answer.\n"
         " - There is no internet access.\n" + ((" " + extra + "\n") if extra else "") + "\n\n")
    p += f"Question: {question_text(task)}\n"
    if summary:
        p += f"Summary of earlier steps: {summary}\n"
    for s in steps:
        p += s["text"].strip() + "\n"
        p += "Observation:\n" + "\n".join(f"${i + 1}: {result_text(r)}" for i, r in enumerate(s["results"])) + "\n"
    if steps or summary:
        p += "Continue with a new plan that uses these results. If you know the answer, call final_answer.\n"
    return p




def ta_parse(text):
    calls, n = [], 0
    for _idx, name, args, _ in re.findall(TA_ACTION, text + "\n"):
        n += 1
        if name == "join":
            break
        try:
            node = ast.parse(f"f({args})", mode="eval").body
            pos = [ast.literal_eval(x) for x in node.args]
            kw = {k.arg: ast.literal_eval(k.value) for k in node.keywords}
        except Exception:
            pos, kw = [args.strip().strip("'\"")], {}
        names = {"calculator": ["expression"], "read_file": ["path", "start"], "final_answer": ["answer"]}.get(name, [])
        a = {names[i] if i < len(names) else f"_arg{i}": v for i, v in enumerate(pos)}
        a.update(kw)
        calls.append(dict(name=name, arguments=a))
    if calls:
        return "calls", calls
    t = text.strip()
    return ("answer", answer_from_text(t)) if t and not re.search(r"^\s*\d+\.", t, flags=re.M) else ("bad", None)




def ta_subst(args, results):
    """$k -> result of action k within the same plan (TinyAgent dependency syntax)."""
    out = {}
    for k, v in args.items():
        if isinstance(v, str):
            v = re.sub(r"\$(\d+)", lambda mm: results[int(mm.group(1)) - 1] if int(mm.group(1)) <= len(results) else mm.group(0), v)
        out[k] = v
    return out




# ============================== context strategies ==============================
def clip_results(step, keep_chars=None):
    s = dict(step)
    if keep_chars is None:
        s["results"] = [f"[earlier result clipped: {len(r)} chars]" for r in step["results"]]
    else:
        s["results"] = [(r[:keep_chars] + f" [clipped: {len(r) - keep_chars} more chars]") if len(r) > keep_chars else r
                        for r in step["results"]]
    return s




def steps_as_text(steps):
    out = []
    for i, s in enumerate(steps):
        calls = "; ".join(f"{c['name']}({json.dumps(c['arguments'], ensure_ascii=False)})" for c in s["calls"]) or \
            strip_think(s["text"])[:300]
        res = " | ".join(r[:600] for r in s["results"])
        out.append(f"Step {i + 1}: {calls}\nResult: {res}")
    return "\n".join(out)




# ============================== LangGraph agent ==============================
class AgentState(TypedDict, total=False):
    task: dict
    steps: list            # full history of canonical steps, never trimmed
    summary: str           # S2 running summary
    summarized: int        # number of steps already folded into the summary
    view: dict             # what the model sees this turn
    turn: int
    pending: list          # tool calls from the last agent turn
    pending_text: str
    pending_kind: str
    end_reason: str
    answer: str




class Agent:
    def __init__(self, lm, schemas, strategy, writer):
        self.lm, self.schemas, self.strategy, self.w = lm, schemas, strategy, writer
        self.graph = self._build()


    def _build(self):
        from langgraph.graph import StateGraph, START, END
        g = StateGraph(AgentState)
        g.add_node("prepare", self.prepare)
        g.add_node("agent", self.agent)
        g.add_node("tools", self.tools)
        g.add_node("finish", self.finish)
        g.add_edge(START, "prepare")
        g.add_edge("prepare", "agent")
        g.add_conditional_edges("agent", self.route, {"tools": "tools", "end": "finish"})
        g.add_conditional_edges("tools", lambda st: "end" if st.get("end_reason") else "prepare",
                                {"prepare": "prepare", "end": "finish"})
        g.add_edge("finish", END)
        return g.compile()


    # ---- node: strategy view (S2 may call the model once, logged as s2_summary) ----
    def prepare(self, st):
        steps, turn, strat = st["steps"], st["turn"], self.strategy
        summary, summarized = st.get("summary", ""), st.get("summarized", 0)
        if strat in ("baseline", "S3"):
            view = dict(summary="", steps=steps)
        elif strat == "S1":
            k = len(steps) - S1_KEEP
            view = dict(summary="", steps=[clip_results(s) if i < k else s for i, s in enumerate(steps)])
        else:                                            # S2, S123
            nxt = turn + 1                               # the turn about to be generated
            fold_to = len(steps) - 1 if nxt >= S2_FROM else 0
            if fold_to > summarized:
                summary = self.summarize(st["task"], summary, steps[summarized:fold_to], nxt)
                summarized = fold_to
            kept = steps[summarized:]
            if strat == "S123":
                kept = [clip_results(s, S123_CLIP) for s in kept]
            view = dict(summary=summary, steps=kept)
        return {"view": view, "summary": summary, "summarized": summarized}


    def summarize(self, task, prev, new_steps, turn):
        body = (f"Question: {task['question']}\n\n" + (f"Earlier summary:\n{prev}\n\n" if prev else "") +
                f"New steps:\n{steps_as_text(new_steps)}\n\n{SUMMARY_INSTRUCTION}")
        if self.lm.family == "tinyagent":
            prompt = body + "\nSummary:"
        else:
            prompt = self.lm.chat([{"role": "system", "content": "You summarize the progress of an agent."},
                                   {"role": "user", "content": body}], tools=None)
        r = self.lm.generate(prompt, MAX_NEW_SUMMARY)
        text = strip_think(r["text"]).strip()
        self.w.call(task, turn, "s2_summary", r, n_in_full=r["n_in"], parse="summary", calls=None)
        return text if r["finish"] != "ctx_overflow" else prev


    # ---- node: one timed model call ----
    def agent(self, st):
        task, turn = st["task"], st["turn"] + 1
        prompt = render(self.lm, self.schemas, task, st["view"], self.strategy)
        if self.strategy == "baseline":
            n_full = None
        else:
            full = render(self.lm, self.schemas, task, dict(summary="", steps=st["steps"]), "baseline")
            n_full = self.lm.n_tokens(full)
        max_new = MAX_NEW_THINK if self.lm.think else MAX_NEW
        stop = [TA_END_OF_PLAN] if self.lm.family == "tinyagent" else None
        r = self.lm.generate(prompt, max_new, stop=stop)
        if r["finish"] == "ctx_overflow":
            self.w.call(task, turn, "turn", r, n_in_full=n_full or r["n_in"], parse="ctx_overflow", calls=None)
            return {"turn": turn, "end_reason": "context_overflow", "answer": None, "pending": []}
        if self.lm.family == "tinyagent":
            kind, val = ta_parse(r["text"])
        else:
            kind, val = parse_output(self.lm.family, r["text"])
        calls = val if kind == "calls" else None
        self.w.call(task, turn, "turn", r, n_in_full=n_full or r["n_in"],
                    parse={"calls": "tool_call", "answer": "text_answer", "bad": "unparseable"}[kind], calls=calls)
        upd = {"turn": turn, "pending": calls or [], "pending_text": r["text"], "pending_kind": kind}
        if kind == "answer":
            upd.update(end_reason="final_answer", answer=val)
        elif kind == "calls":
            fa = [c for c in calls if c["name"] == "final_answer"]
            if fa and fa[0]["name"] == calls[0]["name"]:
                a = fa[0]["arguments"]
                upd.update(end_reason="final_answer", answer=str(a.get("answer", next(iter(a.values()), "")) if a else ""))
        return upd


    def route(self, st):
        if st.get("end_reason"):
            return "end"
        if st["turn"] >= MAX_TURNS:
            return "end"
        return "tools"


    # ---- node: execute the pending tool calls (or a format reminder) ----
    def tools(self, st):
        task, turn = st["task"], st["turn"]
        sb = self._sandbox(task)
        if st["pending_kind"] == "bad":
            step = dict(text=st["pending_text"], calls=[], results=[FORMAT_REMINDER], kind="bad")
            self.w.tool(task, turn, "format_reminder", {}, "error", len(FORMAT_REMINDER), 0.0)
            return {"steps": st["steps"] + [step], "pending": []}
        results, calls, final = [], [], None
        for c in st["pending"]:
            if c["name"] == "final_answer":              # final_answer after other calls in the same turn
                a = ta_subst(c["arguments"], results) if self.lm.family == "tinyagent" else c["arguments"]
                final = str(a.get("answer", next(iter(a.values()), "")) if a else "")
                break
            args = ta_subst(c["arguments"], results) if self.lm.family == "tinyagent" else c["arguments"]
            out, status, dt = sb.run(c["name"], args)
            self.w.tool(task, turn, c["name"], args, status, len(out), dt)
            results.append(out)
            calls.append(dict(name=c["name"], arguments=args))
        step = dict(text=st["pending_text"], calls=calls, results=results, kind="calls")
        upd = {"steps": st["steps"] + ([step] if calls else []), "pending": []}
        if final is not None:
            upd.update(end_reason="final_answer", answer=final)
        return upd


    def _sandbox(self, task):
        if getattr(self, "_sb_task", None) != task["task_id"]:
            self._sb, self._sb_task = Sandbox(task), task["task_id"]
        return self._sb


    def finish(self, st):
        return {"end_reason": st.get("end_reason") or "turn_cap"}


    def run_task(self, task):
        st = self.graph.invoke(dict(task=task, steps=[], summary="", summarized=0, turn=0, pending=[]),
                               config={"recursion_limit": 4 * MAX_TURNS + 10})
        return st




# ============================== run bookkeeping ==============================
@dataclasses.dataclass
class RunSpec:
    model: str
    strategy: str
    taskset: str = "all"          # all | pilot | smoke | rep30
    think: bool = False
    rep: int = 1


    def tag(self):
        return f"{self.strategy}{'_think' if self.think else ''}_{self.taskset}"




def run_dir(spec, mode):
    return OUT / "runs" / mode / spec.model / spec.tag() / f"rep{spec.rep}"




class Writer:
    def __init__(self, rd, spec):
        self.rd, self.spec = rd, spec


    def call(self, task, turn, kind, r, n_in_full, parse, calls):
        append_jsonl(self.rd / "calls.jsonl", dict(
            model=self.spec.model, strategy=self.spec.strategy, think=self.spec.think, task_id=task["task_id"],
            level=task["level"], turn=turn, kind=kind, n_in=r["n_in"], n_in_full=n_in_full, n_out=r["n_out"],
            t_start=r["t_start"], t_first=r["t_first"], t_end=r["t_end"],
            prefill_s=r["t_first"] - r["t_start"], decode_s=r["t_end"] - r["t_first"],
            latency_s=r["t_end"] - r["t_start"], finish=r["finish"], parse=parse, calls=calls, raw_output=r["text"]))


    def tool(self, task, turn, name, args, status, n_chars, dt):
        append_jsonl(self.rd / "tools.jsonl", dict(task_id=task["task_id"], turn=turn, tool=name, args=args,
                                                   status=status, out_chars=n_chars, wall_s=dt))




def plan_runs(a):
    names = a.models or [m["name"] for m in MODELS]
    for n in names:
        if n not in BYNAME:
            fail(f"unknown model {n}; choose from {list(BYNAME)}")
    runs = []
    if a.smoke:
        for s in (a.strategies or STRATEGIES):
            runs.append(RunSpec(names[0] if a.models else "Qwen3-1.7B", s, "smoke"))
        return runs
    if a.pilot:
        return [RunSpec(n, "baseline", "pilot") for n in names]
    if a.repeat:
        return [RunSpec("Qwen3-1.7B", "baseline", "rep30", rep=2)]
    strats = a.strategies or (STRATEGIES + (EXTRA_STRATEGIES if a.extra else []))
    for n in names:
        for s in strats:
            runs.append(RunSpec(n, s, "all"))
        if n == "Qwen3-1.7B" and not a.no_think and not a.strategies:
            runs.append(RunSpec(n, "baseline", "all", think=True))
    return runs




def taskset(name, tasks):
    if name == "all":
        return tasks
    if name == "pilot":
        return pick_tasks(tasks, PILOT_N)
    if name == "smoke":
        return pick_tasks(tasks, SMOKE_N, seed=TASK_SEED + 1)
    if name == "rep30":
        return pick_tasks(tasks, REPEAT_N, seed=TASK_SEED + 2)
    raise ValueError(name)




# ============================== models: pinned revision, download, delete ==============================
def pinned_sha(repo):
    shas = json.loads(BFCL_SHAS.read_text()) if BFCL_SHAS.exists() else {}
    own = OUT / "env" / "model_shas.json"
    mine = json.loads(own.read_text()) if own.exists() else {}
    if repo in shas:
        sha = shas[repo]
    elif repo in mine:
        sha = mine[repo]
    else:
        from huggingface_hub import HfApi
        sha = HfApi().model_info(repo).sha
        log(f"WARNING: {repo} not pinned by the BFCL run; pinning current revision {sha[:12]}")
    mine[repo] = sha
    own.parent.mkdir(parents=True, exist_ok=True)
    jdump(own, mine)
    return sha




def model_ready(d):
    return (d / "config.json").exists() and (d / "tokenizer_config.json").exists() and any(d.glob("*.safetensors"))




def ensure_model(m):
    from huggingface_hub import snapshot_download
    d = ROOT / m["dir"]
    sha = pinned_sha(m["hf"])
    stamp = d / ".pinned_sha"
    if model_ready(d) and stamp.exists() and stamp.read_text().strip() == sha:
        return d, False
    d.mkdir(parents=True, exist_ok=True)
    log(f"downloading {m['hf']}@{sha[:12]} -> {d}")
    snapshot_download(repo_id=m["hf"], revision=sha, local_dir=str(d), allow_patterns=PATTERNS)
    if m.get("tok_repo") and not (d / "tokenizer_config.json").exists():
        snapshot_download(repo_id=m["tok_repo"], revision=pinned_sha(m["tok_repo"]), local_dir=str(d),
                          allow_patterns=["tokenizer*", "special_tokens_map.json", "*.model"])
    if not model_ready(d):
        raise RuntimeError(f"{m['name']}: download incomplete")
    stamp.write_text(sha)
    return d, True




def delete_model(m):
    d = (ROOT / m["dir"]).resolve()
    if MODELS_DIR.resolve() not in d.parents:
        raise RuntimeError(f"refusing to delete {d}: not inside {MODELS_DIR}")
    if d.exists():
        gb = disk_bytes(d) / GB
        shutil.rmtree(d)
        log(f"{m['name']}: deleted weights ({gb:.2f} GB); free disk {free_gb():.1f} GB")
    drop_caches()




# ============================== execute one run ==============================
def execute(spec, lm, schemas, tasks, mode, fresh, room_temp):
    rd = run_dir(spec, mode)
    if (rd / "DONE").exists():
        log(f"skip (done): {spec.model} {spec.tag()} rep{spec.rep}")
        return
    if rd.exists() and fresh:
        shutil.rmtree(rd)
    rd.mkdir(parents=True, exist_ok=True)
    todo = taskset(spec.taskset, tasks)
    done = {r["task_id"] for r in read_jsonl(rd / "tasks.jsonl")}
    meta_f = rd / "meta.json"
    meta = json.loads(meta_f.read_text()) if meta_f.exists() else dict(
        spec=dataclasses.asdict(spec), mode=mode, model_dir=lm.m["dir"], hf=lm.m["hf"], sha=pinned_sha(lm.m["hf"]),
        family=lm.family, ctx=lm.ctx, weights_mb=lm.weights_mb, load_s=lm.load_s, max_turns=MAX_TURNS,
        max_new=MAX_NEW_THINK if spec.think else MAX_NEW, page=PAGE, s1_keep=S1_KEEP, s2_from=S2_FROM,
        n_tasks=len(todo), room_temp_c=room_temp, segments=[])
    lm.think = spec.think
    agent = Agent(lm, schemas, spec.strategy, Writer(rd, spec))
    tg = Tegra(rd / "tegrastats.log").start()
    seg = dict(idle=[time.time()])
    time.sleep(IDLE_S)
    seg["idle"].append(time.time())
    seg["start"] = time.time()
    lm.torch.cuda.reset_peak_memory_stats()
    left = [t for t in todo if t["task_id"] not in done]
    log(f"run {spec.model} {spec.tag()} rep{spec.rep}: {len(left)}/{len(todo)} tasks to go -> {rd}")
    try:
        for i, t in enumerate(left):
            t0 = time.time()
            try:
                st = agent.run_task(t)
                end, ans, turns = st.get("end_reason") or "turn_cap", st.get("answer"), st.get("turn", 0)
                err = None
            except Exception as e:                       # one bad task must not stop the run
                end, ans, turns, err = "error", None, 0, f"{type(e).__name__}: {e}"
                log(f"  task {t['task_id'][:8]} ERROR {err}")
            ok = bool(ans is not None and question_scorer(ans, t["answer"]))
            append_jsonl(rd / "tasks.jsonl", dict(task_id=t["task_id"], level=t["level"], answer=ans, gold=t["answer"],
                                                  correct=ok, end_reason=end, turns=turns, wall_s=time.time() - t0,
                                                  error=err))
            log(f"  [{len(done) + i + 1}/{len(todo)}] {t['task_id'][:8]} L{t['level']} {end:<16} turns={turns} "
                f"{'OK ' if ok else 'no '} {time.time() - t0:6.1f}s")
            lm.torch.cuda.empty_cache()
            import gc; gc.collect()
    finally:
        seg["end"] = time.time()
        seg["peak_cuda_mb"] = lm.torch.cuda.max_memory_allocated() / 2 ** 20
        tg.stop()
        meta["segments"].append(seg)
        jdump(meta_f, meta)
    if len({r["task_id"] for r in read_jsonl(rd / "tasks.jsonl")}) >= len(todo):
        (rd / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
        log(f"run done: {spec.model} {spec.tag()} rep{spec.rep}")




# ============================== analysis ==============================
def parse_tegra(path):
    import numpy as np
    path = Path(path)
    if not path.exists():
        return None
    T, P, GPU, TMAX = [], [], [], []
    for line in path.read_text(errors="ignore").splitlines():
        parts = line.split(" ", 1)
        if len(parts) < 2:
            continue
        try:
            t = float(parts[0])
        except ValueError:
            continue
        rails = {n: int(c) for n, c, _ in re.findall(r"(\w+) (\d+)mW/(\d+)mW", parts[1])}
        if all(r in rails for r in MODULE_RAILS):
            p = sum(rails[r] for r in MODULE_RAILS) / 1000
        elif "VDD_IN" in rails:
            p = rails["VDD_IN"] / 1000
        elif rails:
            p = sum(rails.values()) / 1000
        else:
            continue
        mg = re.search(r"GR3D_FREQ (\d+)%", parts[1])
        temps = [float(x) for x in re.findall(r"\w+@(-?\d+(?:\.\d+)?)C\b", parts[1])]
        T.append(t); P.append(p); GPU.append(float(mg.group(1)) if mg else np.nan)
        TMAX.append(max(temps) if temps else np.nan)
    if len(T) < 2:
        return None
    o = np.argsort(T)
    return dict(t=np.array(T)[o], p=np.array(P)[o], gpu=np.array(GPU)[o], tmax=np.array(TMAX)[o])




def energy(tg, t0, t1):
    import numpy as np
    if tg is None or t1 <= t0:
        return None
    ts, ps = tg["t"], tg["p"]
    if t0 < ts[0] or t1 > ts[-1]:
        return None
    inner = ts[(ts > t0) & (ts < t1)]
    grid = np.concatenate([[t0], inner, [t1]])
    f = getattr(np, "trapezoid", None) or np.trapz
    return float(f(np.interp(grid, ts, ps), grid))




def wilson(k, n, z=1.959964):
    if n == 0:
        return None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)




def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)




def inertia(calls_rows, tool_rows):
    """Turns that repeat the identical tool call right after that call returned an error."""
    from collections import defaultdict
    by_task = defaultdict(list)
    for c in calls_rows:
        if c["kind"] == "turn":
            by_task[c["task_id"]].append(c)
    err = {(t["task_id"], t["turn"]) for t in tool_rows if t["status"] == "error"}
    opp = rep = 0
    for tid, cs in by_task.items():
        cs = sorted(cs, key=lambda x: x["turn"])
        for prev, cur in zip(cs, cs[1:]):
            if (tid, prev["turn"]) in err:
                opp += 1
                pc = json.dumps(prev.get("calls"), sort_keys=True)
                if prev.get("calls") and pc == json.dumps(cur.get("calls"), sort_keys=True):
                    rep += 1
    return opp, rep




def bfcl_reference_fits():
    """Per model, the BFCL HF-BF16 greedy fit (S300 preferred, else FULL), thinking off / native."""
    import pandas as pd
    if not BFCL_RUNS.exists():
        return {}
    df = pd.read_csv(BFCL_RUNS)
    df = df[(df.backend == "hf") & (df.precision == "bf16") & (df.sampling == "greedy") & (df.rep == 1)
            & (df.think.isin(["nothink", "na"])) & (df.iface.fillna("bfcl") == "bfcl")]
    out = {}
    for m, g in df.groupby("model"):
        g = g.assign(o=g.workload.map({"S300": 0, "FULL": 1, "S600": 2}).fillna(3)).sort_values("o")
        r = g.iloc[0]
        out[m] = dict(a=r.fit_s_per_in_tok, b=r.fit_t_tok_s, c=r.fit_c_s, workload=r.workload)
    return out




def report(show=True):
    import numpy as np, pandas as pd
    tags = pd.read_csv(OUT / "tasks.csv").set_index("task_id") if (OUT / "tasks.csv").exists() else None
    refs = bfcl_reference_fits()
    run_rows, task_rows, call_rows = [], [], []
    for rd in sorted((OUT / "runs").glob("*/*/*/rep*")):
        if not (rd / "meta.json").exists():
            continue
        meta = json.loads((rd / "meta.json").read_text())
        sp = meta["spec"]
        tasks = {r["task_id"]: r for r in read_jsonl(rd / "tasks.jsonl")}
        calls = [c for c in read_jsonl(rd / "calls.jsonl") if c["task_id"] in tasks]
        tools = read_jsonl(rd / "tools.jsonl")
        if not tasks:
            continue
        tg = parse_tegra(rd / "tegrastats.log")
        idle = []
        for s in meta.get("segments", []):
            if tg is not None and "idle" in s:
                sel = (tg["t"] >= s["idle"][0]) & (tg["t"] <= s["idle"][1])
                idle += list(tg["p"][sel])
        idle_w = float(np.mean(idle)) if idle else None
        for c in calls:
            c["energy_j"] = energy(tg, c["t_start"], c["t_end"]) if c["latency_s"] > 0 else 0.0
            c["mode"], c["tag"], c["rep"] = meta["mode"], rd.parent.name, sp["rep"]
        per = {}
        for c in calls:
            p = per.setdefault(c["task_id"], dict(lat=0.0, pre=0.0, dec=0.0, e=0.0, e_ok=True, n_in=0, n_out=0,
                                                   calls=0, s2_lat=0.0, s2_e=0.0, n_in_full=0, overflow=0))
            p["lat"] += c["latency_s"]; p["pre"] += c["prefill_s"]; p["dec"] += c["decode_s"]
            p["n_in"] += c["n_in"]; p["n_out"] += c["n_out"]; p["calls"] += 1
            p["n_in_full"] += c.get("n_in_full") or c["n_in"]
            if c["energy_j"] is None:
                p["e_ok"] = False
            else:
                p["e"] += c["energy_j"]
            if c["kind"] == "s2_summary":
                p["s2_lat"] += c["latency_s"]; p["s2_e"] += c["energy_j"] or 0.0
        tool_t = {}
        for t in tools:
            tool_t[t["task_id"]] = tool_t.get(t["task_id"], 0.0) + t["wall_s"]
        for tid, r in tasks.items():
            p = per.get(tid, dict(lat=0, pre=0, dec=0, e=0, e_ok=False, n_in=0, n_out=0, calls=0, s2_lat=0, s2_e=0,
                                  n_in_full=0))
            tag = tags.loc[tid].to_dict() if tags is not None and tid in tags.index else {}
            task_rows.append(dict(mode=meta["mode"], model=sp["model"], strategy=sp["strategy"], think=sp["think"],
                                  taskset=sp["taskset"], rep=sp["rep"], task_id=tid, level=r["level"],
                                  correct=r["correct"], end_reason=r["end_reason"], turns=r["turns"],
                                  offline_solvable=tag.get("offline_solvable"), has_file=tag.get("has_file"),
                                  calls=p["calls"], n_in=p["n_in"], n_in_full=p["n_in_full"], n_out=p["n_out"],
                                  latency_s=p["lat"], prefill_s=p["pre"], decode_s=p["dec"],
                                  tool_s=tool_t.get(tid, 0.0), s2_latency_s=p["s2_lat"],
                                  energy_j=p["e"] if p["e_ok"] else None, s2_energy_j=p["s2_e"]))
        T = pd.DataFrame([t for t in task_rows if t["model"] == sp["model"] and t["strategy"] == sp["strategy"]
                          and t["think"] == sp["think"] and t["taskset"] == sp["taskset"] and t["rep"] == sp["rep"]
                          and t["mode"] == meta["mode"]])
        C = pd.DataFrame(calls)
        n, k = len(T), int(T.correct.sum())
        lo, hi = wilson(k, n)
        row = dict(mode=meta["mode"], model=sp["model"], strategy=sp["strategy"], think=sp["think"],
                   taskset=sp["taskset"], rep=sp["rep"], done=(rd / "DONE").exists(), n_tasks=n, correct=k,
                   acc=100 * k / n, acc_lo=lo, acc_hi=hi)
        for lv in (1, 2, 3):
            s = T[T.level == lv]
            row[f"acc_L{lv}"] = 100 * s.correct.mean() if len(s) else None
        sol = T[T.offline_solvable == True]
        row.update(n_solvable=len(sol), acc_solvable=100 * sol.correct.mean() if len(sol) else None)
        for e in ("final_answer", "turn_cap", "context_overflow", "error"):
            row[f"end_{e}_pct"] = 100 * (T.end_reason == e).mean()
        row.update(turns_mean=T.turns.mean(), calls_mean=T.calls.mean(),
                   task_lat_mean_s=T.latency_s.mean(), task_lat_p50_s=T.latency_s.median(),
                   task_lat_p95_s=T.latency_s.quantile(0.95),
                   prefill_share=T.prefill_s.sum() / T.latency_s.sum() if T.latency_s.sum() else None,
                   tool_share=T.tool_s.sum() / (T.latency_s.sum() + T.tool_s.sum()) if T.latency_s.sum() else None,
                   s2_share_lat=T.s2_latency_s.sum() / T.latency_s.sum() if T.latency_s.sum() else None,
                   prompt_tok_per_task=T.n_in.mean(), out_tok_per_task=T.n_out.mean(),
                   token_saving_pct=100 * (1 - T.n_in.sum() / T.n_in_full.sum()) if T.n_in_full.sum() else None)
        if T.energy_j.notna().all() and n:
            E = T.energy_j.sum()
            row.update(energy_j_per_task=E / n, energy_j_p50=T.energy_j.median(),
                       j_per_solved=E / k if k else None,
                       s2_share_energy=T.s2_energy_j.sum() / E if E else None)
            if idle_w is not None:
                row["net_j_per_task"] = (E - idle_w * T.latency_s.sum()) / n
        if len(C):
            turns = C[C.kind == "turn"]
            row.update(n_calls=len(C), call_lat_mean_s=C.latency_s.mean(), call_in_tok_mean=C.n_in.mean(),
                       call_in_tok_max=C.n_in.max(), call_out_tok_mean=C.n_out.mean(),
                       decode_tok_s=(C.n_out - 1).clip(lower=0).sum() / C.decode_s.sum() if C.decode_s.sum() else None,
                       hit_len_cap=int((C.finish == "length").sum()),
                       unparseable_pct=100 * (turns.parse == "unparseable").mean() if len(turns) else None,
                       text_answer_pct=100 * (turns.parse == "text_answer").mean() if len(turns) else None)
            ok = C[C.latency_s > 0]
            if len(ok) >= 10:
                X = np.c_[ok.n_in, ok.n_out, np.ones(len(ok))]
                coef, *_ = np.linalg.lstsq(X, ok.latency_s.values, rcond=None)
                pred = X @ coef
                ss = ((ok.latency_s - ok.latency_s.mean()) ** 2).sum()
                row.update(fit_s_per_in_tok=coef[0], fit_t_tok_s=coef[1], fit_c_s=coef[2],
                           fit_r2=1 - ((ok.latency_s - pred) ** 2).sum() / ss if ss > 0 else None)
                ref = refs.get(sp["model"])
                if ref:                                   # BFCL fit -> GAIA calls (out of sample)
                    bp = ref["a"] * ok.n_in + ref["b"] * ok.n_out + ref["c"]
                    err = (bp - ok.latency_s).abs() / ok.latency_s * 100
                    row.update(bfcl_fit_workload=ref["workload"], bfcl_fit_err_p50_pct=err.median(),
                               bfcl_fit_err_p90_pct=err.quantile(0.9),
                               bfcl_fit_run_err_pct=100 * (bp.sum() - ok.latency_s.sum()) / ok.latency_s.sum())
            if tg is not None and len(C):
                gpu = [tg["gpu"][(tg["t"] >= s["start"]) & (tg["t"] <= s["end"])] for s in meta["segments"] if "end" in s]
                tmp = [tg["tmax"][(tg["t"] >= s["start"]) & (tg["t"] <= s["end"])] for s in meta["segments"] if "end" in s]
                g = np.concatenate(gpu) if gpu else np.array([])
                tm = np.concatenate(tmp) if tmp else np.array([])
                row.update(gpu_util_pct=float(np.nanmean(g)) if len(g) else None,
                           temp_max_c=float(np.nanmax(tm)) if len(tm) else None)
                ce = C.energy_j.dropna()
                if len(ce):
                    row["mean_w_calls"] = ce.sum() / C.loc[ce.index, "latency_s"].sum()
        opp, rep = inertia(calls, tools)
        row.update(inertia_opportunities=opp, inertia_repeats=rep, inertia_rate=rep / opp if opp else None,
                   tool_error_pct=100 * np.mean([t["status"] == "error" for t in tools]) if tools else None,
                   idle_w=idle_w, weights_mb=meta.get("weights_mb"), load_s=meta.get("load_s"),
                   peak_cuda_mb=max([s.get("peak_cuda_mb") or 0 for s in meta.get("segments", [])] or [0]) or None,
                   ctx=meta.get("ctx"), resumed_segments=len(meta.get("segments", [])))
        run_rows.append(row)
        call_rows += calls
    if not run_rows:
        log("no runs on disk yet")
        return
    S = OUT / "summary"
    S.mkdir(parents=True, exist_ok=True)
    R = pd.DataFrame(run_rows)
    TK = pd.DataFrame(task_rows)
    CL = pd.DataFrame(call_rows).drop(columns=["raw_output"], errors="ignore")
    R.to_csv(S / "runs.csv", index=False)
    TK.to_csv(S / "tasks_all.csv", index=False)
    CL.to_csv(S / "calls_all.csv", index=False)
    pairs = []
    for (mode, model, tset, rep), g in TK.groupby(["mode", "model", "taskset", "rep"]):
        base = g[(g.strategy == "baseline") & (g.think == False)].set_index("task_id").correct
        if base.empty:
            continue
        others = [(s, False) for s in g.strategy.unique() if s != "baseline"] + \
                 ([("baseline", True)] if ((g.strategy == "baseline") & (g.think == True)).any() else [])
        for s, th in others:
            o = g[(g.strategy == s) & (g.think == th)].set_index("task_id").correct
            common = base.index.intersection(o.index)
            if len(common) == 0:
                continue
            b = int((base[common] & ~o[common]).sum()); c = int((~base[common] & o[common]).sum())
            pairs.append(dict(mode=mode, model=model, taskset=tset, rep=rep, A="baseline",
                              B=s + ("_think" if th else ""), common=len(common), only_A=b, only_B=c,
                              acc_A=100 * base[common].mean(), acc_B=100 * o[common].mean(),
                              mcnemar_p=mcnemar_exact(b, c)))
    P = pd.DataFrame(pairs)
    P.to_csv(S / "paired_tests.csv", index=False)
    cols = ["model", "strategy", "think", "taskset", "rep", "n_tasks", "acc", "acc_lo", "acc_hi", "acc_solvable",
            "n_solvable", "turns_mean", "task_lat_mean_s", "energy_j_per_task", "j_per_solved", "prefill_share",
            "token_saving_pct", "s2_share_energy", "end_context_overflow_pct", "end_turn_cap_pct", "unparseable_pct",
            "fit_r2", "bfcl_fit_err_p50_pct", "inertia_rate", "peak_cuda_mb"]
    cols = [c for c in cols if c in R.columns]
    with open(S / "report.md", "w") as f:
        f.write(f"# GAIA results ({time.strftime('%Y-%m-%d %H:%M')})\n\n")
        try:
            f.write(R[cols].round(3).to_markdown(index=False))
        except ImportError:
            f.write(R[cols].round(3).to_string(index=False))
        if len(P):
            f.write("\n\n## Paired tests (exact McNemar)\n\n")
            f.write(P.round(4).to_string(index=False))
    if show:
        pd.set_option("display.width", 220)
        print(R[cols].round(2).to_string(index=False))
        if len(P):
            print("\npaired tests:\n" + P.round(4).to_string(index=False))
    log(f"summary written to {S}")




# ============================== environment ==============================
def record_env(mode, ds_sha):
    e = OUT / "env"
    e.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    hw = dict(date=ts, nv_tegra_release=sh("head -1 /etc/nv_tegra_release"), kernel=sh("uname -r"),
              nvpmodel_mode=mode, python=sys.version.split()[0], gaia_dataset_sha=ds_sha)
    for pkg in ("torch", "transformers", "accelerate", "langgraph", "langchain-core", "pypdf", "openpyxl",
                "python-docx", "python-pptx", "pandas", "huggingface_hub"):
        try: hw[pkg] = md.version(pkg)
        except Exception: hw[pkg] = None
    jdump(e / f"hardware_{ts}.json", hw)
    freeze = sh(f"{PY} -m pip freeze", 120)
    (e / f"pip_freeze_{ts}.txt").write_text(freeze)
    first = sorted(e.glob("pip_freeze_*.txt"))[0]
    if first.read_text() != freeze:
        log(f"WARNING: Python environment differs from the first recorded one ({first.name})")




def preflight(a, need_dataset=True):
    missing = []
    for mod, pkg in (("torch", "torch"), ("transformers", "transformers"), ("langgraph", "langgraph"),
                     ("langchain_core", "langchain-core"), ("pypdf", "pypdf"), ("openpyxl", "openpyxl"),
                     ("docx", "python-docx"), ("pptx", "python-pptx"), ("pandas", "pandas"),
                     ("huggingface_hub", "huggingface_hub"), ("tabulate", "tabulate")):
        try:
            __import__(mod)
        except Exception:
            missing.append(pkg)
    if missing:
        fail("missing packages: " + " ".join(missing) + "  ->  pip install " + " ".join(missing))
    mode = power_mode()
    log(f"power mode: {mode}; free disk {free_gb():.1f} GB; BFCL pins: {'yes' if BFCL_SHAS.exists() else 'NO'}")
    if "30W" not in mode.upper() and not a.allow_any_mode:
        fail(f"power mode is {mode}; set MODE_30W (sudo nvpmodel -m <id>) or pass --allow-any-mode")
    if not BFCL_SHAS.exists():
        log("WARNING: final_bfcl_results/env/model_shas.json not found -> revisions are pinned now, "
            "and may differ from the BFCL runs")
    ds = download_gaia() if need_dataset else None
    import torch
    if not torch.cuda.is_available():
        fail("CUDA is not available")
    return mode, ds




def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--strategies", nargs="+", choices=STRATEGIES + EXTRA_STRATEGIES)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--repeat", action="store_true")
    ap.add_argument("--extra", action="store_true", help="add S3 and S123")
    ap.add_argument("--no-think", action="store_true", help="skip the Qwen3-1.7B thinking run")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="restart unfinished runs from scratch")
    ap.add_argument("--keep-models", action="store_true")
    ap.add_argument("--allow-any-mode", action="store_true")
    ap.add_argument("--room-temp", type=float, default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)


    if a.report_only:
        report()
        return
    mode, ds_sha = preflight(a)
    tasks = load_tasks()
    tags = tag_tasks(tasks)
    log(f"GAIA validation: {len(tasks)} tasks; levels "
        f"{ {lv: sum(t['level'] == lv for t in tasks) for lv in (1, 2, 3)} }; with file "
        f"{sum(bool(t['file_name']) for t in tasks)}; offline-solvable {sum(v['offline_solvable'] for v in tags.values())}")
    if len(tasks) != 165:
        log(f"WARNING: expected 165 validation tasks, found {len(tasks)}")
    runs = plan_runs(a)
    log("plan:")
    for r in runs:
        log(f"  {r.model:<15} {r.tag():<22} rep{r.rep}  ({len(taskset(r.taskset, tasks))} tasks)"
            + ("  [done]" if (run_dir(r, mode) / 'DONE').exists() else ""))
    if a.check_only or a.dry_run:
        _, schemas = make_tools()
        log(f"tools: {[s['function']['name'] for s in schemas]}")
        log("check passed" if a.check_only else "dry run: nothing executed")
        return
    record_env(mode, ds_sha)
    _, schemas = make_tools()
    order = [m["name"] for m in MODELS]
    by_model = {}
    for r in runs:
        by_model.setdefault(r.model, []).append(r)
    failed = []
    for name in sorted(by_model, key=order.index):
        todo = [r for r in by_model[name] if not (run_dir(r, mode) / "DONE").exists()]
        if not todo:
            log(f"{name}: all runs done")
            continue
        m = BYNAME[name]
        lm = None
        try:
            d, fresh_dl = ensure_model(m)
            lm = LocalModel(m, d)
            log(f"{name}: loaded in {lm.load_s:.1f} s, weights {lm.weights_mb:.0f} MB, ctx {lm.ctx}")
            lm.warmup()
            for r in todo:
                execute(r, lm, schemas, tasks, mode, a.fresh, a.room_temp)
        except KeyboardInterrupt:
            log("interrupted; re-run the same command to resume")
            raise
        except Exception as e:
            import traceback; traceback.print_exc()
            log(f"FAILED: {name}: {e}")
            failed.append(name)
        finally:
            if lm is not None:
                del lm.model
                import gc, torch; gc.collect(); torch.cuda.empty_cache()
            if not a.keep_models and all((run_dir(r, mode) / "DONE").exists() for r in by_model[name]):
                delete_model(m)
    report()
    if failed:
        log("FAILED: " + ", ".join(failed) + "  (re-run the same command to resume)")




if __name__ == "__main__":
    main()
"""Shared code for all baselines.

* Same test cut as the proposed method (data/bgl_test_v1), same training region
  (BGL.log lines 1..TRAIN_END = first 80 % chronologically).
* Every baseline writes the SAME run layout as framework/run_experiment.py, so
  framework/analyze.py scores proposed method and baselines identically:
    <runs>/<run_name>/<method>/<model>/<param_set>/rep<r>/<segment>/block_XXXX.json
* Typed baselines (rule-based) emit real fault ids -> all metrics.
  Binary baselines (DeepLog, LogRobust, LR, LogPrompt, RAGLog) emit fault_id = -1
  ("anomalous, type unknown") -> report only the type-agnostic metrics
  (EvUntyped_F1, Bin_F1); typed metrics are 0 by construction.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_BGL = os.path.join(ROOT, "data", "BGL", "BGL.log")
DEFAULT_SEGMENTS = os.path.join(ROOT, "data", "bgl_test_v1")
DEFAULT_RUNS = os.path.join(ROOT, "runs")
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
TRAIN_END = 3_798_370          # last training line (inclusive); test region starts at 3,798,371
BLOCK_SIZE = 150               # same blocks as the proposed method (param_set b150_*)
GAP = 5                        # same event definition as the ground truth
PARAM_SET = "b150_bin100"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_ct = _load("category_templates", os.path.join(ROOT, "bgl", "category_templates.py"))
_gt = _load("make_bgl_gt", os.path.join(ROOT, "bgl", "make_bgl_gt.py"))
mask = _ct.template                      # identical variable masking as used for the KB
group_events = _gt.group_events             # identical event grouping as the ground truth


def template_key(typ: str, comp: str, msg: str) -> str:
    """Log key used by all template-based baselines: type + component + masked message."""
    return f"{typ} {comp} | {mask(msg)}"


def parse_raw(line: str):
    """BGL.log line -> (label, key, text_without_label). Same field handling as make_bgl_gt."""
    p = line.rstrip("\n").split(" ", 9)
    if len(p) == 9:
        p.append("")
    if len(p) < 10:
        return (p[0] if p else "-"), "? ? | ", " ".join(p[1:])
    lab, typ, comp, msg = p[0], p[6], p[7], p[9]
    return lab, template_key(typ, comp, msg), f"{p[3]} {typ} {comp} {msg}"


def split_text(message: str):
    """Test-cut message 'node type component msg' -> (node, typ, comp, msg)."""
    parts = message.split(" ", 3)
    while len(parts) < 4:
        parts.append("")
    return parts


def test_key(message: str) -> str:
    _node, typ, comp, msg = split_text(message)
    return template_key(typ, comp, msg)


def raw_msg(message: str) -> str:
    """Message text without the node name (what LogPrompt/RAGLog see per entry)."""
    _node, typ, comp, msg = split_text(message)
    return f"{typ} {comp} {msg}".strip()


def category_map(seg_dir: str = DEFAULT_SEGMENTS) -> dict[str, int]:
    with open(os.path.join(seg_dir, "category_map.json"), encoding="utf-8") as f:
        return json.load(f)


def load_segments(seg_dir: str = DEFAULT_SEGMENTS, which=None, limit=None):
    names = sorted(d for d in os.listdir(seg_dir) if os.path.isfile(os.path.join(seg_dir, d, "logs.json")))
    if which:
        names = [n for n in names if n in set(which)]
    if limit:
        names = names[:limit]
    out = []
    for n in names:
        with open(os.path.join(seg_dir, n, "logs.json"), encoding="utf-8") as f:
            out.append((n, json.load(f)))
    return out


def iter_train(bgl_log: str = DEFAULT_BGL, end: int = TRAIN_END):
    """Yields (line_no, label, key, text) for the training region only."""
    if not os.path.exists(bgl_log):
        raise FileNotFoundError(f"{bgl_log} not found: unzip data/BGL/BGL.zip first")
    with open(bgl_log, "r", encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f, start=1):
            if i > end:
                break
            lab, key, text = parse_raw(line)
            yield i, lab, key, text


# --------------------------------------------------------------------------- training cache
def train_cache(bgl_log: str = DEFAULT_BGL, rebuild: bool = False) -> dict:
    """One pass over the training region (cached in baselines/cache/):
      keys.json   : key -> {"id", "n", "labels": {label: count}}   (id 0 reserved for UNK)
      train_ids.npy (int32 key id per line), train_lab.npy (int16 category id, 0 = normal)
      normal_texts.json : most frequent masked normal messages (RAGLog normal-log DB)
    """
    os.makedirs(CACHE, exist_ok=True)
    kp, ip, lp = (os.path.join(CACHE, x) for x in ("keys.json", "train_ids.npy", "train_lab.npy"))
    if not rebuild and all(os.path.exists(p) for p in (kp, ip, lp)):
        with open(kp, encoding="utf-8") as f:
            keys = json.load(f)
        return {"keys": keys, "ids": np.load(ip), "lab": np.load(lp)}
    kmap = category_map()
    keys: dict[str, dict] = {}
    ids = np.zeros(TRAIN_END, dtype=np.int32)
    lab = np.zeros(TRAIN_END, dtype=np.int16)
    normal_msgs: Counter = Counter()
    n = 0
    for i, label, key, text in iter_train(bgl_log):
        k = keys.get(key)
        if k is None:
            k = keys[key] = {"id": len(keys) + 1, "n": 0, "labels": {}}
        k["n"] += 1
        k["labels"][label] = k["labels"].get(label, 0) + 1
        ids[i - 1] = k["id"]
        lab[i - 1] = 0 if label == "-" else kmap.get(label, 0)
        if label == "-":
            _node, typ, comp, msg = split_text(text)
            normal_msgs[f"{typ} {comp} {mask(msg)}"] += 1
        n = i
    ids, lab = ids[:n], lab[:n]
    with open(kp, "w", encoding="utf-8") as f:
        json.dump(keys, f, ensure_ascii=False)
    np.save(ip, ids)
    np.save(lp, lab)
    with open(os.path.join(CACHE, "normal_texts.json"), "w", encoding="utf-8") as f:
        json.dump(normal_msgs.most_common(), f, ensure_ascii=False)
    print(f"train cache: {n} lines, {len(keys)} distinct keys -> {CACHE}")
    return {"keys": keys, "ids": ids, "lab": lab}


# --------------------------------------------------------------------------- output
def _instances(flags: dict[int, int]) -> list[tuple[int, int, int]]:
    """{log_id: fault_id} -> [(fault_id, start, end)] grouped exactly like the ground truth."""
    alerts = sorted(flags.items())
    return [(fid, b, e) for fid, b, e, _n in group_events([(i, f) for i, f in alerts], GAP)]


def write_run(run_dir: str, method: str, model: str, seg_name: str, logs: list[dict],
              flags: dict[int, int], usage_per_block: dict[int, dict] | None = None,
              rep: int = 0, extra: dict | None = None) -> str:
    """Write block_XXXX.json files in the proposed method's layout.
    flags: log_id -> fault_id for every log the baseline marks anomalous (-1 = untyped)."""
    out = os.path.join(run_dir, method, model.replace("/", "_").replace(":", "_"), PARAM_SET,
                       f"rep{rep}", seg_name)
    os.makedirs(out, exist_ok=True)
    ids = [int(l["log_id"]) for l in logs]
    inst = _instances(flags)
    for bi, s in enumerate(range(0, len(ids), BLOCK_SIZE)):
        lo, hi = ids[s], ids[min(s + BLOCK_SIZE, len(ids)) - 1]
        faults = [{"fault_id": f, "start_log": max(b, lo), "end_log": min(e, hi)}
                  for f, b, e in inst if b <= hi and e >= lo]
        rec = {"segment": seg_name, "block_index": bi, "block_range": [lo, hi],
               "decision": "anomaly" if faults else "normal", "faults": faults,
               "agent_union": faults, "pruned": [], "fallback_used": False,
               "n_tool_calls": 0, "usage": (usage_per_block or {}).get(bi, {}),
               "elapsed_s": 0, "baseline": method, **(extra or {})}
        with open(os.path.join(out, f"block_{bi:04d}.json"), "w", encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False, indent=1)
    return out


def block_of(log_index: int) -> int:
    return log_index // BLOCK_SIZE


def add_repo_paths():
    for p in (os.path.join(ROOT, "framework"),):
        if p not in sys.path:
            sys.path.insert(0, p)


def save_run_meta(run_dir: str, method: str, meta: dict):
    os.makedirs(run_dir, exist_ok=True)
    p = os.path.join(run_dir, f"baseline_{method}.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)


_ws = re.compile(r"\s+")


def norm_ws(s: str) -> str:
    return _ws.sub(" ", s).strip()

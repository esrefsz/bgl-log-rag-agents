"""LLM baselines (binary, type-agnostic) run with the SAME OpenAI-compatible server, model(s)
and embedding model as the proposed method (same config file as framework/run_experiment.py),
so differences come from the method, not from the model.

  logprompt : zero-shot chain-of-thought prompt over batches of consecutive log entries
              (Liu et al. 2024). No retrieval, no domain document. Prompt: prompts/logprompt.txt
  raglog    : retrieval of the most similar NORMAL training entries from a vector store and an
              LLM verdict per query entry (Pan et al. 2023). Prompt: prompts/raglog.txt
              Cost saving (documented): identical masked entries share one verdict.

Usage:
  python llm_baselines.py <config.json> [--method logprompt|raglog|all] [--run_name baselines]
                          [--limit_segments N] [--batch 20] [--k 5] [--normal_db 0] [--temperature T]
Resumable: finished segments are skipped. Segments with API errors are not written.
With a config whose api.provider is "mock" an offline keyword stub is used (pipeline test only).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import time

import numpy as np
import requests

import common

common.add_repo_paths()
from agentic_rag import extract_json  # noqa: E402
from llm import LLMError, make_client  # noqa: E402
from retrieval import make_embedder  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
_KW = re.compile(r"error|fail|interrupt|panic|exception|fault|severed|abnormal|cannot|unable", re.I)


def load_prompt(name):
    with open(os.path.join(HERE, "prompts", name), encoding="utf-8") as f:
        return "\n".join(l for l in f.read().splitlines() if not l.startswith("#")).strip()


class Stub:
    """Offline stand-in for the mock provider: keyword rule. NOT a baseline."""

    async def chat(self, model, messages, temperature, tools=None):
        u = messages[-1]["content"]
        usage = {"prompt_tokens": len(u) // 4, "completion_tokens": 20}
        if "Log entry:" in u:
            q = u.split("Log entry:")[1].split("\n")[0]
            return {"content": "abnormal" if _KW.search(q) else "normal", "tool_calls": [], "usage": usage}
        lines = [f"({m.group(1)}) {'abnormal' if _KW.search(m.group(2)) else 'normal'} - stub"
                 for m in re.finditer(r"^\((\d+)\) (.*)$", u, re.M)]
        return {"content": "\n".join(lines), "tool_calls": [], "usage": usage}


def parse_obj(text: str):
    """JSON object from a model answer (think-tags / code fences tolerated)."""
    obj = extract_json(text or "")
    if isinstance(obj, str):
        obj = json.loads(obj)
    if not isinstance(obj, dict):
        raise ValueError("no JSON object")
    return obj


def add_usage(acc, u):
    for k in ("prompt_tokens", "completion_tokens"):
        acc[k] = acc.get(k, 0) + int(u.get(k, 0) or 0)
    acc["calls"] = acc.get("calls", 0) + 1


# --------------------------------------------------------------------------- LogPrompt
_LP_LINE = re.compile(r"^\W*\(?\s*(\d+)\s*\)?\s*[-:.]?\s*\**\s*(abnormal|normal)\b", re.I | re.M)


def parse_logprompt(text: str, n: int) -> dict[int, bool] | None:
    """'(i) abnormal - reason' lines (LogPrompt answer format) -> {i: is_abnormal}; JSON tolerated."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    out: dict[int, bool] = {}
    for m in _LP_LINE.finditer(text):      # first verdict per entry wins
        i = int(m.group(1))
        if 1 <= i <= n:
            out.setdefault(i, m.group(2).lower() == "abnormal")
    if out:
        return out
    try:
        data = parse_obj(text)
        return {int(it["id"] if isinstance(it, dict) else it): True for it in data.get("abnormal", [])}
    except (ValueError, TypeError, KeyError, AttributeError):
        return None


async def logprompt_segment(client, model, logs, a, sem, tmpl):
    """LogPrompt CoT; as in the authors' code, an answer in the wrong format is re-asked once with
    temperature + 0.4. Entries are numbered (1)..(N) inside each call."""
    flags, usage, fails = {}, {}, 0
    temp = 0.5 if a.temperature is None else a.temperature   # paper: 0.5

    async def one(s):
        nonlocal fails
        batch = logs[s:s + a.batch]
        n = len(batch)
        prompt = (tmpl.replace("{n}", str(n))
                  .replace("{entries}", "\n".join(f"({i}) {common.raw_msg(l['message'])}"
                                                  for i, l in enumerate(batch, 1)))
                  .replace("{format}", "\n".join(f"({i}) x-y" for i in range(1, n + 1))))
        res = None
        for t in (temp, temp + 0.4):
            async with sem:
                r = await client.chat(model=model, temperature=t, messages=[{"role": "user", "content": prompt}])
            add_usage(usage.setdefault(common.block_of(s), {}), r.get("usage", {}))
            res = parse_logprompt(r.get("content"), n)
            if res is not None and len(res) >= n // 2:
                break
        if res is None:
            fails += 1
            return
        for i, ab in res.items():
            if ab:
                flags[int(batch[i - 1]["log_id"])] = -1

    await asyncio.gather(*[one(s) for s in range(0, len(logs), a.batch)])
    return flags, usage, {"parse_fail": fails, "batches": (len(logs) + a.batch - 1) // a.batch}


# --------------------------------------------------------------------------- RAGLog
class NormalStore:
    def __init__(self, cfg, a):
        c = common.train_cache()  # builds normal_texts.json if missing
        with open(os.path.join(common.CACHE, "normal_texts.json"), encoding="utf-8") as f:
            texts = [t for t, _n in json.load(f)]
        texts = texts[: a.normal_db] if a.normal_db else texts
        self.texts = texts
        self.emb = make_embedder(cfg.get("embedding", {}))
        tag = re.sub(r"\W+", "_", str(cfg.get("embedding", {}).get("model", cfg.get("embedding", {}).get("provider"))))
        path = os.path.join(common.CACHE, f"normal_emb_{tag}_{len(texts)}.npy")
        if os.path.exists(path):
            self.m = np.load(path)
        else:
            rows = []
            for s in range(0, len(texts), 64):
                rows.append(np.asarray(self._embed(texts[s:s + 64], False), dtype=np.float32))
            self.m = self._norm(np.concatenate(rows))
            np.save(path, self.m)
        del c

    def _embed(self, t, q):
        try:
            return self.emb.embed(t, query=q)
        except TypeError:
            return self.emb.embed(t)

    @staticmethod
    def _norm(m):
        return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)

    def topk(self, queries: list[str], k: int) -> list[list[str]]:
        out = []
        for s in range(0, len(queries), 64):
            q = self._norm(np.asarray(self._embed(queries[s:s + 64], True), dtype=np.float32))
            for row in q @ self.m.T:
                out.append([self.texts[i] for i in np.argsort(-row)[:k]])
        return out


def parse_raglog(text: str) -> bool | None:
    """'normal' / 'abnormal' answer (JSON {"label": ...} tolerated) -> is_abnormal; None if neither."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    try:
        text = str(parse_obj(text).get("label", text))
    except (ValueError, TypeError, AttributeError):
        pass
    m = re.search(r"\b(abnormal|anomalous|anomaly|normal)\b", text, re.I)
    return None if m is None else not m.group(1).lower().startswith("normal")


async def raglog_segment(client, model, logs, a, sem, tmpl, store, verdict_cache):
    usage, fails = {}, 0
    first = {}
    for i, l in enumerate(logs):
        first.setdefault(common.test_key(l["message"]), i)
    todo = [k for k in first if k not in verdict_cache]
    queries = [common.raw_msg(logs[first[k]]["message"]) for k in todo]
    examples = await asyncio.to_thread(store.topk, queries, a.k) if todo else []

    async def one(key, q, ex):
        nonlocal fails
        p = tmpl.replace("{examples}", "\n".join(ex)).replace("{query}", q)
        temp = 0.1 if a.temperature is None else a.temperature   # paper: 0.1
        async with sem:
            r = await client.chat(model=model, temperature=temp, messages=[{"role": "user", "content": p}])
        add_usage(usage.setdefault(common.block_of(first[key]), {}), r.get("usage", {}))
        verdict_cache[key] = parse_raglog(r.get("content"))
        if verdict_cache[key] is None:
            fails += 1
            verdict_cache[key] = False

    await asyncio.gather(*[one(k, q, ex) for k, q, ex in zip(todo, queries, examples)])
    flags = {int(l["log_id"]): -1 for l in logs if verdict_cache.get(common.test_key(l["message"]))}
    return flags, usage, {"parse_fail": fails, "new_queries": len(todo), "unique_keys": len(first)}


# --------------------------------------------------------------------------- main
async def main_async(a):
    with open(a.config, encoding="utf-8") as f:
        cfg = json.load(f)
    mock = cfg.get("api", {}).get("provider", "") == "mock"
    client = Stub() if mock else make_client(cfg)
    sem = asyncio.Semaphore(int(cfg.get("concurrency", 8)))
    segs = common.load_segments(a.segments_dir, limit=a.limit_segments)
    run_dir = os.path.join(a.runs_dir, a.run_name)
    methods = ["logprompt", "raglog"] if a.method == "all" else [a.method]
    for meth in methods:
        tmpl = load_prompt(f"{meth}.txt")
        try:
            store = NormalStore(cfg, a) if meth == "raglog" else None
        except requests.RequestException as e:
            print(f"[{meth}] embedding API error while building the normal-log store, skipped: {str(e)[:150]}")
            continue
        for model in cfg["models"]:
            t0, tot, failed, verdicts = time.time(), {}, 0, {}
            for name, logs in segs:
                out = os.path.join(run_dir, meth, model.replace("/", "_").replace(":", "_"),
                                   common.PARAM_SET, f"rep{a.rep}", name)
                if os.path.exists(os.path.join(out, "block_0000.json")):
                    continue
                try:
                    if meth == "logprompt":
                        flags, usage, info = await logprompt_segment(client, model, logs, a, sem, tmpl)
                    else:
                        flags, usage, info = await raglog_segment(client, model, logs, a, sem, tmpl, store, verdicts)
                except (LLMError, requests.RequestException) as e:   # infra error: do not write, retry on next run
                    failed += 1
                    print(f"  {meth} {model} {name}: API error, not saved ({str(e)[:120]})")
                    continue
                common.write_run(run_dir, meth, model, name, logs, flags, usage, rep=a.rep, extra={"info": info})
                for u in usage.values():
                    for k, v in u.items():
                        tot[k] = tot.get(k, 0) + v
                print(f"  {meth} {model} {name}: flagged {len(flags)} {info}")
            common.save_run_meta(run_dir, f"{meth}_{model.replace('/', '_')}_rep{a.rep}",
                                 {"method": meth, "model": model, "usage_this_run": tot, "failed_segments": failed,
                                  "seconds": round(time.time() - t0, 1), "batch": a.batch, "k": a.k,
                                  "normal_db": a.normal_db, "temperature": a.temperature})
            print(f"[{meth} | {model}] done, FAILED segments={failed} (rerun to retry), usage={tot}")
    print(f"score: python ../framework/analyze.py {run_dir} {a.segments_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--method", default="all", choices=["logprompt", "raglog", "all"])
    ap.add_argument("--segments_dir", default=common.DEFAULT_SEGMENTS)
    ap.add_argument("--runs_dir", default=common.DEFAULT_RUNS)
    ap.add_argument("--run_name", default="baselines")
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--limit_segments", type=int)
    ap.add_argument("--batch", type=int, default=20, help="LogPrompt entries per call")
    ap.add_argument("--k", type=int, default=5, help="RAGLog retrieved normal examples")
    ap.add_argument("--normal_db", type=int, default=0,
                    help="RAGLog: most frequent distinct normal training entries stored (0 = all, ~20K)")
    ap.add_argument("--temperature", type=float, default=None,
                    help="default = the papers' values: LogPrompt 0.5 (+0.4 on a format retry), RAGLog 0.1")
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()

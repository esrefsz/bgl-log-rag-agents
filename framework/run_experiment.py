"""Experiment runner: variants (ablations) x models x parameter sets x repeats x segments.

Usage:
  python run_experiment.py config.json [--run_name NAME] [--limit_segments N] [--limit_blocks N]

Output layout (one JSON per block, resumable - existing files are skipped):
  <output_dir>/<run_name>/<variant>/<model>/<param_set>/rep<r>/<segment>/block_<i>.json
plus <output_dir>/<run_name>/run_config.json (fully resolved config + KB stats).
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import json
import os
import re
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agentic_rag import LogEntry, process_block, split_into_blocks  # noqa: E402
from llm import make_client  # noqa: E402
from retrieval import KnowledgeBase, make_embedder  # noqa: E402


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def resolve(path: str, cfg_dir: str) -> str:
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(cfg_dir, path))


def safe(name: str) -> str:
    return re.sub(r'[\\/:*?"<>|]', "_", name)


def load_segments(seg_dir: str, which) -> list[tuple[str, list[LogEntry]]]:
    names = sorted(d for d in os.listdir(seg_dir)
                   if os.path.isfile(os.path.join(seg_dir, d, "logs.json")))
    if which not in (None, "all"):
        names = [n for n in names if n in set(which)]
    out = []
    for n in names:
        with open(os.path.join(seg_dir, n, "logs.json"), encoding="utf-8") as f:
            raw = json.load(f)
        out.append((n, [LogEntry(int(r["log_id"]), str(r.get("timestamp", "")),
                                 str(r.get("severity", "")), str(r.get("message", ""))) for r in raw]))
    return out


def result_to_json(res, seg: str, block_idx: int, elapsed: float) -> dict:
    return {
        "segment": seg, "block_index": block_idx, "block_range": list(res.block_range),
        "decision": res.decision, "confidence": res.confidence,
        "faults": [f.to_dict() for f in res.faults],
        "agent_union": [f.to_dict() for f in res.agent_union],
        "overruled_agents": res.overruled_agents, "pruned": res.pruned,
        "fallback_used": res.fallback_used, "n_sub_agents": res.n_sub_agents,
        "orchestrator_rounds": res.orchestrator_rounds,
        "n_tool_calls": len(res.tool_calls), "tool_calls": res.tool_calls,
        "sub_decisions": res.sub_decisions, "reasoning": res.reasoning,
        "usage": res.usage, "elapsed_s": round(elapsed, 2),
    }


async def run_segment(client, kb, cfg, model, seg_name, logs, out_dir, sem, valid_ids,
                      limit_blocks=None) -> tuple[int, int]:
    by_id = {l.log_id: l for l in logs}
    blocks = split_into_blocks(logs, cfg["window"]["block_size"])
    if limit_blocks:
        blocks = blocks[:limit_blocks]
    os.makedirs(out_dir, exist_ok=True)
    done = skipped = 0
    failed = 0

    async def one(idx, start, blk):
        nonlocal done, skipped
        path = os.path.join(out_dir, f"block_{idx:04d}.json")
        if os.path.exists(path):
            skipped += 1
            return
        t0 = time.time()
        nonlocal failed
        res = await process_block(client, blk, logs, start, kb, by_id, cfg, model, valid_ids, sem)
        if res.infra_error:
            # API/transport failure: NOT a model decision. Do not save; log and retry on next run.
            failed += 1
            with open(os.path.join(out_dir, "_infra_errors.log"), "a", encoding="utf-8") as f:
                f.write(f"{datetime.now().isoformat()} block {idx}: {res.infra_error}\n")
            return
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(result_to_json(res, seg_name, idx, time.time() - t0), f, ensure_ascii=False, indent=1)
        os.replace(tmp, path)
        done += 1

    await asyncio.gather(*[one(i, s, b) for i, (s, b) in enumerate(blocks)])
    return done, skipped, failed


async def main_async(args):
    cfg_path = os.path.abspath(args.config)
    cfg_dir = os.path.dirname(cfg_path)
    with open(cfg_path, encoding="utf-8") as f:
        base = json.load(f)

    seg_dir = resolve(base["data"]["segments_dir"], cfg_dir)
    kb_dir = resolve(base["kb"]["dir"], cfg_dir)
    out_root = resolve(base.get("output_dir", "runs"), cfg_dir)
    run_name = args.run_name or base.get("run_name") or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(out_root, run_name)
    os.makedirs(run_dir, exist_ok=True)

    segments = load_segments(seg_dir, base["data"].get("segments", "all"))
    if args.limit_segments:
        segments = segments[: args.limit_segments]
    kb = KnowledgeBase.from_dir(kb_dir, make_embedder(base.get("embedding", {})),
                                int(base["kb"].get("max_chunk", 2500)))
    valid_ids = {c.fault_id for c in kb.chunks if c.fault_id is not None}
    print(f"KB: {kb.stats()} | segments: {len(segments)} | logs: {sum(len(l) for _, l in segments)}")

    variants = base.get("variants") or [{"name": "full"}]
    with open(os.path.join(run_dir, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump({"config": base, "config_path": cfg_path, "kb_stats": kb.stats(),
                   "segments": [s for s, _ in segments], "started": datetime.now().isoformat()},
                  f, ensure_ascii=False, indent=1)

    client = make_client(base)
    sem = asyncio.Semaphore(int(base.get("concurrency", 8)))
    for var in variants:
        vcfg = deep_merge(base, {k: v for k, v in var.items() if k != "name"})
        for model in vcfg["models"]:
            for pset in vcfg["param_sets"]:
                cfg = deep_merge(vcfg, {"window": {k: pset[k] for k in
                                                   ("block_size", "window_size", "stride", "boundary_overlap")
                                                   if k in pset}})
                for rep in range(int(cfg.get("repeats", 1))):
                    t0 = time.time()
                    tot_done = tot_skip = tot_fail = 0
                    for seg_name, logs in segments:
                        out_dir = os.path.join(run_dir, safe(var["name"]), safe(model), safe(pset["name"]),
                                               f"rep{rep}", seg_name)
                        d, s, fl = await run_segment(client, kb, cfg, model, seg_name, logs, out_dir, sem,
                                                     valid_ids, args.limit_blocks)
                        tot_done += d
                        tot_skip += s
                        tot_fail += fl
                    print(f"[{var['name']} | {model} | {pset['name']} | rep{rep}] "
                          f"blocks done={tot_done} skipped={tot_skip} FAILED={tot_fail} "
                          f"in {time.time() - t0:.1f}s")
                    if tot_fail:
                        print("  -> failed blocks were NOT saved (API errors); rerun the same command to retry them.")
    print(f"Run directory: {run_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--run_name")
    ap.add_argument("--limit_segments", type=int)
    ap.add_argument("--limit_blocks", type=int)
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()

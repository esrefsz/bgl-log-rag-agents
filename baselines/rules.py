"""Rule baselines (typed, no LLM). Answer the reviewer question "is this just pattern matching?".

  kb_match     : matches each test log against the SAME signatures the knowledge base was
                 written from (bgl/train_templates.json, training region only). No
                 negative examples: every line whose masked message equals a category
                 signature (and whose type/component fits the category) is flagged.
  train_lookup : supervised template lookup. For every training-region template key
                 (type + component + masked message) the majority label is learned; a test
                 log gets that label (unseen key -> normal). Uses training LABELS, i.e. the
                 information an LLM-based method does not get.

Both produce typed faults, grouped into events with the same gap rule as the ground truth.

Usage: python rules.py [--method kb_match|train_lookup|all] [--run_name baselines]
"""
from __future__ import annotations

import argparse
import json
import os
import time

import common


def kb_signatures(seg_dir: str) -> dict[str, list[tuple[int, set[str]]]]:
    """masked message -> [(fault_id, {"TYPE COMP", ...}), ...] from the KB source templates."""
    kmap = common.category_map(seg_dir)
    with open(os.path.join(common.ROOT, "bgl", "train_templates.json"), encoding="utf-8") as f:
        src = json.load(f)["categories"]
    sig: dict[str, list] = {}
    for cat, d in src.items():
        tcs = {" ".join(k.split()[:2]) for k in d["type_component_level"]}   # "TYPE COMP"
        for s in d["templates"]:
            sig.setdefault(s["template"], []).append((kmap[cat], tcs, d["train_alerts"]))
    return sig


def run_kb_match(segments, seg_dir):
    sig = kb_signatures(seg_dir)
    out = {}
    for name, logs in segments:
        flags = {}
        for l in logs:
            _node, typ, comp, msg = common.split_text(l["message"])
            cands = sig.get(common.mask(msg), [])
            fit = [c for c in cands if f"{typ} {comp}" in c[1]] or []
            if fit:
                flags[int(l["log_id"])] = max(fit, key=lambda c: c[2])[0]
        out[name] = flags
    return out


def run_train_lookup(segments, seg_dir):
    kmap = common.category_map(seg_dir)
    keys = common.train_cache()["keys"]
    rule = {}
    for k, v in keys.items():
        lab, n = max(v["labels"].items(), key=lambda kv: kv[1])
        if lab != "-":
            rule[k] = kmap[lab]
    out = {}
    for name, logs in segments:
        out[name] = {int(l["log_id"]): rule[k] for l in logs if (k := common.test_key(l["message"])) in rule}
    return out


METHODS = {"kb_match": run_kb_match, "train_lookup": run_train_lookup}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="all", choices=list(METHODS) + ["all"])
    ap.add_argument("--segments_dir", default=common.DEFAULT_SEGMENTS)
    ap.add_argument("--runs_dir", default=common.DEFAULT_RUNS)
    ap.add_argument("--run_name", default="baselines")
    a = ap.parse_args()
    segs = common.load_segments(a.segments_dir)
    run_dir = os.path.join(a.runs_dir, a.run_name)
    for m in (METHODS if a.method == "all" else [a.method]):
        t0 = time.time()
        res = METHODS[m](segs, a.segments_dir)
        for name, logs in segs:
            common.write_run(run_dir, m, "rule", name, logs, res[name])
        common.save_run_meta(run_dir, m, {"method": m, "flagged_logs": sum(len(v) for v in res.values()),
                                          "seconds": round(time.time() - t0, 1)})
        print(f"{m}: flagged {sum(len(v) for v in res.values())} logs in {len(segs)} segments")
    print(f"score: python ../framework/analyze.py {run_dir} {a.segments_dir}")


if __name__ == "__main__":
    main()

"""Bridge for baselines that must be run with their authors' own code (e.g. LogLLM, LogBERT,
NeuralLog: they need GPU fine-tuning and cannot be reproduced through a chat API).

  export : writes the SAME train/test split as all other experiments as 100-log windows
           python external.py export [--stride 100] [--out ../runs/external_data]
           -> train.jsonl (training region, label = any alert in window)
              test.jsonl  (test cut windows, aligned with analyze.py Bin windows)
              one JSON per line: {"split","window_id","segment","start_log","logs":[...],"label"}
           Adapt these files to the input format of the external tool.
  import : turns the external tool's window predictions into the common run layout so that
           framework/analyze.py scores them exactly like every other method
           python external.py import preds.csv --method logllm [--model name] [--run_name baselines]
           preds.csv columns: window_id,pred   (pred 1 = anomalous)  — window_id from test.jsonl
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import common

WIN = 100


def export(a):
    os.makedirs(a.out, exist_ok=True)
    n_tr = n_te = 0
    with open(os.path.join(a.out, "train.jsonl"), "w", encoding="utf-8") as f:
        buf, labs, start = [], [], 1
        for i, lab, _key, text in common.iter_train(a.bgl):
            buf.append(text)
            labs.append(lab != "-")
            if len(buf) == WIN:
                f.write(json.dumps({"split": "train", "window_id": f"train_{start}", "segment": "train",
                                    "start_log": start, "logs": buf, "label": int(any(labs))},
                                   ensure_ascii=False) + "\n")
                n_tr += 1
                keep = WIN - a.stride
                buf, labs = (buf[-keep:], labs[-keep:]) if keep > 0 else ([], [])
                start = i - len(buf) + 1
    with open(os.path.join(a.out, "test.jsonl"), "w", encoding="utf-8") as f:
        for name, logs in common.load_segments(a.segments_dir):
            with open(os.path.join(a.segments_dir, name, "ground_truth.json"), encoding="utf-8") as g:
                gt = next(iter(json.load(g).values()))["anomalies"]
            bad = set()
            for e in gt:
                bad.update(range(e["interval"][0], e["interval"][1] + 1))
            for s in range(0, len(logs), WIN):
                w = logs[s:s + WIN]
                ids = [int(l["log_id"]) for l in w]
                f.write(json.dumps({"split": "test", "window_id": f"{name}_{ids[0]}", "segment": name,
                                    "start_log": ids[0], "logs": [l["message"] for l in w],
                                    "label": int(any(i in bad for i in ids))}, ensure_ascii=False) + "\n")
                n_te += 1
    print(f"train windows {n_tr}, test windows {n_te} -> {a.out}")


def import_preds(a):
    preds = {}
    with open(a.preds, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            preds[row["window_id"]] = int(float(row["pred"])) == 1
    run_dir = os.path.join(a.runs_dir, a.run_name)
    missing = 0
    for name, logs in common.load_segments(a.segments_dir):
        flags = {}
        for s in range(0, len(logs), WIN):
            w = logs[s:s + WIN]
            wid = f"{name}_{int(w[0]['log_id'])}"
            if wid not in preds:
                missing += 1
            elif preds[wid]:
                flags.update({int(l["log_id"]): -1 for l in w})
        common.write_run(run_dir, a.method, a.model, name, logs, flags, rep=a.rep)
    print(f"imported {len(preds)} window predictions as '{a.method}' (missing windows: {missing})")
    if missing:
        print("WARNING: missing windows were treated as normal")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--bgl", default=common.DEFAULT_BGL)
    e.add_argument("--segments_dir", default=common.DEFAULT_SEGMENTS)
    e.add_argument("--stride", type=int, default=WIN)
    e.add_argument("--out", default=os.path.join(common.DEFAULT_RUNS, "external_data"))
    i = sub.add_parser("import")
    i.add_argument("preds")
    i.add_argument("--method", required=True)
    i.add_argument("--model", default="external")
    i.add_argument("--rep", type=int, default=0)
    i.add_argument("--segments_dir", default=common.DEFAULT_SEGMENTS)
    i.add_argument("--runs_dir", default=common.DEFAULT_RUNS)
    i.add_argument("--run_name", default="baselines")
    a = ap.parse_args()
    export(a) if a.cmd == "export" else import_preds(a)


if __name__ == "__main__":
    main()

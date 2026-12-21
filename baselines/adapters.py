"""Converters between external.py's window export and the input/output formats of the authors'
code for LogLLM (github.com/guanwei49/LogLLM) and LogBERT (github.com/HelenGuohx/logbert).
Formats checked against LogLLM d1105da and LogBERT a845e61.

  python external.py export                            # -> ../runs/external_data/{train,test}.jsonl
  python adapters.py logllm  [--data ../runs/external_data] [--out ../runs/external_data/logllm]
  python adapters.py logbert [--data ../runs/external_data] [--out ../runs/external_data/logbert]
  python adapters.py logbert_threshold --valid valid_scores.csv --test test_scores.csv --out preds.csv
  python external.py import preds.csv --method logllm|logbert --model <name> [--rep N]

LogLLM  train.csv / test.csv: columns Content (the 100 message bodies joined with ' ;-; ', i.e.
        the BGL Content field only, no node/type/component; LogLLM masks numbers itself), Label
        (0/1), window_id (extra, ignored by LogLLM). Their released ft_model_BGL was trained on BGL
        lines <= 3,775,127, i.e. inside our training region, so it may be evaluated on our test.csv
        without retraining. eval.py only prints metrics: dump the
        per-window predictions after `preds` is computed -> preds.csv.
LogBERT one window per line, space-separated event ids. Event id = md5(masked template)[:8] of
        our common.template_key (regex masking of numbers/hex/IPs, as Drain's preprocessing does;
        we do not run Drain so that no test line influences the template set).
        Files: train (normal windows of the first 90 % of the training region), valid_normal /
        valid_abnormal (last 10 % of the training region), test_normal / test_abnormal (our test
        cut), each with a parallel *.ids file of window ids. LogBERT's own predict_log.py picks
        the threshold on TEST labels; we instead choose seq_th on the validation files
        (logbert_threshold) and apply it to the test windows.

Changes needed in the authors' code:
  LogLLM  set the paths in train.py / eval.py; in eval.py, after `preds` is computed, add
          pd.DataFrame({'window_id': pd.read_csv(data_path)['window_id'], 'pred': preds}).to_csv('preds.csv', index=False)
  LogBERT copy the files to ../output/bgl/. In bert_pytorch/predict_log.py, generate_test sorts the
          sequences by length: use np.argsort(..., kind='stable') and keep the index so that the rows
          still match the .ids files. Write window_id,label,undetected,masked per window for the
          validation and test files instead of calling find_best_threshold.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os

import common

SEP = " ;-; "


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def body(message: str) -> str:
    """'node type component msg' -> msg (BGL Content field)."""
    return common.split_text(message)[3]


def event_id(message: str) -> str:
    return hashlib.md5(common.test_key(message).encode("utf-8")).hexdigest()[:8]


def logllm(a):
    os.makedirs(a.out, exist_ok=True)
    for split in ("train", "test"):
        n = bad = 0
        with open(os.path.join(a.out, f"{split}.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["Content", "Label", "window_id"])
            for r in read_jsonl(os.path.join(a.data, f"{split}.jsonl")):
                msgs = [body(m).replace(SEP, " ; ") for m in r["logs"]]
                bad += sum(SEP in body(m) for m in r["logs"])
                w.writerow([SEP.join(msgs), int(r["label"]), r["window_id"]])
                n += 1
        print(f"logllm {split}.csv: {n} windows" + (f" ({bad} messages contained the separator, replaced)" if bad else ""))


def logbert(a):
    os.makedirs(a.out, exist_ok=True)
    train = list(read_jsonl(os.path.join(a.data, "train.jsonl")))
    cut = int(len(train) * (1 - a.valid_frac))
    groups = {"train": [], "valid_normal": [], "valid_abnormal": [], "test_normal": [], "test_abnormal": []}
    for i, r in enumerate(train):
        if i < cut:
            if not r["label"]:
                groups["train"].append(r)
        else:
            groups["valid_abnormal" if r["label"] else "valid_normal"].append(r)
    for r in read_jsonl(os.path.join(a.data, "test.jsonl")):
        groups["test_abnormal" if r["label"] else "test_normal"].append(r)
    for name, rows in groups.items():
        with open(os.path.join(a.out, name), "w", encoding="utf-8") as f, \
                open(os.path.join(a.out, name + ".ids"), "w", encoding="utf-8") as g:
            for r in rows:
                f.write(" ".join(event_id(m) for m in r["logs"]) + " \n")
                g.write(r["window_id"] + "\n")
        print(f"logbert {name}: {len(rows)} windows")


def _scores(path):
    """CSV window_id,label,undetected,masked (dumped from LogBERT's predict_log.py)."""
    with open(path, encoding="utf-8") as f:
        return [(r["window_id"], int(r["label"]), float(r["undetected"]), float(r["masked"]))
                for r in csv.DictReader(f)]


def _f1(rows, th):
    tp = sum(1 for _w, y, u, m in rows if y and u > m * th)
    fp = sum(1 for _w, y, u, m in rows if not y and u > m * th)
    fn = sum(1 for _w, y, u, m in rows if y and not u > m * th)
    return 2 * tp / max(2 * tp + fp + fn, 1)


def logbert_threshold(a):
    valid, test = _scores(a.valid), _scores(a.test)
    grid = [i / 100 for i in range(0, 100)]
    th = max(grid, key=lambda t: (_f1(valid, t), -t))
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["window_id", "pred"])
        for wid, _y, u, m in test:
            w.writerow([wid, int(u > m * th)])
    print(f"seq_th={th:.2f} (validation F1 {_f1(valid, th):.3f}); test windows {len(test)} -> {a.out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = os.path.join(common.DEFAULT_RUNS, "external_data")
    p = sub.add_parser("logllm")
    p.add_argument("--data", default=d)
    p.add_argument("--out", default=os.path.join(d, "logllm"))
    p = sub.add_parser("logbert")
    p.add_argument("--data", default=d)
    p.add_argument("--out", default=os.path.join(d, "logbert"))
    p.add_argument("--valid_frac", type=float, default=0.1)
    p = sub.add_parser("logbert_threshold")
    p.add_argument("--valid", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--out", default="preds.csv")
    a = ap.parse_args()
    {"logllm": logllm, "logbert": logbert, "logbert_threshold": logbert_threshold}[a.cmd](a)


if __name__ == "__main__":
    main()

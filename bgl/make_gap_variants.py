"""Event-definition sensitivity: rebuild the ground truth of an existing test cut with a
different `gap` (max. line distance between two same-category alerts of one event).

The logs (and therefore every run's predictions) stay identical; only ground_truth.json
changes, so an existing run directory can be re-scored without new LLM calls:

  python -I make_gap_variants.py ../data/BGL/BGL.log ../data/bgl_test_v1 --gaps 1 5 20
  python ../framework/analyze.py ../runs/exp1 ../data/bgl_test_v1_gap1  --out_prefix ../runs/exp1/results_gap1
  python ../framework/analyze.py ../runs/exp1 ../data/bgl_test_v1_gap20 --out_prefix ../runs/exp1/results_gap20

Output: <segments_dir>_gap<G>/seg_XXX/{ground_truth.json, logs.json} + category_map.json.
gap=5 must reproduce the original ground truth exactly (checked and reported).
Labels are read from BGL.log at the `bgl_line` of every log; nothing from the
test region is written anywhere except these ground-truth files.
"""
from __future__ import annotations

import argparse
import json
import os
import importlib.util
import shutil

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("make_bgl_gt", os.path.join(_HERE, "make_bgl_gt.py"))
_mg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mg)
group_events = _mg.group_events


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bgl_log")
    ap.add_argument("segments_dir")
    ap.add_argument("--gaps", type=int, nargs="+", default=[1, 5, 20])
    a = ap.parse_args()

    with open(os.path.join(a.segments_dir, "category_map.json"), encoding="utf-8") as f:
        kmap = json.load(f)
    segs = sorted(d for d in os.listdir(a.segments_dir) if d.startswith("seg_"))
    seg_logs = {}
    need = {}
    for s in segs:
        with open(os.path.join(a.segments_dir, s, "logs.json"), encoding="utf-8") as f:
            logs = json.load(f)
        seg_logs[s] = logs
        for l in logs:
            need[int(l["bgl_line"])] = None

    hi = max(need)
    with open(a.bgl_log, encoding="utf-8", errors="replace") as f:
        for ln, line in enumerate(f, 1):
            if ln in need:
                need[ln] = line.split(" ", 1)[0]
            if ln >= hi:
                break

    for g in a.gaps:
        out = a.segments_dir.rstrip("/\\") + f"_gap{g}"
        os.makedirs(out, exist_ok=True)
        shutil.copy(os.path.join(a.segments_dir, "category_map.json"), out)
        n_ev, same = 0, True
        for s in segs:
            alerts = [(int(l["log_id"]), need[int(l["bgl_line"])]) for l in seg_logs[s]
                      if need[int(l["bgl_line"])] != "-"]
            ev = group_events(alerts, g)
            anomalies = [{"fault_id": kmap[c], "category": c, "interval": [b, e], "n_alert": m}
                         for c, b, e, m in ev]
            n_ev += len(anomalies)
            d = os.path.join(out, s)
            os.makedirs(d, exist_ok=True)
            shutil.copy(os.path.join(a.segments_dir, s, "logs.json"), d)
            with open(os.path.join(d, "ground_truth.json"), "w", encoding="utf-8") as f:
                json.dump({"BGL": {"anomalies": anomalies}}, f, ensure_ascii=False, indent=1)
            with open(os.path.join(a.segments_dir, s, "ground_truth.json"), encoding="utf-8") as f:
                orig = next(iter(json.load(f).values()))["anomalies"]
            same &= orig == anomalies
        note = f" (identical to {a.segments_dir}: {same})"
        print(f"gap={g}: {n_ev} events -> {out}{note}")


if __name__ == "__main__":
    main()

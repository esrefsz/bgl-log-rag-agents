"""Template-drift tags for the ground-truth events of a test cut.

An event is tagged "unseen_template" if the template key (type, component, masked message;
common.template_key) of its first alert record never occurs in the TRAINING region,
otherwise "seen_template". analyze.py --event_tags then reports event recall per tag for
every method, i.e. how methods behave on fault wordings they could not have learned.

  python drift_tags.py [--segments_dir ../data/bgl_test_v1] [--out ../runs/drift_tags.csv]
  python ../framework/analyze.py ../runs/exp1 ../data/bgl_test_v1 --event_tags ../runs/drift_tags.csv
Needs BGL.log once (training keys are cached in cache/keys.json).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter

import common


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments_dir", default=common.DEFAULT_SEGMENTS)
    ap.add_argument("--bgl", default=common.DEFAULT_BGL)
    ap.add_argument("--out", default=os.path.join(common.DEFAULT_RUNS, "drift_tags.csv"))
    a = ap.parse_args()
    keys = common.train_cache(a.bgl)["keys"]
    rows, cnt = [], Counter()
    for name, logs in common.load_segments(a.segments_dir):
        msg = {int(l["log_id"]): l["message"] for l in logs}
        with open(os.path.join(a.segments_dir, name, "ground_truth.json"), encoding="utf-8") as f:
            gt = next(iter(json.load(f).values()))["anomalies"]
        for e in gt:
            b, en = e["interval"]
            tag = "seen_template" if common.test_key(msg[b]) in keys else "unseen_template"
            rows.append({"seg": name, "start": b, "end": en, "tag": tag, "category": e["category"]})
            cnt[tag] += 1
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["seg", "start", "end", "tag", "category"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} events: {dict(cnt)} -> {a.out}")


if __name__ == "__main__":
    main()

"""Draw the test cut (or the validation cut) from BGL.log.

  python select_segments.py <BGL.log> ../data/bgl_test_v1
  python select_segments.py <BGL.log> ../data/bgl_val_v1 --region val --n_alert 6 --n_clean 2

1. The last 20 % of the log is the test region. The validation cut comes from the last 5 % of the
   log's training region instead and never touches the test region.
2. The region is divided into non-overlapping segments of --seg_len records.
3. Segments are picked greedily until every alert category of the region is covered. The segment
   with the most new categories wins; ties go to the one with fewer alerts.
4. Random segments with alerts are added until there are --n_alert of them. Segments in which more
   than --max_alert_ratio of the records are alerts are not used here.
5. --n_clean segments without any alert are added to measure false alarms.
The selection is deterministic for a given --seed.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter

from make_bgl_gt import build_category_map, write_segment


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bgl_log")
    ap.add_argument("out_dir")
    ap.add_argument("--seg_len", type=int, default=2000)
    ap.add_argument("--n_alert", type=int, default=12)
    ap.add_argument("--n_clean", type=int, default=4)
    ap.add_argument("--gap", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test_ratio", type=float, default=0.2)
    ap.add_argument("--max_alert_ratio", type=float, default=0.5)
    ap.add_argument("--region", choices=["test", "val"], default="test")
    ap.add_argument("--val_ratio", type=float, default=0.05)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    with open(a.bgl_log, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
    n = len(lines)
    test_start = int(n * (1 - a.test_ratio)) + 1       # 1-based
    if a.region == "val":
        first, last = int(n * (1 - a.test_ratio - a.val_ratio)) + 1, test_start - 1
    else:
        first, last = test_start, n
    cmap = build_category_map(a.bgl_log)

    segs = []
    for s in range(first, last - a.seg_len + 2, a.seg_len):
        cats = Counter(line.split(" ", 1)[0] for line in lines[s - 1:s - 1 + a.seg_len])
        cats.pop("-", None)
        segs.append({"start": s, "end": s + a.seg_len - 1, "cats": cats, "n_alert": sum(cats.values())})
    all_cats = set().union(*(s["cats"] for s in segs))

    chosen: list[int] = []
    covered: set[str] = set()
    while covered != all_cats:
        best = None
        for i, sg in enumerate(segs):
            new = len(set(sg["cats"]) - covered)
            if i in chosen or new == 0:
                continue
            key = (new, -sg["n_alert"])
            if best is None or key > best[0]:
                best = (key, i)
        if best is None:
            break
        chosen.append(best[1])
        covered |= set(segs[best[1]]["cats"])
    n_cover = len(chosen)

    pool = [i for i, sg in enumerate(segs) if i not in chosen and sg["n_alert"] > 0
            and sg["n_alert"] / a.seg_len <= a.max_alert_ratio]
    rng.shuffle(pool)
    while len(chosen) < a.n_alert and pool:
        chosen.append(pool.pop())
    clean = [i for i, sg in enumerate(segs) if sg["n_alert"] == 0]
    rng.shuffle(clean)
    chosen += clean[: a.n_clean]
    reason = {i: "coverage" if k < n_cover else ("alert" if segs[i]["n_alert"] else "clean")
              for k, i in enumerate(chosen)}
    chosen.sort(key=lambda i: segs[i]["start"])

    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "category_map.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(cmap, f, ensure_ascii=False, indent=1)
    rows, total = [], Counter()
    for k, i in enumerate(chosen):
        sg, name = segs[i], f"seg_{k:03d}"
        alerts, events = write_segment(os.path.join(a.out_dir, name), lines[sg["start"] - 1:sg["end"]],
                                       sg["start"], cmap, a.gap)
        cats = Counter(e[0] for e in events)
        total.update(cats)
        rows.append({"seg": name, "bgl_lines": [sg["start"], sg["end"]], "selected_as": reason[i],
                     "alert_lines": sg["n_alert"], "events": len(events),
                     "categories": dict(cats.most_common()),
                     "alert_windows_100": len({(x - 1) // 100 for x, _ in alerts})})
        print(name, rows[-1]["bgl_lines"], reason[i], "events:", len(events))

    manifest = {
        "parameters": {k: v for k, v in vars(a).items() if k not in ("bgl_log", "out_dir")},
        "total_lines": n, "test_region_start": test_start, "region": [first, last],
        "candidate_segments": len(segs), "region_categories": sorted(all_cats),
        "selected_segments": len(chosen), "total_logs": len(chosen) * a.seg_len,
        "total_events": sum(total.values()), "covered_categories": len(total),
        "events_per_category": dict(total.most_common()), "segments": rows,
    }
    with open(os.path.join(a.out_dir, "manifest.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

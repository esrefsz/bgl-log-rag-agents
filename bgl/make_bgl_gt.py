"""Turn a line range of BGL.log into framework input and ground truth.

  python make_bgl_gt.py <BGL.log> <out_dir> --start S --end E [--gap G]

--start/--end are 1-based, inclusive line numbers. Two alerts of the same category belong to
the same event if they are at most --gap lines apart.

Written to <out_dir>:
  logs.json          [{"log_id", "bgl_line", "timestamp", "severity", "message"}], without the label
  ground_truth.json  {"BGL": {"anomalies": [{"fault_id", "category", "interval": [b, e], "n_alert"}]}}
  category_map.json  category -> fault id, numbered by frequency in the whole log
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter


def parse_line(line: str):
    """BGL line -> (label, time, level, text). The text never contains the label."""
    parts = line.rstrip("\n").split(" ", 9)
    if len(parts) == 9:          # empty message (34,470 lines, all normal)
        parts.append("")
    if len(parts) < 10:
        return (parts[0] if parts else "-"), "", "UNKNOWN", " ".join(parts[1:])
    label, _ts, _date, node, time_s, _node2, typ, comp, level, msg = parts
    return label, time_s, level, f"{node} {typ} {comp} {msg}"


def build_category_map(path: str) -> dict[str, int]:
    """Number the alert categories by decreasing frequency (ties: alphabetical)."""
    c = Counter()
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            label = line.split(" ", 1)[0]
            if label != "-":
                c[label] += 1
    ranked = sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))
    return {k: i + 1 for i, (k, _) in enumerate(ranked)}


def group_events(alerts: list[tuple[int, str]], gap: int):
    """[(log_id, category)] -> [(category, first, last, number of alerts)]"""
    current: dict[str, list[int]] = {}
    out = []
    for idx, cat in alerts:
        cur = current.get(cat)
        if cur is not None and idx - cur[1] <= gap:
            cur[1] = idx
            cur[2] += 1
        else:
            if cur is not None:
                out.append((cat, *cur))
            current[cat] = [idx, idx, 1]
    out += [(cat, *cur) for cat, cur in current.items()]
    out.sort(key=lambda e: (e[1], e[0]))
    return out


def write_segment(out_dir: str, lines, first_line: int, cmap: dict[str, int], gap: int):
    """Write logs.json and ground_truth.json for consecutive raw lines; return (alerts, events)."""
    logs, alerts = [], []
    for log_id, line in enumerate(lines, start=1):
        label, time_s, level, text = parse_line(line)
        logs.append({"log_id": log_id, "bgl_line": first_line + log_id - 1, "timestamp": time_s,
                     "severity": level, "message": text})
        if label != "-":
            alerts.append((log_id, label))
    events = group_events(alerts, gap)
    anomalies = [{"fault_id": cmap[c], "category": c, "interval": [b, e], "n_alert": n}
                 for c, b, e, n in events]
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "logs.json"), "w", encoding="utf-8") as f:
        json.dump(logs, f, ensure_ascii=False)
    with open(os.path.join(out_dir, "ground_truth.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"BGL": {"anomalies": anomalies}}, f, ensure_ascii=False, indent=1)
    return alerts, events


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bgl_log")
    ap.add_argument("out_dir")
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--gap", type=int, default=5)
    a = ap.parse_args()

    cmap = build_category_map(a.bgl_log)
    lines = []
    with open(a.bgl_log, "r", encoding="utf-8", errors="replace") as f:
        for no, line in enumerate(f, start=1):
            if no > a.end:
                break
            if no >= a.start:
                lines.append(line)
    alerts, events = write_segment(a.out_dir, lines, a.start, cmap, a.gap)
    with open(os.path.join(a.out_dir, "category_map.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(cmap, f, ensure_ascii=False, indent=1)
    print(f"{len(lines)} records, {len(alerts)} alerts, {len(events)} events -> {a.out_dir}")


if __name__ == "__main__":
    main()

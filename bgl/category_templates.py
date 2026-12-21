"""Message templates per alert category, taken from the training region only.

  python category_templates.py <BGL.log> <out.json> [--train_ratio 0.8]

The fault definitions in kb/ were written from this output. For every template the number of
unlabelled records with the same template is reported as well, because some alert messages also
occur as normal records.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict

MASKS = [
    (re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b"), "<IP>"),
    (re.compile(r"\bR\d\d-M\d(?:-[A-Z0-9]+)*(?::[A-Z0-9-]+)?\b"), "<LOC>"),
    (re.compile(r"0x[0-9a-fA-F]+"), "<HEX>"),
    (re.compile(r"\b[0-9a-fA-F]{8}\b"), "<HEX>"),
    (re.compile(r"\b\d+\b"), "<N>"),
    (re.compile(r"/[\w./-]+"), "<PATH>"),
]


def template(msg: str) -> str:
    """Mask the variable fields of a message."""
    s = msg.strip()
    for rx, rep in MASKS:
        s = rx.sub(rep, s)
    return re.sub(r"\s+", " ", s)[:200]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bgl_log")
    ap.add_argument("out")
    ap.add_argument("--train_ratio", type=float, default=0.8)
    a = ap.parse_args()

    with open(a.bgl_log, "r", encoding="utf-8", errors="replace") as f:
        n = sum(1 for _ in f)
    last = int(n * a.train_ratio)

    templates: dict[str, Counter] = defaultdict(Counter)
    sources: dict[str, Counter] = defaultdict(Counter)
    normal: Counter = Counter()
    with open(a.bgl_log, "r", encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f, start=1):
            if i > last:
                break
            p = line.rstrip("\n").split(" ", 9)
            if len(p) == 9:
                p.append("")
            if len(p) < 10:
                continue
            label, t = p[0], template(p[9])
            if label == "-":
                normal[t] += 1
            else:
                templates[label][t] += 1
                sources[label][f"{p[6]} {p[7]} {p[8]}"] += 1

    out = {"train_last_line": last, "categories": {}}
    for cat, c in sorted(templates.items(), key=lambda kv: -sum(kv[1].values())):
        out["categories"][cat] = {
            "train_alerts": sum(c.values()),
            "type_component_level": dict(sources[cat].most_common(3)),
            "templates": [{"template": t, "count": k, "normal_with_same_template": normal.get(t, 0)}
                          for t, k in c.most_common(6)],
        }
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"{len(out['categories'])} categories from lines 1..{last} -> {a.out}")


if __name__ == "__main__":
    main()

"""One command from finished runs to paper tables and figures.

  python make_results.py --exp runs/exp1 --baselines runs/baselines [--out output]
                               [--gaps 1 5 20] [--ref full] [--ref_model MODEL] [--boot 10000]

Steps (each is also a standalone script):
  1. baselines/drift_tags.py      seen/unseen-template tag per GT event (needs BGL.log once)
  2. bgl/make_gap_variants.py ground truth for other event gaps (needs BGL.log once)
  3. framework/analyze.py           every run dir (with drift tags) + the method run per gap
  4. framework/report.py            tables.md / tables.tex (mean ± std, bootstrap CIs, ablation,
                                  explanation grounding, zero-shot, drift, gap)
  5. framework/figures.py           fig_*.pdf / .png
Steps 1-2 are skipped when their outputs exist. Run only after every run reports FAILED=0.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable


def run(args, cwd):
    print("\n$ " + " ".join(args))
    subprocess.run(args, cwd=cwd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", nargs="+", required=True, help="run dir(s) of the proposed method")
    ap.add_argument("--baselines", nargs="*", default=[], help="baseline run dir(s)")
    ap.add_argument("--segments_dir", default=os.path.join(ROOT, "data", "bgl_test_v1"))
    ap.add_argument("--bgl", default=os.path.join(ROOT, "data", "BGL", "BGL.log"))
    ap.add_argument("--gaps", type=int, nargs="*", default=[1, 5, 20])
    ap.add_argument("--out", default=os.path.join(ROOT, "output"))
    ap.add_argument("--ref", default="full")
    ap.add_argument("--ref_model", default=None)
    ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args()
    ads, bl, bg = (os.path.join(ROOT, d) for d in ("framework", "baselines", "bgl"))
    seg = os.path.abspath(a.segments_dir)
    exp = [os.path.abspath(d) for d in a.exp]
    base = [os.path.abspath(d) for d in a.baselines]
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)

    tags = os.path.join(out, "drift_tags.csv")
    if not os.path.exists(tags):
        if os.path.exists(a.bgl) or os.path.exists(os.path.join(bl, "cache", "keys.json")):
            run([PY, "drift_tags.py", "--segments_dir", seg, "--bgl", os.path.abspath(a.bgl), "--out", tags], bl)
        else:
            print("BGL.log not found: drift tags skipped (unzip data/BGL/BGL.zip)")
    gaps = [g for g in a.gaps if g != 5]
    missing = [g for g in gaps if not os.path.isdir(seg.rstrip("/\\") + f"_gap{g}")]
    if missing:
        if os.path.exists(a.bgl):
            run([PY, "-I", "make_gap_variants.py", os.path.abspath(a.bgl), seg, "--gaps", *map(str, missing)], bg)
        else:
            print("BGL.log not found: gap variants skipped")
            gaps = [g for g in gaps if g not in missing]

    prefixes = []
    for d in exp + base:
        cmd = [PY, "analyze.py", d, seg]
        if os.path.exists(tags):
            cmd += ["--event_tags", tags]
        run(cmd, ads)
        prefixes.append(os.path.join(d, "results"))
    gap_args = []
    for g in sorted(set(gaps + [5])) if len(a.gaps) > 1 else []:
        if g == 5:
            gap_args.append(f"gap5={os.path.join(exp[0], 'results')}")
            continue
        pre = os.path.join(exp[0], f"results_gap{g}")
        run([PY, "analyze.py", exp[0], seg.rstrip("/\\") + f"_gap{g}", "--out_prefix", pre], ads)
        gap_args.append(f"gap{g}={pre}")

    common = ["--results", *prefixes, "--ref", a.ref, "--out", out]
    if a.ref_model:
        common += ["--ref_model", a.ref_model]
    gap_opt = ["--gap", *gap_args] if len(gap_args) > 1 else []
    run([PY, "report.py", *common, "--segments_dir", seg, "--boot", str(a.boot), *gap_opt], ads)
    run([PY, "figures.py", *common, *gap_opt], ads)
    print(f"\nDone: {out}/tables.md, tables.tex, fig_*.pdf")


if __name__ == "__main__":
    main()

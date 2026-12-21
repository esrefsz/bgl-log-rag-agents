"""Scoring of a run directory produced by run_experiment.py.

Usage:
  python analyze.py <run_dir> <segments_dir> [--bin_window 100] [--out_prefix results]

Metrics per (variant, model, param_set, rep), then mean/std over reps:
  1. PRIMARY metric (partial-credit scheme of the IWSM-MENSURA 2026 paper):
     fractional TP/FN per GT fault (same fault_id coverage), FP = fraction of predicted
     logs not confirmed by a same-id GT fault, TN = fault-free block with no prediction.
     Each GT fault is assigned to the single block holding the largest share of its logs.
     Reported for the final output AND for the raw agent union (orchestrator contribution).
  2. EVENT metric (conventional, overlap-based): a GT fault is detected if some predicted
     interval with the same fault_id overlaps it; a predicted interval is correct if it
     overlaps a GT fault with the same id. -> event precision / recall / F1.
     Also an id-agnostic variant (detection without typing).
  3. BINARY WINDOW metric (for comparison with LogLLM / LogPrompt / RAGLog-style results):
     the evaluated log range is cut into non-overlapping windows of --bin_window records;
     a window is positive if it intersects any GT fault, predicted positive if it
     intersects any predicted fault (type ignored).
  4. Cost: LLM calls, prompt/completion tokens, tool calls, fallback rate, wall time.
  5. Explanation grounding (explain.py): are quoted evidence strings really in the logs,
     inside the reported interval, and consistent with the KB signature of the fault id.
Writes <out_prefix>_summary.csv, _per_run.csv, _per_type.csv, _per_seg.csv (raw counts per
segment, used by report.py for bootstrap significance tests) and, with --event_tags
(CSV seg,start,end,tag; e.g. baselines/drift_tags.py), _per_tag.csv (event recall per tag).
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import pandas as pd

from explain import ExplainCounter, load_kb_signatures, load_kb_text

_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_KB = os.path.join(_HERE, "..", "bgl", "kb", "bgl_fault_definitions.md")


# ---------------------------------------------------------------- GT / predictions
def _id_of(d):
    for k in ("fault_id", "anomaly_id"):
        if k in d:
            try:
                return int(d[k])
            except (TypeError, ValueError):
                return None
    return None


def _range_of(d):
    if "interval" in d:
        b, e = d["interval"]
    elif "start_log" in d:
        b, e = d["start_log"], d["end_log"]
    else:
        return None
    b, e = int(b), int(e)
    return (min(b, e), max(b, e))


def parse_list(items) -> list[tuple[int, set]]:
    out = []
    for d in items or []:
        if not isinstance(d, dict):
            continue
        fid, r = _id_of(d), _range_of(d)
        if fid is None or r is None:
            continue
        out.append((fid, set(range(r[0], r[1] + 1))))
    return out


def load_gt(seg_dir: str) -> list[tuple[int, set]]:
    with open(os.path.join(seg_dir, "ground_truth.json"), encoding="utf-8") as f:
        data = json.load(f)
    rec = next(iter(data.values()))
    return parse_list(rec.get("anomalies", []))


def assign_gt(gt, ranges):
    """Assign every GT fault to exactly ONE block: the one holding the largest share of
    its logs (ties -> earlier block). A strict-majority rule (> 50 %) would drop
    faults split exactly in half across two blocks. Faults with no log inside any
    evaluated block are not scored (e.g. when --limit_blocks was used)."""
    out = {r: [] for r in ranges}
    for fid, logs in gt:
        best, best_n = None, 0
        for r in sorted(ranges):
            n = sum(r[0] <= x <= r[1] for x in logs)
            if n > best_n:
                best, best_n = r, n
        if best is not None:
            out[best].append((fid, logs))
    return out


# ---------------------------------------------------------------- paper metric
def score_block(pred, gt) -> dict:
    ai_by = defaultdict(set)
    for fid, logs in pred:
        ai_by[fid] |= logs
    ai_all = set().union(*ai_by.values()) if ai_by else set()
    gt_by = defaultdict(set)
    for fid, logs in gt:
        gt_by[fid] |= logs
    if not gt:
        return {"TP": 0.0, "FP": 0.0 if not ai_all else 1.0, "FN": 0.0, "TN": 0 if ai_all else 1}
    tp = sum(len(logs & ai_by.get(fid, set())) / len(logs) for fid, logs in gt)
    wrong = set()
    for fid, logs in ai_by.items():
        wrong |= logs - gt_by.get(fid, set())
    fp = len(wrong) / len(ai_all) if ai_all else 0.0
    return {"TP": tp, "FP": fp, "FN": len(gt) - tp, "TN": 0}


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp > 0 else 0.0
    r = tp / (tp + fn) if tp + fn > 0 else 0.0
    f = 2 * p * r / (p + r) if p + r > 0 else 0.0
    return p, r, f


# ---------------------------------------------------------------- event metric
def event_counts(pred, gt, typed=True):
    def ov(a, b):
        return bool(a & b)
    det = sum(1 for gf, gl in gt if any(ov(gl, pl) and (not typed or gf == pf) for pf, pl in pred))
    cor = sum(1 for pf, pl in pred if any(ov(gl, pl) and (not typed or gf == pf) for gf, gl in gt))
    return det, len(gt), cor, len(pred)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("segments_dir")
    ap.add_argument("--bin_window", type=int, default=100)
    ap.add_argument("--out_prefix", default=None)
    ap.add_argument("--kb", default=DEFAULT_KB, help="fault definitions (explanation metrics)")
    ap.add_argument("--event_tags", default=None, help="CSV seg,start,end,tag -> _per_tag.csv")
    a = ap.parse_args()
    kb = load_kb_signatures(a.kb) if a.kb and os.path.exists(a.kb) else {}
    kb_text = load_kb_text(a.kb)
    tags = defaultdict(dict)
    if a.event_tags:
        for _, t in pd.read_csv(a.event_tags).iterrows():
            tags[str(t["seg"])][(int(t["start"]), int(t["end"]))] = str(t["tag"])
    msg_cache: dict[str, dict] = {}
    out_prefix = a.out_prefix or os.path.join(a.run_dir, "results")

    gt_cache: dict[str, list] = {}
    groups: dict[tuple, dict] = defaultdict(lambda: defaultdict(list))
    for root, _dirs, files in os.walk(a.run_dir):
        blocks = sorted(f for f in files if f.startswith("block_") and f.endswith(".json"))
        if not blocks:
            continue
        rel = os.path.relpath(root, a.run_dir).split(os.sep)
        if len(rel) != 5:
            continue
        variant, model, pset, rep, seg = rel
        if seg not in gt_cache:
            gt_cache[seg] = load_gt(os.path.join(a.segments_dir, seg))
            lp = os.path.join(a.segments_dir, seg, "logs.json")
            msg_cache[seg] = {}
            if os.path.exists(lp):
                with open(lp, encoding="utf-8") as f:
                    msg_cache[seg] = {int(l["log_id"]): l.get("message", "") for l in json.load(f)}
        for b in blocks:
            with open(os.path.join(root, b), encoding="utf-8") as f:
                groups[(variant, model, pset, rep)][seg].append(json.load(f))

    per_run, per_type, per_seg, per_tag = [], [], [], []
    for (variant, model, pset, rep), segs in sorted(groups.items()):
        C = {"TP": 0.0, "FP": 0.0, "FN": 0.0, "TN": 0}
        U = {"TP": 0.0, "FP": 0.0, "FN": 0.0, "TN": 0}
        ev = [0, 0, 0, 0]
        ev_u = [0, 0, 0, 0]
        binc = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
        cost = defaultdict(float)
        n_blocks = 0
        typ = defaultdict(lambda: {"TP": 0.0, "n": 0, "det": 0, "pred_logs_wrong": 0})
        tagc = defaultdict(lambda: [0, 0, 0])   # tag -> [events, detected typed, detected untyped]
        expl = ExplainCounter(kb_text)
        for seg, blks in segs.items():
            c0, ev0, evu0, bin0 = dict(C), list(ev), list(ev_u), dict(binc)
            gt = gt_cache[seg]
            pred_seg = []
            lo_all, hi_all = 10**12, -1
            assigned = assign_gt(gt, [tuple(b["block_range"]) for b in blks])
            for blk in blks:
                lo, hi = blk["block_range"]
                lo_all, hi_all = min(lo_all, lo), max(hi_all, hi)
                g = assigned[(lo, hi)]
                pred = parse_list(blk["faults"])
                uni = parse_list(blk["agent_union"])
                for k, v in score_block(pred, g).items():
                    C[k] += v
                for k, v in score_block(uni, g).items():
                    U[k] += v
                pred_seg += pred
                expl.add_block(blk, msg_cache.get(seg, {}), kb, parse_list)
                for fid, logs in g:
                    tg = tags.get(seg, {}).get((min(logs), max(logs)))
                    if tg is not None:
                        tagc[tg][0] += 1
                        tagc[tg][1] += int(any(fid == pf and logs & pl for pf, pl in pred))
                        tagc[tg][2] += int(any(logs & pl for _pf, pl in pred))
                for i, v in enumerate(event_counts(pred, g)):
                    ev[i] += v
                for i, v in enumerate(event_counts(pred, g, typed=False)):
                    ev_u[i] += v
                for fid, logs in g:
                    cov = len(logs & set().union(*[pl for pf, pl in pred if pf == fid] or [set()])) / len(logs)
                    t = typ[fid]
                    t["TP"] += cov
                    t["n"] += 1
                    t["det"] += int(cov > 0)
                u = blk.get("usage", {})
                cost["calls"] += u.get("calls", 0)
                cost["prompt_tokens"] += u.get("prompt_tokens", 0)
                cost["completion_tokens"] += u.get("completion_tokens", 0)
                cost["tool_calls"] += blk.get("n_tool_calls", 0)
                cost["fallback"] += int(blk.get("fallback_used", False))
                cost["elapsed_s"] += blk.get("elapsed_s", 0)
                n_blocks += 1
            # binary windows over the evaluated range of this segment
            gt_logs = set().union(*[l for _, l in gt]) if gt else set()
            pr_logs = set().union(*[l for _, l in pred_seg]) if pred_seg else set()
            for s in range(lo_all, hi_all + 1, a.bin_window):
                w = set(range(s, min(s + a.bin_window, hi_all + 1)))
                y, yh = bool(w & gt_logs), bool(w & pr_logs)
                binc["tp" if y and yh else "fn" if y else "fp" if yh else "tn"] += 1
            per_seg.append({"variant": variant, "model": model, "param_set": pset, "rep": rep, "seg": seg,
                            **{f"pap_{k}": C[k] - c0[k] for k in ("TP", "FP", "FN")},
                            **{f"ev_{k}": ev[i] - ev0[i] for i, k in enumerate(("det", "n", "cor", "npred"))},
                            **{f"evu_{k}": ev_u[i] - evu0[i] for i, k in enumerate(("det", "n", "cor", "npred"))},
                            **{f"bin_{k}": binc[k] - bin0[k] for k in ("tp", "fp", "fn", "tn")}})

        p, r, f = prf(C["TP"], C["FP"], C["FN"])
        up, ur, uf = prf(U["TP"], U["FP"], U["FN"])
        er, ep = (ev[0] / ev[1] if ev[1] else 0.0), (ev[2] / ev[3] if ev[3] else 0.0)
        ef = 2 * ep * er / (ep + er) if ep + er else 0.0
        ur2, up2 = (ev_u[0] / ev_u[1] if ev_u[1] else 0.0), (ev_u[2] / ev_u[3] if ev_u[3] else 0.0)
        bp, br, bf = prf(binc["tp"], binc["fp"], binc["fn"])
        per_run.append({
            "variant": variant, "model": model, "param_set": pset, "rep": rep, "blocks": n_blocks,
            "P": p, "R": r, "F1": f, "TN_blocks": C["TN"], "Union_F1": uf, "dOrch": f - uf,
            "Ev_P": ep, "Ev_R": er, "Ev_F1": ef,
            "EvUntyped_P": up2, "EvUntyped_R": ur2,
            "EvUntyped_F1": 2 * up2 * ur2 / (up2 + ur2) if up2 + ur2 else 0.0,
            "Bin_P": bp, "Bin_R": br, "Bin_F1": bf, "Bin_windows": sum(binc.values()),
            "gt_events": ev[1], "pred_instances": ev[3],
            **{k: v for k, v in cost.items()},
            "fallback_rate": cost["fallback"] / n_blocks if n_blocks else 0.0,
            **expl.metrics(),
        })
        for tg, (n, d, du) in tagc.items():
            per_tag.append({"variant": variant, "model": model, "param_set": pset, "rep": rep, "tag": tg,
                            "gt_events": n, "recall_typed": d / n if n else 0.0,
                            "recall_untyped": du / n if n else 0.0})
        for fid, t in typ.items():
            per_type.append({"variant": variant, "model": model, "param_set": pset, "rep": rep,
                             "fault_id": fid, "gt_events": t["n"], "detected": t["det"],
                             "coverage_recall": t["TP"] / t["n"] if t["n"] else 0.0})

    if not per_run:
        print("No block files found.")
        return
    df = pd.DataFrame(per_run)
    if df["blocks"].nunique() > 1:
        print("WARNING: groups have different numbers of scored blocks (missing/failed blocks?):")
        print(df[["variant", "model", "param_set", "rep", "blocks"]].to_string(index=False))
    keys = ["variant", "model", "param_set"]
    metric_cols = ["P", "R", "F1", "Union_F1", "dOrch", "Ev_P", "Ev_R", "Ev_F1", "EvUntyped_F1",
                   "Bin_P", "Bin_R", "Bin_F1", "calls", "prompt_tokens", "completion_tokens",
                   "tool_calls", "fallback_rate"]
    metric_cols += [c for c in ("Expl_quote_grounded", "Agent_quote_grounded", "Expl_fault_explained",
                                "Expl_cited", "Expl_kb_consistent") if c in df.columns]
    agg = df.groupby(keys)[metric_cols].agg(["mean", "std"])
    agg.columns = [f"{c}_{s}" for c, s in agg.columns]
    agg = agg.reset_index()
    agg.insert(3, "n_reps", df.groupby(keys).size().values)
    df.to_csv(out_prefix + "_per_run.csv", index=False)
    agg.to_csv(out_prefix + "_summary.csv", index=False)
    pd.DataFrame(per_type).to_csv(out_prefix + "_per_type.csv", index=False)
    pd.DataFrame(per_seg).to_csv(out_prefix + "_per_seg.csv", index=False)
    if per_tag:
        pd.DataFrame(per_tag).to_csv(out_prefix + "_per_tag.csv", index=False)
    pd.set_option("display.width", 220)
    show = ["variant", "model", "param_set", "blocks", "P", "R", "F1", "Union_F1", "dOrch",
            "Ev_F1", "EvUntyped_F1", "Bin_F1", "gt_events", "calls", "tool_calls", "fallback_rate"]
    print(df[show].round(3).to_string(index=False))
    ex = [c for c in ("Expl_quote_grounded", "Agent_quote_grounded", "Expl_fault_explained", "Expl_cited",
                      "Expl_kb_consistent", "Expl_quote_kb", "Expl_quote_unsupported",
                      "Agent_quote_unsupported") if c in df.columns]
    if ex and df[ex].notna().any().any():
        print("\nExplanation grounding:")
        print(df[["variant", "model", "rep"] + ex].dropna(how="all", subset=ex).round(3).to_string(index=False))
    print(f"\nWritten: {out_prefix}_summary.csv / _per_run.csv / _per_type.csv")


if __name__ == "__main__":
    main()

"""Paper tables from one or more analyze.py outputs (proposed method + baselines together).

  python report.py --results ../runs/exp1/results ../runs/baselines/results \
                   [--ref full] [--ref_model MODEL] [--segments_dir ../data/bgl_test_v1] \
                   [--gap gap1=../runs/exp1/results_gap1 gap5=../runs/exp1/results gap20=../runs/exp1/results_gap20] \
                   [--out ../output] [--boot 10000]

Each --results value is an analyze.py out_prefix (reads <prefix>_per_run.csv, _per_seg.csv,
_per_type.csv and, if present, _per_tag.csv). Writes <out>/tables.md and <out>/tables.tex:

  T1 main comparison     every system, mean ± std over repetitions
  T2 significance        reference system vs every other: delta with 95 % paired bootstrap CI
                         over test SEGMENTS (resampled with replacement, the same resample for
                         both systems; repetitions averaged inside each resample) and two-sided
                         bootstrap p-value. Typed metrics only where both systems are typed.
  T3 ablation            variants of the reference run (rows from the first --results)
  T4 explanation         explanation-grounding metrics (explain.py)
  T5 zero-shot           recall on the categories absent from the training region
  T6 template drift      event recall on seen vs unseen templates (needs analyze --event_tags)
  T7 gap sensitivity     event-definition sensitivity (needs --gap)
Binary (type-agnostic) systems are detected automatically (Ev_P == 0 and EvUntyped_P > 0);
their typed metrics are shown as "–".
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

KEYS = ["variant", "model", "param_set"]
ZERO_SHOT = ["APPOUT", "APPTO", "KERNSERV", "KERNTLBE", "LINKBLL", "MONILL"]
TYPED_METRICS = {"F1", "P", "R", "Ev_F1", "Union_F1", "dOrch"}


# ----------------------------------------------------------------------------- loading
def load(prefixes):
    runs, segs, types, tags = [], [], [], []
    for i, p in enumerate(prefixes):
        for lst, suf in ((runs, "_per_run.csv"), (segs, "_per_seg.csv"), (types, "_per_type.csv"),
                         (tags, "_per_tag.csv")):
            if os.path.exists(p + suf):
                d = pd.read_csv(p + suf)
                d["source"] = i
                lst.append(d)
            elif suf in ("_per_run.csv", "_per_seg.csv"):
                raise SystemExit(f"missing {p + suf} (run the current analyze.py first)")
    cat = lambda l: pd.concat(l, ignore_index=True) if l else pd.DataFrame()  # noqa: E731
    return cat(runs), cat(segs), cat(types), cat(tags)


def sys_name(row, multi_model, multi_pset):
    """Variant name; model / param set appended only where that variant has several."""
    n = str(row["variant"])
    extra = [str(row["model"])] if row["variant"] in multi_model else []
    extra += [str(row["param_set"])] if row["variant"] in multi_pset else []
    return n + (f" [{', '.join(extra)}]" if extra else "")


# ----------------------------------------------------------------------------- metrics on counts
def _f1(p, r):
    return np.where(p + r > 0, 2 * p * r / np.where(p + r > 0, p + r, 1), 0.0)


def _div(a, b):
    return np.where(b > 0, a / np.where(b > 0, b, 1), 0.0)


def metric_from_counts(name, c):
    """c: dict of arrays (summed counts). Returns metric array."""
    if name == "F1":
        return _f1(_div(c["pap_TP"], c["pap_TP"] + c["pap_FP"]), _div(c["pap_TP"], c["pap_TP"] + c["pap_FN"]))
    if name == "Ev_F1":
        return _f1(_div(c["ev_cor"], c["ev_npred"]), _div(c["ev_det"], c["ev_n"]))
    if name == "EvUntyped_F1":
        return _f1(_div(c["evu_cor"], c["evu_npred"]), _div(c["evu_det"], c["evu_n"]))
    if name == "Bin_F1":
        return _f1(_div(c["bin_tp"], c["bin_tp"] + c["bin_fp"]), _div(c["bin_tp"], c["bin_tp"] + c["bin_fn"]))
    raise KeyError(name)


COUNT_COLS = ["pap_TP", "pap_FP", "pap_FN", "ev_det", "ev_n", "ev_cor", "ev_npred",
              "evu_det", "evu_n", "evu_cor", "evu_npred", "bin_tp", "bin_fp", "bin_fn"]


def count_tensor(seg_df, key, seg_order):
    """-> array (reps, segs, counts) for one system."""
    d = seg_df[(seg_df[KEYS] == pd.Series(key, index=KEYS)).all(axis=1)]
    # the same system can appear in more than one analyze prefix (e.g. a full-variant copy);
    # keep one row per repetition/segment so .loc[s] stays unique
    d = d.drop_duplicates(subset=KEYS + ["rep", "seg"])
    reps = sorted(d["rep"].unique())
    t = np.zeros((len(reps), len(seg_order), len(COUNT_COLS)))
    for i, r in enumerate(reps):
        dr = d[d["rep"] == r].set_index("seg")
        for j, s in enumerate(seg_order):
            if s in dr.index:
                t[i, j] = dr.loc[s, COUNT_COLS].to_numpy(dtype=float)
    return t


def boot_metric(t, idx, name):
    """t (reps, segs, k), idx (B, S) -> (B,) metric averaged over reps."""
    summed = t[:, idx, :].sum(axis=2)                       # (reps, B, k)
    c = {k: summed[..., i] for i, k in enumerate(COUNT_COLS)}
    return metric_from_counts(name, c).mean(axis=0)


def paired_bootstrap(ta, tb, name, B, rng):
    S = ta.shape[1]
    full = np.arange(S)[None, :]
    delta = float(boot_metric(ta, full, name)[0] - boot_metric(tb, full, name)[0])
    idx = rng.integers(0, S, size=(B, S))
    d = boot_metric(ta, idx, name) - boot_metric(tb, idx, name)
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return delta, lo, hi, p


# ----------------------------------------------------------------------------- formatting
def ms(mean, std, nd=3):
    if pd.isna(mean):
        return "–"
    return f"{mean:.{nd}f}" + (f" ± {std:.{nd}f}" if pd.notna(std) and std > 0 else "")


def to_md(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    out += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(out)


def to_tex(df, caption, label):
    esc = lambda s: str(s).replace("_", r"\_").replace("±", r"$\pm$").replace("–", "--").replace("%", r"\%").replace("Δ", r"$\Delta$").replace("−", "-").replace("<", r"$<$")  # noqa: E731
    cols = list(df.columns)
    lines = [r"\begin{table}[t]", r"\centering", r"\small", f"\\caption{{{esc(caption)}}}", f"\\label{{{label}}}",
             r"\resizebox{\linewidth}{!}{%",
             r"\begin{tabular}{l" + "r" * (len(cols) - 1) + "}", r"\toprule",
             " & ".join(esc(c) for c in cols) + r" \\", r"\midrule"]
    lines += [" & ".join(esc(v) for v in row) + r" \\" for row in df.itertuples(index=False)]
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    return "\n".join(lines)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--ref", default="full")
    ap.add_argument("--ref_model", default=None)
    ap.add_argument("--segments_dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                           "..", "data", "bgl_test_v1"))
    ap.add_argument("--gap", nargs="*", default=[], help="label=prefix pairs")
    ap.add_argument("--out", default="output")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    os.makedirs(a.out, exist_ok=True)
    run, seg, typ, tag = load(a.results)

    nm = run.groupby("variant")["model"].nunique()
    npp = run.groupby("variant")["param_set"].nunique()
    multi_model, multi_pset = set(nm[nm > 1].index), set(npp[npp > 1].index)
    g = run.groupby(KEYS, sort=False)
    sysdf = g.agg(source=("source", "first"), n_reps=("rep", "nunique"), blocks=("blocks", "first"),
                  Ev_P=("Ev_P", "mean"), EvU_P=("EvUntyped_P", "mean")).reset_index()
    sysdf["binary"] = (sysdf["Ev_P"] == 0) & (sysdf["EvU_P"] > 0)
    sysdf["name"] = sysdf.apply(lambda r: sys_name(r, multi_model, multi_pset), axis=1)
    if sysdf["blocks"].nunique() > 1:
        print("WARNING: systems were scored on different numbers of blocks:")
        print(sysdf[["name", "blocks"]].to_string(index=False))

    def stat(key, col):
        d = run[(run[KEYS] == pd.Series(key, index=KEYS)).all(axis=1)][col]
        return d.mean(), (d.std() if len(d) > 1 else np.nan)

    def row_key(r):
        return tuple(r[k] for k in KEYS)

    md, tex = [], []

    def emit(df, title, label, note=""):
        md.append(f"## {title}\n\n{to_md(df)}\n" + (f"\n{note}\n" if note else ""))
        tex.append(to_tex(df, title + (f" {note}" if note else ""), label))

    # ---- T1 main comparison
    rows = []
    for _, r in sysdf.iterrows():
        k = row_key(r)
        o = {"System": r["name"], "Type": "binary" if r["binary"] else "typed", "Reps": int(r["n_reps"])}
        for col, lab in (("P", "P"), ("R", "R"), ("F1", "F1"), ("Ev_F1", "Ev-F1"),
                         ("EvUntyped_F1", "Ev-F1 (untyped)"), ("Bin_P", "Bin-P"), ("Bin_R", "Bin-R"),
                         ("Bin_F1", "Bin-F1")):
            m, s = stat(k, col)
            o[lab] = "–" if (r["binary"] and col in TYPED_METRICS) else ms(m, s)
        calls, _ = stat(k, "calls")
        toks, _ = stat(k, "prompt_tokens")
        o["LLM calls/block"] = f"{calls / r['blocks']:.1f}" if calls else "0"
        o["Prompt tok/block"] = f"{toks / r['blocks'] / 1000:.1f}K" if toks else "0"
        rows.append(o)
    t1 = pd.DataFrame(rows)
    emit(t1, "T1 Main comparison (mean ± std over repetitions)", "tab:main",
         "P/R/F1 = paper metric (typed, fractional); Ev = event level; Bin = 100-log windows.")

    # ---- reference system
    cand = sysdf[sysdf["variant"] == a.ref]
    if a.ref_model:
        cand = cand[cand["model"] == a.ref_model]
    seg_order = sorted(seg["seg"].unique())
    rng = np.random.default_rng(a.seed)
    if len(cand):
        ref = cand.iloc[0]
        tref = count_tensor(seg, row_key(ref), seg_order)
        rows = []
        for _, r in sysdf.iterrows():
            if row_key(r) == row_key(ref):
                continue
            tr = count_tensor(seg, row_key(r), seg_order)
            o = {"Compared with": r["name"]}
            for m in ("F1", "Ev_F1", "EvUntyped_F1", "Bin_F1"):
                if m in ("F1", "Ev_F1") and (r["binary"] or ref["binary"]):
                    o[f"Δ{m}"], o[f"p ({m})"] = "–", "–"
                    continue
                d, lo, hi, p = paired_bootstrap(tref, tr, m, a.boot, rng)
                o[f"Δ{m}"] = f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                o[f"p ({m})"] = "<0.001" if p < 0.001 else f"{p:.3f}"
            rows.append(o)
        if rows:
            emit(pd.DataFrame(rows), f"T2 {ref['name']} minus other system", "tab:signif",
                 f"95% paired bootstrap CI over {len(seg_order)} test segments ({a.boot} resamples); "
                 "positive = reference better.")
        # ---- T3 ablation (variants from the same source as ref, same model)
        abl = sysdf[(sysdf["source"] == ref["source"]) & (sysdf["model"] == ref["model"])]
        rows = []
        for _, r in abl.iterrows():
            k = row_key(r)
            o = {"Variant": r["variant"]}
            for col in ("F1", "Union_F1", "dOrch", "Ev_F1", "EvUntyped_F1", "Bin_F1", "fallback_rate", "tool_calls"):
                m, s = stat(k, col)
                o[col] = ms(m, s) if col != "tool_calls" else f"{m / r['blocks']:.2f}"
            rows.append(o)
        if len(rows) > 1:
            emit(pd.DataFrame(rows).rename(columns={"tool_calls": "tool calls/block", "dOrch": "ΔOrch"}),
                 f"T3 Ablation ({ref['model']})", "tab:ablation",
                 "ΔOrch = F1 − F1 of the raw agent union (orchestrator contribution).")
    else:
        print(f"reference '{a.ref}' not found; T2/T3 skipped")

    # ---- T4 explanation grounding
    ex = [c for c in ("Expl_quote_grounded", "Agent_quote_grounded", "Expl_fault_explained", "Expl_cited",
                      "Expl_kb_consistent", "Expl_quote_kb", "Expl_quote_unsupported", "Agent_quote_unsupported")
          if c in run.columns]
    if ex:
        rows = []
        for _, r in sysdf.iterrows():
            vals = {c: stat(row_key(r), c) for c in ex}
            if all(pd.isna(v[0]) for v in vals.values()):
                continue
            rows.append({"System": r["name"], **{c.replace("Expl_", "").replace("_", " "): ms(*v)
                                                 for c, v in vals.items()}})
        if rows:
            emit(pd.DataFrame(rows), "T4 Explanation grounding", "tab:explain",
                 "quote grounded = quoted evidence found verbatim in the logs; fault explained = grounded quote "
                 "inside the reported interval; kb consistent = quote matches the KB signature of the same fault id; "
                 "quote kb = quote not in the logs but in the knowledge base; quote unsupported = in neither "
                 "(paraphrase or invented evidence).")

    # ---- T5 zero-shot categories
    kmp = os.path.join(a.segments_dir, "category_map.json")
    if len(typ) and os.path.exists(kmp):
        with open(kmp, encoding="utf-8") as f:
            kmap = json.load(f)
        zs = {kmap[c]: c for c in ZERO_SHOT if c in kmap}
        z = typ[typ["fault_id"].isin(zs)]
        if len(z):
            z = z.merge(sysdf[KEYS + ["name", "binary"]], on=KEYS)
            z = z[~z["binary"]]
            piv = z.groupby(["name", "fault_id"])["coverage_recall"].mean().unstack()
            n_ev = z.groupby("fault_id")["gt_events"].max()
            piv.columns = [f"{zs[c]} (n={int(n_ev[c])})" for c in piv.columns]
            piv = piv.map(lambda v: f"{v:.2f}") if hasattr(piv, "map") else piv.applymap(lambda v: f"{v:.2f}")
            emit(piv.reset_index().rename(columns={"name": "System"}), "T5 Zero-shot categories (typed recall)",
                 "tab:zeroshot", "Categories absent from the training region; KB entry not derived from data.")

    # ---- T6 template drift
    if len(tag):
        t = tag.merge(sysdf[KEYS + ["name", "binary"]], on=KEYS)
        rows = []
        for name, d in t.groupby("name", sort=False):
            o = {"System": name}
            for tg, dd in d.groupby("tag"):
                n = int(dd["gt_events"].max())
                if not dd["binary"].iloc[0]:
                    o[f"{tg} typed (n={n})"] = ms(dd["recall_typed"].mean(), dd["recall_typed"].std())
                o[f"{tg} untyped (n={n})"] = ms(dd["recall_untyped"].mean(), dd["recall_untyped"].std())
            rows.append(o)
        emit(pd.DataFrame(rows).fillna("–"), "T6 Event recall on seen vs unseen templates", "tab:drift",
             "unseen = template of the event's first alert never occurs in the training region.")

    # ---- T7 gap sensitivity
    if a.gap:
        rows = []
        for item in a.gap:
            lab, pre = item.split("=", 1)
            d = pd.read_csv(pre + "_per_run.csv")
            for k, dd in d.groupby(KEYS, sort=False):
                rows.append({"gap": lab, "System": k[0] + (f" [{k[1]}]" if k[0] in multi_model else ""),
                             "GT events": int(dd["gt_events"].iloc[0]),
                             "F1": ms(dd["F1"].mean(), dd["F1"].std()),
                             "Ev-F1": ms(dd["Ev_F1"].mean(), dd["Ev_F1"].std()),
                             "Ev-F1 (untyped)": ms(dd["EvUntyped_F1"].mean(), dd["EvUntyped_F1"].std()),
                             "Bin-F1": ms(dd["Bin_F1"].mean(), dd["Bin_F1"].std())})
        emit(pd.DataFrame(rows), "T7 Sensitivity to the event definition (gap)", "tab:gap",
             "Same predictions, ground truth rebuilt with bgl/make_gap_variants.py.")

    with open(os.path.join(a.out, "tables.md"), "w", encoding="utf-8") as f:
        f.write("# Result tables\n\n" + "\n".join(md))
    with open(os.path.join(a.out, "tables.tex"), "w", encoding="utf-8") as f:
        f.write("% requires \\usepackage{booktabs}\n" + "\n".join(tex))
    print("\n".join(md))
    print(f"Written: {a.out}/tables.md, {a.out}/tables.tex")


if __name__ == "__main__":
    main()

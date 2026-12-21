"""Paper figures (PDF + PNG) from analyze.py outputs; same inputs as report.py.

  python figures.py --results ../runs/exp1/results ../runs/baselines/results \
                    [--ref full] [--gap gap1=... gap5=... gap20=...] [--out ../output]

  fig_ablation      paper-metric F1 of the method's variants (mean ± std over repetitions)
  fig_comparison    untyped event F1 and binary-window F1 of every system
  fig_cost          prompt tokens per block vs F1 for the LLM variants
  fig_drift         untyped event recall on seen vs unseen templates (needs _per_tag.csv)
  fig_gap           untyped event F1 vs event definition gap (needs --gap)
"""
from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from report import KEYS, load, sys_name  # noqa: E402

# categorical slots in fixed order (validated default palette), text inks, grid
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.dpi": 300,
})


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"))
    plt.close(fig)
    print("written", os.path.join(out, name + ".pdf/.png"))


def systems(run):
    nm = run.groupby("variant")["model"].nunique()
    npp = run.groupby("variant")["param_set"].nunique()
    mm, mp = set(nm[nm > 1].index), set(npp[npp > 1].index)
    agg = run.groupby(KEYS, sort=False).agg(
        source=("source", "first"), blocks=("blocks", "first"), Ev_P=("Ev_P", "mean"),
        EvU_P=("EvUntyped_P", "mean"),
        **{f"{c}_{s}": (c, s) for c in ("F1", "EvUntyped_F1", "Bin_F1", "prompt_tokens", "calls")
           for s in ("mean", "std")}).reset_index()
    agg["binary"] = (agg["Ev_P"] == 0) & (agg["EvU_P"] > 0)
    agg["name"] = agg.apply(lambda r: sys_name(r, mm, mp), axis=1)
    return agg.fillna({c: 0.0 for c in agg.columns if c.endswith("_std")})


def hbars(ax, labels, series, colors, names):
    n = len(series)
    h = 0.8 / n
    y = range(len(labels))
    for i, (vals, errs) in enumerate(series):
        pos = [k + (i - (n - 1) / 2) * h for k in y]
        errs = errs if (pd.Series(errs).fillna(0) > 0).any() else None
        ax.barh(pos, vals, height=h * 0.9, xerr=errs, color=colors[i], edgecolor="white", linewidth=1,
                error_kw={"elinewidth": 0.8, "ecolor": INK2, "capsize": 2}, label=names[i] if n > 1 else None)
        for p, v in zip(pos, vals):
            ax.text(v + 0.01, p, f"{v:.2f}", va="center", fontsize=7, color=INK2)
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.08)
    ax.grid(axis="y", visible=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--ref", default="full")
    ap.add_argument("--ref_model", default=None)
    ap.add_argument("--gap", nargs="*", default=[])
    ap.add_argument("--out", default="output")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    run, _seg, _typ, tag = load(a.results)
    S = systems(run)
    ref = S[S["variant"] == a.ref]
    if a.ref_model:
        ref = ref[ref["model"] == a.ref_model]
    ref = ref.iloc[0] if len(ref) else None

    # ablation
    if ref is not None:
        abl = S[(S["source"] == ref["source"]) & (S["model"] == ref["model"])]
        if len(abl) > 1:
            fig, ax = plt.subplots(figsize=(4.2, 0.35 * len(abl) + 0.8))
            hbars(ax, abl["variant"].tolist(), [(abl["F1_mean"], abl["F1_std"])], [C1], ["F1"])
            ax.set_xlabel("F1 (paper metric, typed)")
            ax.set_title(f"Ablation ({ref['model']})", loc="left", color=INK, fontsize=10)
            save(fig, a.out, "fig_ablation")

    # comparison (all systems, type-agnostic metrics)
    cmp_ = S.sort_values("Bin_F1_mean", ascending=False)
    fig, ax = plt.subplots(figsize=(5.0, 0.45 * len(cmp_) + 1.0))
    hbars(ax, cmp_["name"].tolist(),
          [(cmp_["EvUntyped_F1_mean"], cmp_["EvUntyped_F1_std"]), (cmp_["Bin_F1_mean"], cmp_["Bin_F1_std"])],
          [C1, C2], ["Event F1 (untyped)", "Window F1 (100 logs)"])
    ax.set_xlabel("F1")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=8)
    ax.set_title("Detection without fault type, all systems", loc="left", color=INK, fontsize=10)
    save(fig, a.out, "fig_comparison")

    # cost vs quality (LLM variants of the method)
    llm = S[(S["prompt_tokens_mean"] > 0) & (~S["binary"])]
    if len(llm) > 1:
        fig, ax = plt.subplots(figsize=(4.4, 3.2))
        x = llm["prompt_tokens_mean"] / llm["blocks"] / 1000
        ax.errorbar(x, llm["F1_mean"], yerr=llm["F1_std"], fmt="o", ms=6, color=C1, mec="white", mew=1.5,
                    ecolor=INK2, elinewidth=0.8, capsize=2)
        span = max(float(x.max() - x.min()), 1e-9)
        placed = []
        for xi, yi, n in sorted(zip(x, llm["F1_mean"], llm["name"])):
            near = sum(abs(xi - px) / span < 0.15 and abs(yi - py) < 0.05 for px, py in placed)
            placed.append((xi, yi))
            ax.annotate(n, (xi, yi), xytext=(5, 4 - 11 * near), textcoords="offset points", fontsize=7,
                        color=INK)
        ax.set_xlabel("prompt tokens per 150-log block (thousands)")
        ax.set_ylabel("F1 (paper metric)")
        ax.set_ylim(0, 1.05)
        ax.set_title("Cost vs. detection quality", loc="left", color=INK, fontsize=10)
        save(fig, a.out, "fig_cost")

    # template drift
    if len(tag):
        t = tag.merge(S[KEYS + ["name"]], on=KEYS).groupby(["name", "tag"])["recall_untyped"].agg(["mean", "std"])
        t = t.fillna(0).unstack("tag")
        order = [n for n in S["name"] if n in t.index]
        t = t.loc[order]
        tags = sorted(t["mean"].columns)
        fig, ax = plt.subplots(figsize=(5.0, 0.45 * len(t) + 1.0))
        hbars(ax, order, [(t["mean"][g], t["std"][g]) for g in tags], [C1, C2, C3, C4][:len(tags)],
              [g.replace("_", " ") for g in tags])
        ax.set_xlabel("event recall (untyped)")
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=8)
        ax.set_title("Faults with seen vs. unseen log templates", loc="left", color=INK, fontsize=10, pad=22)
        save(fig, a.out, "fig_drift")

    # gap sensitivity
    if a.gap:
        rows = []
        for item in a.gap:
            lab, pre = item.split("=", 1)
            d = pd.read_csv(pre + "_per_run.csv")
            g = int("".join(ch for ch in lab if ch.isdigit()) or 0)
            for v, dd in d.groupby("variant", sort=False):
                rows.append({"gap": g, "variant": v, "f1": dd["EvUntyped_F1"].mean()})
        G = pd.DataFrame(rows)
        keep = list(dict.fromkeys(([a.ref] if a.ref in set(G["variant"]) else []) + G["variant"].tolist()))[:4]
        fig, ax = plt.subplots(figsize=(4.2, 3.0))
        for i, v in enumerate(keep):
            d = G[G["variant"] == v].sort_values("gap")
            ax.plot(d["gap"], d["f1"], "-o", lw=2, ms=6, color=[C1, C2, C3, C4][i], mec="white", mew=1.5, label=v)
        ax.set_xscale("log")
        ax.minorticks_off()
        ax.set_xticks(sorted(G["gap"].unique()))
        ax.set_xticklabels([str(x) for x in sorted(G["gap"].unique())])
        ax.set_xlabel("event gap (lines)")
        ax.set_ylabel("event F1 (untyped)")
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=8, loc="lower right")
        ax.set_title("Sensitivity to the event definition", loc="left", color=INK, fontsize=10)
        save(fig, a.out, "fig_gap")


if __name__ == "__main__":
    main()

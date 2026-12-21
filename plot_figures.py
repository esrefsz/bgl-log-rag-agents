"""Plot the figures of the article from the CSV files in results/.

  python plot_figures.py      -> figures/fig_*.pdf and .png
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "framework"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from figures import C1, C2, C3, C4, INK, INK2, save, systems  # noqa: E402
from report import KEYS, load  # noqa: E402

CSV = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "figures")
SHORT = {"DeepSeek-V4.1-Flash-1017": "DeepSeek", "Nemotron-3.5-Super-VL-120B-A12B-NVFP4": "Nemotron",
         "openai_gpt-oss-120b": "gpt-oss"}
BASE = {"kb_match": "kb_match", "train_lookup": "train_lookup", "lr": "LR", "deeplog": "DeepLog",
        "logrobust": "LogRobust", "logprompt": "LogPrompt", "raglog": "RAGLog"}


def disp(row):
    v = row["variant"]
    if v in BASE:
        return BASE[v]
    if v == "full":
        return f"full ({SHORT.get(row['model'], row['model'])})"
    return v


def hbars(ax, labels, series, colors, names):
    n = len(series)
    h = 0.8 / n
    y = list(range(len(labels)))
    for i, (vals, errs) in enumerate(series):
        vals, errs = list(vals), list(pd.Series(list(errs)).fillna(0))
        pos = [k + (i - (n - 1) / 2) * h for k in y]
        ax.barh(pos, vals, height=h * 0.9, xerr=errs if any(e > 0 for e in errs) else None, color=colors[i],
                edgecolor="white", linewidth=1, label=names[i] if n > 1 else None,
                error_kw={"elinewidth": 0.8, "ecolor": INK2, "capsize": 2})
        for p, v, e in zip(pos, vals, errs):
            ax.text(v + e + 0.012, p, f"{v:.2f}", va="center", fontsize=7, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.12)
    ax.grid(axis="y", visible=False)


def main():
    os.makedirs(OUT, exist_ok=True)
    run, _seg, _typ, tag = load([os.path.join(CSV, d, "results") for d in
                                 ("framework_models", "ablation", "llm_baselines", "other_baselines")])
    S = systems(run)
    S["disp"] = S.apply(disp, axis=1)

    # ablation (DeepSeek variants)
    abl = S[(S["model"] == "DeepSeek-V4.1-Flash-1017") & (~S["variant"].isin(list(BASE)))].copy()
    abl["disp"] = abl["variant"]
    fig, ax = plt.subplots(figsize=(4.4, 3.4))
    hbars(ax, abl["disp"].tolist(), [(abl["F1_mean"], abl["F1_std"])], [C1], ["F1"])
    ax.set_xlabel("F1 (primary measure, typed)")
    save(fig, OUT, "fig_ablation")

    # comparison
    cmp_ = S.sort_values("Bin_F1_mean", ascending=False)
    fig, ax = plt.subplots(figsize=(5.2, 0.42 * len(cmp_) + 1.0))
    hbars(ax, cmp_["disp"].tolist(),
          [(cmp_["EvUntyped_F1_mean"], cmp_["EvUntyped_F1_std"]), (cmp_["Bin_F1_mean"], cmp_["Bin_F1_std"])],
          [C1, C2], ["event F1 (untyped)", "window F1 (100 records)"])
    ax.set_xlabel("F1")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=8)
    save(fig, OUT, "fig_comparison")

    # template drift
    t = tag.merge(S[KEYS + ["disp"]], on=KEYS).groupby(["disp", "tag"])["recall_untyped"].agg(["mean", "std"])
    t = t.fillna(0).unstack("tag")
    order = [n for n in S["disp"] if n in t.index]
    t = t.loc[order]
    fig, ax = plt.subplots(figsize=(5.2, 0.42 * len(t) + 1.0))
    hbars(ax, order, [(t["mean"][g], t["std"][g]) for g in ("seen_template", "unseen_template")], [C1, C2],
          ["seen template", "unseen template"])
    ax.set_xlabel("event recall (untyped)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=8)
    save(fig, OUT, "fig_drift")

    # cost vs quality: hand-placed labels (data coordinates) with leader lines
    llm = S[(S["prompt_tokens_mean"] > 0) & (S["F1_mean"] > 0)].copy()
    llm["x"] = llm["prompt_tokens_mean"] / llm["blocks"] / 1000
    pos = {"no_orchestrator": (19, 0.737), "orch_no_tools": (19, 0.633), "orch_only_doc": (23, 0.608),
           "orch_only_logs": (33, 0.757), "single_agent": (26, 0.703), "full (gpt-oss)": (32, 0.584),
           "full (DeepSeek)": (49, 0.737), "no_rag": (56, 0.584), "rag_all": (64, 0.757),
           "full (Nemotron)": (66, 0.650)}
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    for _, r in llm.iterrows():
        col = C1 if r["model"] == "DeepSeek-V4.1-Flash-1017" else C2
        ax.errorbar(r["x"], r["F1_mean"], yerr=r["F1_std"], fmt="o", ms=6, color=col, mec="white", mew=1.2,
                    ecolor=INK2, elinewidth=0.8, capsize=2, zorder=3)
        lx, ly = pos.get(r["disp"], (r["x"] + 1, r["F1_mean"] + 0.01))
        ax.annotate(r["disp"], (r["x"], r["F1_mean"]), xytext=(lx, ly), textcoords="data", fontsize=7,
                    color=INK, va="center",
                    arrowprops={"arrowstyle": "-", "color": "#aaaaaa", "lw": 0.6, "shrinkA": 1, "shrinkB": 4})
    ax.plot([], [], "o", color=C1, label="DeepSeek: framework and its variants")
    ax.plot([], [], "o", color=C2, label="framework with another model")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=7)
    ax.set_xlim(15, 100)
    ax.set_ylim(0.56, 0.78)
    ax.set_xlabel("prompt tokens per 150-record block (thousands)")
    ax.set_ylabel("F1 (primary measure, typed)")
    save(fig, OUT, "fig_cost")

    # gap sensitivity (DeepSeek)
    rows = []
    for g, pre in ((1, "results_gap1"), (5, "results"), (20, "results_gap20")):
        d = pd.read_csv(os.path.join(CSV, "ablation", pre + "_per_run.csv"))
        for v, dd in d.groupby("variant", sort=False):
            rows.append({"gap": g, "variant": v, "f1": dd["EvUntyped_F1"].mean()})
    G = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    for i, v in enumerate(["full", "no_orchestrator", "no_rag", "orch_no_tools"]):
        d = G[G["variant"] == v].sort_values("gap")
        ax.plot(d["gap"], d["f1"], "-o", lw=2, ms=6, color=[C1, C2, C3, C4][i], mec="white", mew=1.5, label=v)
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.set_xticks([1, 5, 20])
    ax.set_xticklabels(["1", "5", "20"])
    ax.set_xlabel("event gap $g$ (records)")
    ax.set_ylabel("event F1 (untyped)")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8, loc="lower left")
    save(fig, OUT, "fig_gap")


if __name__ == "__main__":
    main()

# Log anomaly detection on Blue Gene/L with retrieval-augmented LLM agents

Code, knowledge base, data cuts and results for the article

> E. Kadıoğlu, M. M. Sağlam, O. Göksel, B. Çeliktaş, *Grounded, Explainable Log Anomaly Detection
> with Retrieval-Augmented Multi-Agent LLMs: An Open Evaluation on Blue Gene/L with Ablations,
> Baselines and Explanation Verification* (submitted to Computer Standards & Interfaces).

It extends our IWSM-MENSURA 2026 paper, "A RAG-Enhanced Multi-Agent Framework for Explainable
Anomaly Detection in Cyber-Physical Systems".

## What it does

A log is cut into blocks of 150 records, and each block into overlapping windows of 50. One LLM
agent reads each window together with the fault definitions most similar to it and reports faults as
(fault id, first record, last record, quoted evidence). An orchestrator then merges the reports of
the block. It can fetch raw records around a boundary and search the knowledge base before it
decides. If it cannot decide, the union of the agents' reports is used.

We test this on the public BGL log. The first 80 % of the log is the training period, and the
knowledge base and all trained baselines use only that part. The test cut has 18 segments of 2,000
records from the last 20 %, with 121 fault events in 27 categories.

| | F1 (typed) | event F1 (untyped) | window F1 |
|---|---|---|---|
| framework, DeepSeek-V4.1-Flash | 0.693 | 0.796 | 0.929 |
| train_lookup (template rules) | 0.601 | 0.638 | 0.670 |
| LogRobust | – | 0.597 | 0.810 |

All other systems, the ablations and the per-segment counts are in `results/`.

## Contents

```
framework/      the detector, experiment runner, scoring and tables
bgl/            scripts that build the test cut from BGL.log, and the knowledge base (bgl/kb)
baselines/      template rules, logistic regression, DeepLog, LogRobust, LogPrompt, RAGLog
data/           test cut (bgl_test_v1) and validation cut (bgl_val_v1)
results/        scores behind the tables and figures of the article (CSV)
make_results.py tables and figures from your own runs
plot_figures.py figures of the article from results/
```

Each segment folder in `data/` has `logs.json` (no labels) and `ground_truth.json`. `fault_id` is the
number in `category_map.json` and in the `# Anomaly ID` headings of `bgl/kb/bgl_fault_definitions.md`.

## Setup

Python 3.10 or newer.

```
pip install -r requirements.txt
```

`torch` and `scikit-learn` are needed only for `baselines/dl.py`. The raw log is needed for the
baselines and for rebuilding the cuts, not for running the framework. Download BGL from
[Loghub](https://github.com/logpai/loghub) and put it at `data/BGL/BGL.log`.

A check that needs neither a model nor a network:

```
cd framework
python tests/test_openai_path.py
python run_experiment.py config.mock.json --run_name mock --limit_segments 1 --limit_blocks 1
```

## Running the framework

The framework talks to any OpenAI-compatible server (we used vLLM). Copy
`framework/config.example.json` to `framework/config.local.json`, fill in the server address, the
model names and the embedding model, and put the key in the environment variable `LLM_API_KEY`.

```
cd framework
python run_experiment.py config.local.json --run_name exp1
python analyze.py ../runs/exp1 ../data/bgl_test_v1
```

A run can be interrupted and started again with the same command; finished blocks are skipped. Blocks
that failed because of a server error are not saved, so repeat the command until it prints
`FAILED=0`. One variant with one model takes about 1,100 to 2,700 calls per repetition, so try
`--limit_segments 2 --limit_blocks 2` first. For Nemotron we also set
`"extra_body": {"chat_template_kwargs": {"enable_thinking": false}}` under `api`.

The variants in the config are the ablations of the article:

| variant | difference |
|---|---|
| `full` | 8 retrieved definitions per window, orchestrator with both tools |
| `rag_all` | every window gets all 41 definitions |
| `no_rag` | agents see only the list of fault names |
| `single_agent` | one agent reads the whole block |
| `no_orchestrator` | union of the agents' reports |
| `orch_no_tools`, `orch_only_logs`, `orch_only_doc` | orchestrator without tools or with one tool |

## Running the baselines

```
cd baselines
python rules.py
python dl.py --method all --device cuda --seed 0 --rep 0
python llm_baselines.py ../framework/config.local.json --method all
python ../framework/analyze.py ../runs/baselines ../data/bgl_test_v1
```

`rules.py` holds the two rule baselines. We ran `dl.py` with seeds 0, 1 and 2. DeepLog, LogRobust and
logistic regression are our own implementations; LogRobust uses hashed word vectors by default instead
of FastText. The LogPrompt prompt is the published one. The RAGLog paper does not print its prompt, so
`prompts/raglog.txt` is a reconstruction. Baselines that do not name a fault are scored with
`EvUntyped_F1` and `Bin_F1` only.

`external.py` and `adapters.py` convert the windows for the published LogLLM and LogBERT code and read
their predictions back. The article does not report results for these two; the changes their code needs
are listed at the top of `adapters.py`.

## Tables and figures

From your own runs:

```
python make_results.py --exp runs/exp1 --baselines runs/baselines --ref_model <model name>
```

This also tags each event by whether its message template occurs in the training period and rescores
the runs for event gaps of 1 and 20 records. The output goes to `output/`.

Column names in the CSV files: `F1` is the typed measure of the article, `Ev_F1` and `EvUntyped_F1`
are event F1 with and without the fault type, `Bin_F1` is F1 over 100-record windows, `Union_F1` is F1
before the orchestrator, and `Expl_*` are the explanation checks.

## Rebuilding the data

```
cd bgl
python select_segments.py ../data/BGL/BGL.log ../data/bgl_test_v1
python select_segments.py ../data/BGL/BGL.log ../data/bgl_val_v1 --region val --n_alert 6 --n_clean 2
python category_templates.py ../data/BGL/BGL.log train_templates.json
```

## Knowledge base

`bgl/kb` has one definition for each of the 41 alert categories and a short description of the
machine. The log signatures come from the training period only (`train_templates.json`). Six
categories (APPOUT, APPTO, KERNSERV, KERNTLBE, LINKBLL, MONILL) never occur there, so their
definitions are based on the category name alone.

## Data source

The BGL log was collected at Lawrence Livermore National Laboratory and is distributed by Loghub.
If you use it, please cite:

- A. Oliner, J. Stearley, What supercomputers say: a study of five system logs, DSN 2007.
- J. Zhu, S. He, P. He, J. Liu, M. R. Lyu, Loghub: a large collection of system log datasets for
  AI-driven log analytics, ISSRE 2023.

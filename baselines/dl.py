"""Classical learning baselines (binary, type-agnostic). Trained ONLY on the training region
(BGL.log lines 1..3,798,370), evaluated on the same test cut as the proposed method.

  deeplog   : Du et al., CCS 2017. LSTM next-log-key prediction trained on normal sequences;
              a test log is anomalous if its key is not among the top-g predictions given the
              previous h keys (or the key was never seen in training). Unsupervised (normal only).
  logrobust : Zhang et al., ESEC/FSE 2019. Semantic vectors of log templates (TF-IDF weighted
              word vectors; here hashed word vectors or the RAG embedder) + attention BiLSTM,
              supervised window classification. Robust to unseen templates.
  lr        : He et al., ISSRE 2016 ("Experience report"). Log-key count vector per window +
              logistic regression (class-balanced). Supervised.

Window baselines (logrobust, lr) classify the same non-overlapping 100-log windows that
framework/analyze.py uses for Bin_F1, so their Bin_* numbers are exact window classification.
A positive window marks all of its logs (fault_id = -1).

Usage: python dl.py --method deeplog|logrobust|lr|all [--run_name baselines] [--device cuda]
Needs: torch (deeplog, logrobust), scikit-learn (lr).
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import time

import numpy as np

import common

WIN = 100   # = analyze.py --bin_window


# --------------------------------------------------------------------------- helpers
def key_vocab(keys: dict, top: int | None = None, normal_only=False):
    """key -> model index (0 = PAD, 1 = UNK, 2.. = keys by frequency)."""
    items = []
    for k, v in keys.items():
        n = v["labels"].get("-", 0) if normal_only else v["n"]
        if n > 0:
            items.append((n, k))
    items.sort(reverse=True)
    if top:
        items = items[:top]
    return {k: i + 2 for i, (_n, k) in enumerate(items)}


def remap(train_ids: np.ndarray, keys: dict, vocab: dict) -> np.ndarray:
    lut = np.ones(len(keys) + 1, dtype=np.int32)        # default UNK
    for k, v in keys.items():
        if k in vocab:
            lut[v["id"]] = vocab[k]
    return lut[train_ids]


def windows(n: int, size: int, stride: int):
    return range(0, max(n - size + 1, 1), stride)


def seg_window_flags(logs, preds):
    """preds: list of bool per WIN-window aligned at segment start -> flags dict."""
    flags = {}
    for w, p in enumerate(preds):
        if p:
            for l in logs[w * WIN:(w + 1) * WIN]:
                flags[int(l["log_id"])] = -1
    return flags


def torch_device(name):
    import torch
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


# --------------------------------------------------------------------------- DeepLog
def run_deeplog(segments, a):
    import torch
    import torch.nn as nn
    dev = torch_device(a.device)
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    c = common.train_cache()
    vocab = key_vocab(c["keys"], top=a.deeplog_vocab, normal_only=True)
    V = len(vocab) + 2
    seq = remap(c["ids"], c["keys"], vocab)
    normal = (c["lab"] == 0).astype(np.int32)
    h = a.h
    # positions i whose window [i-h, i] is fully normal
    csum = np.concatenate([[0], np.cumsum(normal)])
    pos = np.arange(h, len(seq))
    ok = (csum[pos + 1] - csum[pos - h]) == h + 1
    pos = pos[ok]
    if a.max_train and len(pos) > a.max_train:
        pos = rng.choice(pos, a.max_train, replace=False)
    X = np.stack([seq[pos - h + j] for j in range(h)], axis=1).astype(np.int64)
    Y = seq[pos].astype(np.int64)
    print(f"deeplog: vocab {V}, train samples {len(Y)}, device {dev}")

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(V, 64, padding_idx=0)
            self.lstm = nn.LSTM(64, a.hidden, num_layers=2, batch_first=True)
            self.out = nn.Linear(a.hidden, V)

        def forward(self, x):
            o, _ = self.lstm(self.emb(x))
            return self.out(o[:, -1])

    m = M().to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    lossf = nn.CrossEntropyLoss()
    Xt, Yt = torch.from_numpy(X), torch.from_numpy(Y)
    for ep in range(a.epochs):
        perm = torch.randperm(len(Yt))
        tot = 0.0
        m.train()
        for s in range(0, len(perm), a.batch):
            idx = perm[s:s + a.batch]
            opt.zero_grad()
            loss = lossf(m(Xt[idx].to(dev)), Yt[idx].to(dev))
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        print(f"  epoch {ep + 1}/{a.epochs} loss {tot / len(perm):.4f}")
    m.eval()
    out = {}
    with torch.no_grad():
        for name, logs in segments:
            ids = np.array([vocab.get(common.test_key(l["message"]), 1) for l in logs], dtype=np.int64)
            padded = np.concatenate([np.zeros(h, dtype=np.int64), ids])
            ctx = np.stack([padded[i:i + h] for i in range(len(ids))])
            top = []
            for s in range(0, len(ctx), 4096):
                logits = m(torch.from_numpy(ctx[s:s + 4096]).to(dev))
                top.append(torch.topk(logits, min(a.g, V), dim=1).indices.cpu().numpy())
            top = np.concatenate(top)
            flags = {}
            for i, l in enumerate(logs):
                if ids[i] == 1 or ids[i] not in top[i]:
                    flags[int(l["log_id"])] = -1
            out[name] = flags
    return out, {"vocab": V, "train_samples": int(len(Y)), "h": h, "g": a.g, "epochs": a.epochs}


# --------------------------------------------------------------------------- semantic vectors
_tok = re.compile(r"[A-Za-z]{2,}")


def hashed_vec(text: str, dim: int) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    for t in _tok.findall(text.lower()):
        hsh = int(hashlib.md5(t.encode()).hexdigest(), 16)
        v[hsh % dim] += 1.0 if (hsh >> 64) % 2 else -1.0
    n = np.linalg.norm(v)
    return v / n if n else v


def semantic_matrix(texts: list[str], a) -> np.ndarray:
    """Row i = semantic vector of texts[i]. hashing (offline) or the RAG embedder (config)."""
    if a.sem == "hashing":
        return np.stack([hashed_vec(t, a.sem_dim) for t in texts])
    import json
    common.add_repo_paths()
    from retrieval import make_embedder
    with open(a.config, encoding="utf-8") as f:
        emb = make_embedder(json.load(f)["embedding"])
    rows = []
    for s in range(0, len(texts), 64):
        rows.append(np.asarray(emb.embed(texts[s:s + 64]), dtype=np.float32))
        if s % 6400 == 0:
            print(f"  embedded {s}/{len(texts)}")
    m = np.concatenate(rows)
    return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)


def window_data(c, stride):
    ids, lab = c["ids"], c["lab"]
    starts = np.array(list(windows(len(ids), WIN, stride)))
    alert = (lab > 0).astype(np.int32)
    cs = np.concatenate([[0], np.cumsum(alert)])
    y = ((cs[starts + WIN] - cs[starts]) > 0).astype(np.int64)
    return starts, y


# --------------------------------------------------------------------------- LogRobust
def run_logrobust(segments, a):
    import torch
    import torch.nn as nn
    dev = torch_device(a.device)
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    c = common.train_cache()
    keys = c["keys"]
    # vocabulary = training keys + test keys (test keys only get a semantic vector, no label)
    test_keys = sorted({common.test_key(l["message"]) for _n, logs in segments for l in logs} - set(keys))
    all_keys = [None] * (len(keys) + 1)
    for k, v in keys.items():
        all_keys[v["id"]] = k
    test_index = {k: len(all_keys) + i for i, k in enumerate(test_keys)}
    texts = ["" if k is None else k.replace("|", " ") for k in all_keys] + [k.replace("|", " ") for k in test_keys]
    print(f"logrobust: {len(texts)} templates ({len(test_keys)} only in test), semantic={a.sem}")
    E = semantic_matrix(texts, a)
    E[0] = 0
    starts, y = window_data(c, a.stride)
    pos_i, neg_i = np.where(y == 1)[0], np.where(y == 0)[0]
    print(f"  train windows {len(y)} (anomalous {len(pos_i)})")
    ids = c["ids"].astype(np.int64)

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding.from_pretrained(torch.from_numpy(E), freeze=True)
            self.lstm = nn.LSTM(E.shape[1], a.hidden, batch_first=True, bidirectional=True)
            self.att = nn.Linear(2 * a.hidden, 1)
            self.out = nn.Linear(2 * a.hidden, 2)

        def forward(self, x):
            o, _ = self.lstm(self.emb(x))
            w = torch.softmax(self.att(torch.tanh(o)).squeeze(-1), dim=1)
            return self.out((o * w.unsqueeze(-1)).sum(1))

    m = M().to(dev)
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=1e-3)
    wpos = len(neg_i) / max(len(pos_i), 1)
    lossf = nn.CrossEntropyLoss(weight=torch.tensor([1.0, float(min(wpos, 50.0))], device=dev))
    offs = np.arange(WIN)
    for ep in range(a.epochs):
        perm = rng.permutation(len(y))
        m.train()
        tot = 0.0
        for s in range(0, len(perm), a.batch):
            b = perm[s:s + a.batch]
            x = torch.from_numpy(ids[starts[b][:, None] + offs]).to(dev)
            opt.zero_grad()
            loss = lossf(m(x), torch.from_numpy(y[b]).to(dev))
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        print(f"  epoch {ep + 1}/{a.epochs} loss {tot / len(perm):.4f}")
    m.eval()
    out = {}
    with torch.no_grad():
        for name, logs in segments:
            seq = []
            for l in logs:
                k = common.test_key(l["message"])
                seq.append(keys[k]["id"] if k in keys else test_index[k])
            seq = np.array(seq, dtype=np.int64)
            n_w = (len(seq) + WIN - 1) // WIN
            pad = np.zeros(n_w * WIN, dtype=np.int64)
            pad[:len(seq)] = seq
            pred = m(torch.from_numpy(pad.reshape(n_w, WIN)).to(dev)).argmax(1).cpu().numpy()
            out[name] = seg_window_flags(logs, pred.astype(bool))
    return out, {"templates": len(texts), "train_windows": int(len(y)), "stride": a.stride,
                 "semantic": a.sem, "epochs": a.epochs}


# --------------------------------------------------------------------------- LR (count vectors)
def run_lr(segments, a):
    from scipy.sparse import csr_matrix
    from sklearn.linear_model import LogisticRegression
    c = common.train_cache()
    keys = c["keys"]
    vocab = key_vocab(keys)
    V = len(vocab) + 2
    seq = remap(c["ids"], keys, vocab)
    starts, y = window_data(c, a.stride)

    def count_matrix(id_windows):
        rows, cols = [], []
        for r, w in enumerate(id_windows):
            rows.extend([r] * len(w))
            cols.extend(w.tolist())
        m = csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(len(id_windows), V))
        m.sum_duplicates()
        return m

    X = count_matrix([seq[s:s + WIN] for s in starts])
    print(f"lr: {X.shape[0]} train windows, {V} keys, anomalous {int(y.sum())}")
    clf = LogisticRegression(class_weight="balanced", max_iter=2000, C=1.0)
    clf.fit(X, y)
    out = {}
    for name, logs in segments:
        ids = np.array([vocab.get(common.test_key(l["message"]), 1) for l in logs])
        wins = [ids[i:i + WIN] for i in range(0, len(ids), WIN)]
        out[name] = seg_window_flags(logs, clf.predict(count_matrix(wins)).astype(bool))
    return out, {"keys": V, "train_windows": int(len(y)), "stride": a.stride}


METHODS = {"deeplog": run_deeplog, "logrobust": run_logrobust, "lr": run_lr}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="all", choices=list(METHODS) + ["all"])
    ap.add_argument("--segments_dir", default=common.DEFAULT_SEGMENTS)
    ap.add_argument("--runs_dir", default=common.DEFAULT_RUNS)
    ap.add_argument("--run_name", default="baselines")
    ap.add_argument("--rep", type=int, default=0, help="repeat index (use different --seed per rep)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--hidden", type=int, default=64)
    # DeepLog (paper defaults h=10, g=9)
    ap.add_argument("--h", type=int, default=10)
    ap.add_argument("--g", type=int, default=9)
    ap.add_argument("--deeplog_vocab", type=int, default=2000, help="most frequent normal keys; rest = UNK")
    ap.add_argument("--max_train", type=int, default=500_000, help="max DeepLog training samples (0 = all)")
    # window models
    ap.add_argument("--stride", type=int, default=WIN, help="training window stride (test windows never overlap)")
    ap.add_argument("--sem", default="hashing", choices=["hashing", "embedder"])
    ap.add_argument("--sem_dim", type=int, default=300)
    ap.add_argument("--config", default=os.path.join(common.ROOT, "framework", "config.example.json"),
                    help="config whose 'embedding' block is used with --sem embedder")
    ap.add_argument("--limit_segments", type=int)
    a = ap.parse_args()
    segs = common.load_segments(a.segments_dir, limit=a.limit_segments)
    run_dir = os.path.join(a.runs_dir, a.run_name)
    for meth in (METHODS if a.method == "all" else [a.method]):
        t0 = time.time()
        res, meta = METHODS[meth](segs, a)
        for name, logs in segs:
            common.write_run(run_dir, meth, "trained", name, logs, res[name], rep=a.rep)
        meta.update(method=meth, seed=a.seed, rep=a.rep, seconds=round(time.time() - t0, 1),
                    flagged_logs=sum(len(v) for v in res.values()))
        common.save_run_meta(run_dir, f"{meth}_rep{a.rep}", meta)
        print(f"{meth}: flagged {meta['flagged_logs']} logs, {meta['seconds']} s")
    print(f"score: python ../framework/analyze.py {run_dir} {a.segments_dir}")


if __name__ == "__main__":
    main()

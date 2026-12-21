"""Explanation-grounding metrics (used by analyze.py).

The method must justify every fault by quoting the matching log record verbatim (prompt
"evidence rule"), and the orchestrator explains which faults it kept/pruned. These metrics
check those explanations automatically against the logs and the knowledge base — no LLM
judge, no human labels:

  Expl_quote_grounded   orchestrator quotes found verbatim in the block's logs / all quotes
                        (1 - this = hallucinated evidence rate)
  Agent_quote_grounded  same for sub-agent reasonings, checked against the agent's own window
  Expl_fault_explained  final faults with a grounded quote that occurs INSIDE the fault's
                        interval [start_log, end_log] / final faults
  Expl_cited            final faults whose interval contains a log id cited in the reasoning
  Expl_kb_consistent    explained faults whose quote matches the KB "Log signature" of the
                        SAME fault id (>= 60 % of its word tokens) / explained faults
  Quote source (each quote is classified once, in this order):
  Expl_quote_log        found verbatim in a log record of the segment (block or neighbours that
                        retrieve_boundary_logs can return)
  Expl_quote_kb         otherwise found in the knowledge base text (definitions, signatures with
                        <N>/<HEX>/... placeholders as wildcards, tags, overview)
  Expl_quote_unsupported in neither: paraphrase or invented evidence (upper bound of fabrication)
  Agent_quote_log / _kb / _unsupported   the same for the sub-agents
Blocks without reasoning text (baselines) are skipped; the columns are then empty.
Quotes are spans of >= 6 characters in '...', "...", ‘...’ or “...”; "..." inside a quote
splits it into parts that must all be present. Comparison is case/whitespace-insensitive.
"""
from __future__ import annotations

import os
import re
from collections import defaultdict

_QUOTE = re.compile(r"""(?:^|(?<=[\s(\[:=,]))['"‘“]([^'"‘’“”\n]{6,300}?)['"’”](?=[\s.,;:)\]!?]|$)""")
_LOGREF = re.compile(r"\b(?:log(?:_id)?s?|lines?|records?|ids?)\s*#?\s*(\d+)(?:\s*(?:-|–|to|\.\.)\s*(\d+))?", re.I)
_TOK = re.compile(r"[a-z][a-z0-9_]{2,}")


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").lower()).strip()


def quotes(text: str) -> list[str]:
    return [q.strip() for q in _QUOTE.findall(text or "") if q.strip()]


def cited_ids(text: str) -> set[int]:
    out = set()
    for a, b in _LOGREF.findall(text or ""):
        a = int(a)
        b = int(b) if b else a
        if 0 <= b - a <= 500:
            out.update(range(a, b + 1))
        else:
            out.add(a)
    return out


def _parts(q: str) -> list[str]:
    return [p for p in (norm(x) for x in re.split(r"\.\.\.|…", q)) if len(p) >= 3]


def found_in(q: str, msgs: list[str]) -> bool:
    parts = _parts(q)
    return bool(parts) and any(all(p in m for p in parts) for m in msgs)


def load_kb_signatures(path: str) -> dict[int, set[str]]:
    """fault id -> word tokens of its 'Log signature' and 'Tag' lines."""
    sig: dict[int, set[str]] = defaultdict(set)
    cur = None
    with open(path, encoding="utf-8") as f:
        for line in f:
            m = re.match(r"#\s*Anomaly ID:\s*(\d+)", line)
            if m:
                cur = int(m.group(1))
                continue
            if cur is not None and re.match(r"(Log signature|Tag)\s*:", line, re.I):
                sig[cur] |= set(_TOK.findall(line.split(":", 1)[1].lower()))
    return dict(sig)


def kb_match(q: str, fid: int, kb: dict[int, set[str]]) -> bool:
    toks = set(_TOK.findall(q.lower()))
    if not toks or fid not in kb:
        return False
    return len(toks & kb[fid]) / len(toks) >= 0.6


_PLACEHOLDER = re.compile(r"<(?:N|HEX|IP|LOC|PATH|\*)>", re.I)


class KBText:
    """Normalised knowledge-base text plus its quoted log signatures as wildcard patterns."""

    def __init__(self, paths: list[str]):
        raw = ""
        for p in paths:
            with open(p, encoding="utf-8") as f:
                raw += "\n" + f.read()
        self.text = norm(raw)
        self.lines = [norm(l) for l in raw.splitlines() if l.strip()]
        pats = []
        for sig in re.findall(r"\"([^\"\n]{4,})\"", raw):
            if _PLACEHOLDER.search(sig):
                body = r"\s*".join(re.escape(norm(x)) if x.strip() else "" for x in _PLACEHOLDER.split(sig))
                pats.append(re.compile(body.replace(r"\ ", r"\s*")))
        self.patterns = pats

    def contains(self, q: str) -> bool:
        parts = _parts(q)
        if not parts:
            return False
        if all(p in self.text for p in parts):
            return True
        n = norm(_PLACEHOLDER.sub(" ", q))
        if len(n) >= 6 and all(x.strip() in self.text for x in re.split(r"\s{2,}", n) if x.strip()):
            return True
        return any(pt.search(norm(q)) for pt in self.patterns)


def load_kb_text(fault_defs_path: str) -> KBText | None:
    """All .md files of the KB directory that holds the fault definitions."""
    if not fault_defs_path or not os.path.exists(fault_defs_path):
        return None
    d = os.path.dirname(os.path.abspath(fault_defs_path))
    files = sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith(".md") and f != "README.md")
    return KBText(files)


class ExplainCounter:
    KEYS = ("q", "q_ok", "aq", "aq_ok", "faults", "explained", "cited", "kb_ok",
            "q_log", "q_kb", "aq_log", "aq_kb")

    def __init__(self, kb_text: KBText | None = None):
        self.c = dict.fromkeys(self.KEYS, 0)
        self.blocks = 0
        self.kb_text = kb_text

    def _source(self, q: str, local: list[str], seg_msgs: list[str]) -> str:
        if found_in(q, local) or found_in(q, seg_msgs):
            return "log"
        if self.kb_text is not None and self.kb_text.contains(q):
            return "kb"
        return "none"

    def add_block(self, blk: dict, msg_by_id: dict[int, str], kb: dict[int, set[str]], parse_list) -> None:
        text = blk.get("reasoning")
        if not isinstance(text, str) or "sub_decisions" not in blk:
            return
        self.blocks += 1
        lo, hi = blk["block_range"]
        block_msgs = [norm(msg_by_id.get(i, "")) for i in range(lo, hi + 1)]
        seg_msgs = None
        qs = quotes(text)
        grounded = [q for q in qs if found_in(q, block_msgs)]
        self.c["q"] += len(qs)
        self.c["q_ok"] += len(grounded)
        if self.kb_text is not None:
            seg_msgs = list({norm(m) for m in msg_by_id.values()})
            for q in qs:
                src = "log" if q in grounded else self._source(q, [], seg_msgs)
                self.c["q_log"] += src == "log"
                self.c["q_kb"] += src == "kb"
        for s in blk.get("sub_decisions", []):
            wr = s.get("window_range") or [lo, hi]
            wmsgs = [norm(msg_by_id.get(i, "")) for i in range(int(wr[0]), int(wr[1]) + 1)]
            aq = quotes(s.get("reasoning", ""))
            self.c["aq"] += len(aq)
            self.c["aq_ok"] += sum(found_in(q, wmsgs) for q in aq)
            if self.kb_text is not None:
                for q in aq:
                    src = self._source(q, wmsgs, seg_msgs)
                    self.c["aq_log"] += src == "log"
                    self.c["aq_kb"] += src == "kb"
        cites = cited_ids(text)
        for fid, logs in parse_list(blk.get("faults", [])):
            self.c["faults"] += 1
            self.c["cited"] += int(bool(cites & logs))
            inside = [norm(msg_by_id.get(i, "")) for i in sorted(logs)]
            hits = [q for q in grounded if found_in(q, inside)]
            if hits:
                self.c["explained"] += 1
                self.c["kb_ok"] += int(any(kb_match(q, fid, kb) for q in hits))

    def metrics(self) -> dict:
        c = self.c

        def r(a, b):
            return c[a] / c[b] if c[b] else float("nan")
        if not self.blocks:
            return {}
        out = {"Expl_quote_grounded": r("q_ok", "q"), "Agent_quote_grounded": r("aq_ok", "aq"),
               "Expl_fault_explained": r("explained", "faults"), "Expl_cited": r("cited", "faults"),
               "Expl_kb_consistent": r("kb_ok", "explained"), "Expl_quotes": c["q"]}
        if self.kb_text is not None:
            out.update({"Expl_quote_log": r("q_log", "q"), "Expl_quote_kb": r("q_kb", "q"),
                        "Expl_quote_unsupported": (c["q"] - c["q_log"] - c["q_kb"]) / c["q"] if c["q"] else float("nan"),
                        "Agent_quote_log": r("aq_log", "aq"), "Agent_quote_kb": r("aq_kb", "aq"),
                        "Agent_quote_unsupported": (c["aq"] - c["aq_log"] - c["aq_kb"]) / c["aq"] if c["aq"] else float("nan")})
        return out

"""RAG-enhanced multi-agent anomaly detection.

Method (Kadioglu et al., IWSM-MENSURA 2026):
  block -> overlapping sliding windows (with boundary overlap) -> parallel sub-agents
  (each gets its window + retrieved knowledge, returns {fault_id, [start,end]} set and a
  boundary concern) -> orchestrator (union, then merge / prune / adjust with two tools:
  retrieve_boundary_logs, search_target_doc; iterative evidence loop) -> fallback to the
  agent union if the orchestrator cannot decide -> anomaly report per block.

Notes:
  * Prompts are domain-neutral; the system name and description come from the config.
  * rag.mode = "topk" | "all" | "none" selects the retrieval setting (ablation).
  * The fallback uses the structured fields overruled_agents / pruned.
  * Ablation switches: orchestrator.enabled, orchestrator.tools, agents.single_agent.
  * Token usage is recorded for the cost analysis.
"""
from __future__ import annotations

import asyncio
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any


# ============================================================================
# Data structures
# ============================================================================

@dataclass
class LogEntry:
    log_id: int
    timestamp: str
    severity: str
    message: str

    def to_text(self) -> str:
        return f"[{self.log_id}] {self.timestamp} {self.severity}: {self.message}"


@dataclass
class FaultInstance:
    fault_id: int
    start_log: int
    end_log: int

    def to_dict(self) -> dict:
        return {"fault_id": self.fault_id, "start_log": self.start_log, "end_log": self.end_log}


@dataclass
class AgentDecision:
    agent_id: int
    window_range: tuple[int, int]
    decision: str
    confidence: float
    faults: list[FaultInstance]
    boundary_concern: bool
    reasoning: str
    parse_ok: bool = True
    usage: dict = field(default_factory=dict)
    infra_error: str = ""      # transport/API failure (NOT a model output) -> block is retried


@dataclass
class BlockResult:
    decision: str
    confidence: float
    faults: list[FaultInstance]
    overruled_agents: list[int]
    pruned: list[dict]
    block_range: tuple[int, int]
    n_sub_agents: int
    agent_union: list[FaultInstance]
    sub_decisions: list[dict]
    tool_calls: list[dict]
    reasoning: str
    fallback_used: bool
    orchestrator_rounds: int
    usage: dict
    infra_error: str = ""      # non-empty -> result must not be scored; runner retries the block


# ============================================================================
# Windowing (Eqs. 2-3)
# ============================================================================

def split_into_blocks(logs: list[LogEntry], block_size: int) -> list[tuple[int, list[LogEntry]]]:
    return [(s, logs[s:s + block_size]) for s in range(0, len(logs), block_size)]


def make_block_windows(block_logs, all_logs, block_start_idx, window_size, stride,
                       boundary_overlap) -> list[list[LogEntry]]:
    n = len(block_logs)
    windows = []
    i = 0
    while i < n:
        ws, we = i, min(n, i + window_size)
        gs, ge = block_start_idx + ws, block_start_idx + we
        if ws == 0:
            gs = max(0, gs - boundary_overlap)
        if we == n:
            ge = min(len(all_logs), ge + boundary_overlap)
        windows.append(all_logs[gs:ge])
        if we >= n:
            break
        i += stride
    return windows or [block_logs]


# ============================================================================
# Parsing helpers
# ============================================================================

def extract_json(content: str) -> dict:
    if not content:
        return {}
    cleaned = re.sub(r"<(think|thought)>.*?</(?:think|thought)>", "", content, flags=re.DOTALL).strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned.strip())
    try:
        v = json.loads(cleaned)
        return v if isinstance(v, dict) else {}
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if m:
            try:
                v = json.loads(m.group())
                return v if isinstance(v, dict) else {}
            except json.JSONDecodeError:
                return {}
    return {}


def parse_faults(parsed: dict, clip: tuple[int, int] | None = None,
                 valid_ids: set[int] | None = None) -> list[FaultInstance]:
    raw = parsed.get("faults", parsed.get("bulunan_hatalar", []))
    out = []
    if not isinstance(raw, list):
        return out
    for h in raw:
        if not isinstance(h, dict):
            continue
        fid = h.get("fault_id", h.get("id"))
        b = h.get("start_log", h.get("baslangic_log", h.get("start")))
        e = h.get("end_log", h.get("bitis_log", h.get("end")))
        try:
            fid, b, e = int(fid), int(b), int(e)
        except (TypeError, ValueError):
            continue
        if valid_ids is not None and fid not in valid_ids:
            continue
        if b > e:
            b, e = e, b
        if clip is not None:
            b, e = max(b, clip[0]), min(e, clip[1])
            if b > e:
                continue
        out.append(FaultInstance(fid, b, e))
    return out


def union_faults(lists: list[list[FaultInstance]]) -> list[FaultInstance]:
    by_id: dict[int, list[tuple[int, int]]] = {}
    for lst in lists:
        for f in lst:
            by_id.setdefault(f.fault_id, []).append((f.start_log, f.end_log))
    out = []
    for fid, rs in by_id.items():
        rs.sort()
        merged: list[list[int]] = []
        for b, e in rs:
            if merged and b <= merged[-1][1] + 1:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([b, e])
        out += [FaultInstance(fid, b, e) for b, e in merged]
    return sorted(out, key=lambda f: (f.start_log, f.fault_id))


def _add_usage(acc: dict, u: dict | None):
    if not u:
        return
    acc["prompt_tokens"] = acc.get("prompt_tokens", 0) + int(u.get("prompt_tokens", 0))
    acc["completion_tokens"] = acc.get("completion_tokens", 0) + int(u.get("completion_tokens", 0))
    acc["calls"] = acc.get("calls", 0) + 1


# ============================================================================
# Prompts
# ============================================================================

SUB_AGENT_SYSTEM = """You are an anomaly-detection agent for {system_name}.
{system_description}

You receive (1) a window of runtime log records and (2) knowledge retrieved from the
system documentation, including NUMBERED FAULT DEFINITIONS. Each fault definition has a
numeric fault_id.

Your task:
1. Using ONLY the numbered fault definitions, decide whether any defined fault occurs in
   the window.
2. For each fault instance you find, output its fault_id and the log interval
   [start_log, end_log] using the real log_id values shown in brackets. A single-record
   fault has start_log = end_log.
3. If a suspected fault lies near the end/start of the window and may continue into the
   neighbouring window, set boundary_concern = true.
4. Give a confidence in [0, 1]; keep it low if unsure.

Interval rules:
- start_log is the first record that shows the fault; end_log is the last record that
  shows it. Do not stop early if the faulty pattern continues.
- Adjacent faults with DIFFERENT fault_ids must be reported separately.
{interval_guidance}
Evidence rule: only report a fault if you can quote the matching record text verbatim
from the window; never infer a message that is not literally present.

Critical rules:
- Every reported fault MUST have a fault_id from the definitions. If a region cannot be
  matched to a definition, do not report it.
- Do not report records only because they "look unusual".
- The severity label alone is NOT decisive: many records with a high severity are normal
  diagnostic output, and faults may appear at any severity. Match the message content and
  component against the fault definitions.
- If no fault is found, return decision "normal" and an empty list.

Output ONLY this JSON (no other text):
{{"decision":"anomaly"|"normal","confidence":0.0-1.0,"faults":[{{"fault_id":1,"start_log":20,"end_log":24}}],"boundary_concern":true|false,"reasoning":"short justification naming the matched definition"}}"""


ORCHESTRATOR_SYSTEM = """You are the final-decision orchestrator for anomaly detection in {system_name}.
Sub-agents analysed overlapping windows of one log BLOCK. Each returned fault instances
{{fault_id, start_log, end_log}} with a confidence, a boundary concern flag and a reasoning.
Fault ids refer to NUMBERED fault definitions in the system documentation.

Core principle: you are a VERIFICATION and FILTERING layer. Sub-agents saw only local
windows and can be noisy; some reported faults are wrong. Using tool evidence you must
(a) PRUNE unsupported faults, (b) ADJUST interval boundaries, (c) MERGE fragments of the
same fault, (d) KEEP correct faults. Blindly approving everything adds no value; pruning is
as important as keeping.

PRUNE a fault (list it in "pruned" with a reason) when:
- search_target_doc or retrieve_boundary_logs shows the region is normal / consistent
  with the specification;
- the agent's reasoning does not rest on a specific fault definition and you cannot
  confirm it with a tool;
- only one of several agents that saw the same region reported it and a tool check does
  not confirm it;
- the fault_id clearly contradicts its definition (wrong message, wrong component).

KEEP / ADJUST a fault when:
- it clearly matches a fault definition and is supported by evidence;
- it touches the block/window boundary: use retrieve_boundary_logs to inspect the
  neighbourhood and set the true start/end;
- several intervals of the same fault_id are adjacent/overlapping: merge them.

Balance: do not prune well-supported faults (hurts recall); do not keep unsupported ones
(hurts precision). When in doubt, use a tool; if still unclear, keep only faults that match
a definition clearly.

Procedure:
1. Start from the union of the agents' faults.
2. Use retrieve_boundary_logs for boundary cases / raw evidence.
3. Use search_target_doc to check a fault definition or whether a pattern is expected.
4. When you have enough evidence, STOP calling tools and output the final JSON.

{interval_guidance}
Verification: when you inspect raw records with retrieve_boundary_logs, check that the
record text literally matches the fault definition; prune faults whose cited text is not
present in the retrieved records.

Consistency rules:
- decision "anomaly"  => faults must be non-empty.
- decision "normal"   => faults must be [] (valid if you pruned everything with reasons).
- Anything you call normal/invalid in your reasoning must not be in "faults".
- Use only log ids inside the block range.

FINAL OUTPUT (JSON only):
{{"decision":"anomaly"|"normal","confidence":0.0-1.0,"faults":[{{"fault_id":1,"start_log":20,"end_log":24}}],"overruled_agents":[agent_id,...],"pruned":[{{"fault_id":1,"start_log":20,"end_log":24,"reason":"..."}}],"reasoning":"which faults were kept/pruned/adjusted and which tool evidence supports it, citing log ids and fault definitions"}}"""


TOOL_SCHEMAS = {
    "retrieve_boundary_logs": {
        "type": "function",
        "function": {
            "name": "retrieve_boundary_logs",
            "description": ("Return the raw log records with log_id in [start_id, end_id]. Use it to "
                            "look around a flagged region or across a window/block boundary. Keep "
                            "the range small (flag +/- 10-15 records; max {max_logs} records)."),
            "parameters": {"type": "object", "properties": {
                "start_id": {"type": "integer", "description": "first log id (inclusive)"},
                "end_id": {"type": "integer", "description": "last log id (inclusive)"}},
                "required": ["start_id", "end_id"]},
        },
    },
    "search_target_doc": {
        "type": "function",
        "function": {
            "name": "search_target_doc",
            "description": ("Semantic search over the target document (system specification and "
                            "numbered fault definitions). Use it to verify whether a flagged pattern "
                            "matches a fault definition or is expected behaviour."),
            "parameters": {"type": "object", "properties": {
                "query": {"type": "string", "description": "natural-language query"},
                "k": {"type": "integer", "description": "number of sections", "default": 5}},
                "required": ["query"]},
        },
    },
}


def _tool_schemas(enabled: list[str], max_logs: int) -> list[dict]:
    out = []
    for name in enabled:
        s = json.loads(json.dumps(TOOL_SCHEMAS[name]))
        s["function"]["description"] = s["function"]["description"].replace("{max_logs}", str(max_logs))
        out.append(s)
    return out


# ============================================================================
# Sub-agent (Sec. 3.5)
# ============================================================================

def _sub_agent_user(window: list[LogEntry], context: list[str]) -> str:
    ctx = "\n---\n".join(context) if context else "(no documentation retrieved)"
    logs = "\n".join(l.to_text() for l in window)
    return (f"## Retrieved documentation and fault definitions:\n{ctx}\n\n"
            f"## Log window ({window[0].log_id}..{window[-1].log_id}):\n{logs}")


def _sys_fmt(cfg: dict) -> dict:
    d = {"system_name": "the monitored system", "system_description": "", "interval_guidance": ""}
    d.update(cfg.get("system", {}))
    return d


async def run_sub_agent(client, agent_id: int, window: list[LogEntry], context: list[str],
                        model: str, cfg: dict, valid_ids: set[int]) -> AgentDecision:
    win = (window[0].log_id, window[-1].log_id)
    usage: dict = {}
    sysmsg = SUB_AGENT_SYSTEM.format(**_sys_fmt(cfg))
    try:
        resp = await client.chat(model=model, temperature=cfg["agents"]["temperature"],
                                 messages=[{"role": "system", "content": sysmsg},
                                           {"role": "user", "content": _sub_agent_user(window, context)}])
        _add_usage(usage, resp.get("usage"))
        parsed = extract_json(resp.get("content", ""))
        if not parsed:
            return AgentDecision(agent_id, win, "normal", 0.5, [], False,
                                 "unparseable response", parse_ok=False, usage=usage)
        faults = parse_faults(parsed, clip=win, valid_ids=valid_ids)
        return AgentDecision(agent_id, win, "anomaly" if faults else "normal",
                             float(parsed.get("confidence", 0.5) or 0.5), faults,
                             bool(parsed.get("boundary_concern", False)),
                             str(parsed.get("reasoning", "")), usage=usage)
    except Exception as e:  # noqa: BLE001 - one failing agent must not stop the block
        msg = f"{type(e).__name__}: {str(e)[:150]}"
        return AgentDecision(agent_id, win, "normal", 0.0, [], False, f"error: {msg}",
                             parse_ok=False, usage=usage, infra_error=msg)


# ============================================================================
# Orchestrator (Sec. 3.6)
# ============================================================================

def _orchestrator_user(decisions: list[AgentDecision], block_range: tuple[int, int]) -> str:
    parts = [f"## Block range: logs {block_range[0]}..{block_range[1]}", "## Sub-agent decisions:"]
    for d in decisions:
        parts.append(json.dumps({
            "agent_id": d.agent_id, "window_range": list(d.window_range), "decision": d.decision,
            "confidence": d.confidence, "faults": [f.to_dict() for f in d.faults],
            "boundary_concern": d.boundary_concern, "reasoning": d.reasoning}, ensure_ascii=False))
    parts.append("\nCall retrieve_boundary_logs / search_target_doc if needed, then output the "
                 "final JSON (faults: fault_id + interval).")
    return "\n\n".join(parts)


class OrchestratorTools:
    def __init__(self, logs_by_id: dict[int, LogEntry], kb, max_logs: int = 60):
        self.logs_by_id = logs_by_id
        self.kb = kb
        self.max_logs = max_logs

    def retrieve_boundary_logs(self, start_id: int, end_id: int) -> list[dict]:
        if end_id < start_id:
            start_id, end_id = end_id, start_id
        end_id = min(end_id, start_id + self.max_logs - 1)
        return [asdict(self.logs_by_id[i]) for i in range(start_id, end_id + 1) if i in self.logs_by_id]

    def search_target_doc(self, query: str, k: int = 5) -> list[str]:
        return self.kb.retrieve(query, k=max(1, min(int(k), 10)))

    def dispatch(self, name: str, args: dict) -> Any:
        if name == "retrieve_boundary_logs":
            return self.retrieve_boundary_logs(int(args["start_id"]), int(args["end_id"]))
        if name == "search_target_doc":
            return self.search_target_doc(str(args["query"]), int(args.get("k", 5)))
        raise ValueError(f"unknown tool {name}")


async def run_orchestrator(client, decisions: list[AgentDecision], tools: OrchestratorTools,
                           block_range: tuple[int, int], model: str, cfg: dict,
                           valid_ids: set[int]) -> BlockResult:
    ocfg = cfg["orchestrator"]
    # agent windows overlap the neighbouring blocks (boundary_overlap); the union that is
    # reported / used as fallback for THIS block is clipped to the block range so that a
    # detection is never attributed to two blocks.
    union = [FaultInstance(f.fault_id, max(f.start_log, block_range[0]), min(f.end_log, block_range[1]))
             for f in union_faults([d.faults for d in decisions])
             if f.end_log >= block_range[0] and f.start_log <= block_range[1]]
    sub_summary = [{"agent_id": d.agent_id, "window_range": list(d.window_range),
                    "decision": d.decision, "confidence": d.confidence,
                    "faults": [f.to_dict() for f in d.faults],
                    "boundary_concern": d.boundary_concern, "parse_ok": d.parse_ok,
                    "reasoning": d.reasoning} for d in decisions]
    usage: dict = {}
    for d in decisions:
        for k, v in d.usage.items():
            usage[k] = usage.get(k, 0) + v
    tool_log: list[dict] = []

    agent_errs = "; ".join(f"agent {d.agent_id}: {d.infra_error}" for d in decisions if d.infra_error)

    def mk(decision, conf, faults, overruled, pruned, reasoning, fallback, rounds):
        return BlockResult(decision, conf, faults, overruled, pruned, block_range, len(decisions),
                           union, sub_summary, tool_log, reasoning, fallback, rounds, usage,
                           infra_error=agent_errs)

    if agent_errs:                              # infra failure -> do not spend more calls
        return mk("normal", 0.0, [], [], [], "[skipped: sub-agent infra error]", True, 0)

    if not ocfg.get("enabled", True):          # ablation: raw agent union
        return mk("anomaly" if union else "normal", 1.0, list(union), [], [],
                  "orchestrator disabled (agent union)", False, 0)

    enabled_tools = ocfg.get("tools", ["retrieve_boundary_logs", "search_target_doc"])
    schemas = _tool_schemas(enabled_tools, tools.max_logs)
    messages: list[dict] = [
        {"role": "system", "content": ORCHESTRATOR_SYSTEM.format(**_sys_fmt(cfg))},
        {"role": "user", "content": _orchestrator_user(decisions, block_range)}]
    max_calls = int(ocfg.get("max_tool_calls", 6))
    n_calls = 0
    rounds = 0
    try:
        while True:
            rounds += 1
            allow_tools = bool(schemas) and n_calls < max_calls
            if not allow_tools and n_calls >= max_calls:
                messages.append({"role": "user", "content":
                                 "Tool budget exhausted. Output the final JSON now."})
            resp = await client.chat(model=model, temperature=ocfg["temperature"], messages=messages,
                                     tools=schemas if allow_tools else None)
            _add_usage(usage, resp.get("usage"))
            calls = resp.get("tool_calls") or []
            if calls and allow_tools:
                def _echo(c):
                    raw = c.get("raw")
                    if isinstance(raw, dict) and raw.get("function"):
                        r = json.loads(json.dumps(raw))
                        r.setdefault("type", "function")
                        r["id"] = c["id"]
                        if not isinstance(r["function"].get("arguments"), str):
                            r["function"]["arguments"] = json.dumps(r["function"].get("arguments", {}))
                        return r
                    return {"id": c["id"], "type": "function",
                            "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}
                messages.append({"role": "assistant", "content": resp.get("content") or "",
                                 "tool_calls": [_echo(c) for c in calls]})
                for c in calls:
                    n_calls += 1
                    if c["name"] not in enabled_tools:
                        result: Any = {"error": f"tool {c['name']} not available"}
                    else:
                        try:
                            result = tools.dispatch(c["name"], c["arguments"])
                        except Exception as e:  # noqa: BLE001
                            result = {"error": f"{type(e).__name__}: {e}"}
                    tool_log.append({"name": c["name"], "args": c["arguments"],
                                     "n_results": len(result) if isinstance(result, list) else 0})
                    messages.append({"role": "tool", "tool_call_id": c["id"], "name": c["name"],
                                     "content": json.dumps(result, ensure_ascii=False)})
                if rounds > max_calls + 2:
                    break
                continue

            parsed = extract_json(resp.get("content", ""))
            if not parsed:
                break  # -> fallback below
            faults = union_faults([parse_faults(parsed, clip=block_range, valid_ids=valid_ids)])
            decision = str(parsed.get("decision", "normal")).lower()
            overruled = [x for x in parsed.get("overruled_agents", []) if isinstance(x, int)]
            pruned = parsed.get("pruned", []) if isinstance(parsed.get("pruned"), list) else []
            explicit_prune = bool(overruled or pruned)
            fallback = False
            # "anomaly" but no usable fault list and nothing pruned -> keep agent union
            if decision == "anomaly" and not faults and union and not explicit_prune:
                faults, fallback = list(union), True
            # "normal" with an empty list although agents found faults, and no fault was
            # explicitly pruned/overruled -> the orchestrator did not really decide; keep
            # the agent union.
            if (decision == "normal" and not faults and union and not explicit_prune
                    and ocfg.get("fallback_on_silent_normal", True)):
                faults, decision, fallback = list(union), "anomaly", True
            if decision == "anomaly" and not faults:
                decision = "normal"
            if decision == "normal" and faults:
                decision = "anomaly"
            return mk(decision, float(parsed.get("confidence", 0.5) or 0.5), faults, overruled,
                      pruned, str(parsed.get("reasoning", "")), fallback, rounds)
    except Exception as e:  # noqa: BLE001
        res = mk("anomaly" if union else "normal", 0.3, list(union), [], [],
                 f"[fallback: orchestrator error {type(e).__name__}: {str(e)[:120]}]", True, rounds)
        res.infra_error = f"orchestrator: {type(e).__name__}: {str(e)[:150]}"
        return res
    return mk("anomaly" if union else "normal", 0.4, list(union), [], [],
              "[fallback: orchestrator produced no decision]", True, rounds)


# ============================================================================
# Block pipeline
# ============================================================================

def _window_query(window: list[LogEntry], max_chars: int) -> str:
    seen, parts = set(), []
    for l in window:
        t = re.sub(r"\b(?:0x)?[0-9a-fA-F]{6,}\b|\d+", " ", l.message)
        t = re.sub(r"\s+", " ", t).strip()
        if t not in seen:
            seen.add(t)
            parts.append(t)
    return " | ".join(parts)[:max_chars]


def build_contexts(windows: list[list[LogEntry]], kb, cfg: dict) -> list[list[str]]:
    rcfg = cfg["rag"]
    mode = rcfg.get("mode", "topk")
    if mode == "all":
        defs = kb.fault_definitions()
        return [defs for _ in windows]
    if mode == "none":
        cat = "Fault catalogue (ids only, no definitions):\n" + kb.fault_catalogue()
        return [[cat] for _ in windows]
    k = int(rcfg.get("k", 8))
    qmax = int(rcfg.get("query_max_chars", 4000))
    return kb.retrieve_many([_window_query(w, qmax) for w in windows], k=k,
                            only_faults=bool(rcfg.get("only_faults", False)))


async def process_block(client, block_logs, all_logs, block_start_idx, kb, logs_by_id,
                        cfg: dict, model: str, valid_ids: set[int],
                        semaphore: asyncio.Semaphore | None = None) -> BlockResult:
    acfg = cfg["agents"]
    if acfg.get("single_agent", False):
        windows = make_block_windows(block_logs, all_logs, block_start_idx, len(block_logs),
                                     len(block_logs), cfg["window"]["boundary_overlap"])
    else:
        windows = make_block_windows(block_logs, all_logs, block_start_idx,
                                     cfg["window"]["window_size"], cfg["window"]["stride"],
                                     cfg["window"]["boundary_overlap"])
    try:
        contexts = await asyncio.to_thread(build_contexts, windows, kb, cfg)
    except Exception as e:                      # retrieval/embedding API failure -> infra error
        return BlockResult("normal", 0.0, [], [], [], (block_logs[0].log_id, block_logs[-1].log_id),
                           len(windows), [], [], [], "[skipped: retrieval infra error]", True, 0, {},
                           infra_error=f"retrieval: {type(e).__name__}: {str(e)[:150]}")

    async def guarded(i, w, c):
        if semaphore is None:
            return await run_sub_agent(client, i, w, c, model, cfg, valid_ids)
        async with semaphore:
            return await run_sub_agent(client, i, w, c, model, cfg, valid_ids)

    decisions = await asyncio.gather(*[guarded(i, w, c) for i, (w, c) in enumerate(zip(windows, contexts))])
    block_range = (block_logs[0].log_id, block_logs[-1].log_id)
    tools = OrchestratorTools(logs_by_id, kb, int(cfg["orchestrator"].get("max_logs_per_call", 60)))
    if semaphore is None:
        return await run_orchestrator(client, decisions, tools, block_range, model, cfg, valid_ids)
    async with semaphore:
        return await run_orchestrator(client, decisions, tools, block_range, model, cfg, valid_ids)

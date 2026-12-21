"""Offline test of the OpenAI-compatible code path (HTTP, tool calls, tool_call_id).

Starts a fake /v1/chat/completions server on localhost that
  * answers sub-agent requests (no tools) with a JSON fault list,
  * answers the first orchestrator request with a retrieve_boundary_logs tool call,
  * answers the follow-up (which must contain a role=tool message with the matching
    tool_call_id) with a final decision that prunes one fault.
Run:  python tests/test_openai_path.py
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from agentic_rag import LogEntry, process_block  # noqa: E402
from llm import OpenAICompatClient  # noqa: E402
from retrieval import HashingEmbedder, KnowledgeBase  # noqa: E402

SEEN: list[dict] = []


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append(body)
        msgs = body["messages"]
        if "tools" not in body and not any(m["role"] == "tool" for m in msgs):
            if "orchestrator" in msgs[0]["content"]:   # final round without tools
                content = json.dumps({"decision": "normal", "faults": [], "pruned": [], "reasoning": "x"})
            else:
                content = json.dumps({"decision": "anomaly", "confidence": 0.9, "boundary_concern": False,
                                      "faults": [{"fault_id": 1, "start_log": 5, "end_log": 6},
                                                 {"fault_id": 2, "start_log": 20, "end_log": 20}],
                                      "reasoning": "matched"})
            msg = {"role": "assistant", "content": content}
        elif not any(m["role"] == "tool" for m in msgs):
            msg = {"role": "assistant", "content": None, "tool_calls": [{
                "id": "call_abc", "type": "function",
                "function": {"name": "retrieve_boundary_logs",
                             "arguments": json.dumps({"start_id": 3, "end_id": 8})}}]}
        else:
            tool_msgs = [m for m in msgs if m["role"] == "tool"]
            assert tool_msgs[-1]["tool_call_id"] == "call_abc", tool_msgs[-1]
            assistant = [m for m in msgs if m["role"] == "assistant"][-1]
            assert assistant["tool_calls"][0]["id"] == "call_abc"
            assert isinstance(assistant["tool_calls"][0]["function"]["arguments"], str)
            msg = {"role": "assistant", "content": "```json\n" + json.dumps({
                "decision": "anomaly", "confidence": 0.8,
                "faults": [{"fault_id": 1, "start_log": 4, "end_log": 6}],
                "overruled_agents": [], "pruned": [{"fault_id": 2, "start_log": 20, "end_log": 20,
                                                    "reason": "normal per logs"}],
                "reasoning": "kept 1 (adjusted start), pruned 2"}) + "\n```"}
        out = {"choices": [{"message": msg}], "usage": {"prompt_tokens": 100, "completion_tokens": 10}}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main():
    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    cfg = {
        "system": {"system_name": "TestSys", "system_description": ""},
        "api": {"provider": "openai_compat", "base_url": f"http://127.0.0.1:{srv.server_port}/v1",
                "verify_ssl": False},
        "window": {"block_size": 30, "window_size": 20, "stride": 10, "boundary_overlap": 2},
        "agents": {"temperature": 0.2},
        "orchestrator": {"enabled": True, "tools": ["retrieve_boundary_logs", "search_target_doc"],
                         "max_tool_calls": 6, "temperature": 0.1},
        "rag": {"mode": "topk", "k": 3},
    }
    kb = KnowledgeBase.from_dir(os.path.join(HERE, "..", "..", "bgl", "kb"), HashingEmbedder())
    logs = [LogEntry(i, "t", "INFO", f"msg {i}") for i in range(1, 31)]
    res = asyncio.run(process_block(OpenAICompatClient(cfg), logs, logs, 0, kb,
                                    {l.log_id: l for l in logs}, cfg, "m", {1, 2}))
    srv.shutdown()
    assert [f.to_dict() for f in res.faults] == [{"fault_id": 1, "start_log": 4, "end_log": 6}], res.faults
    assert res.pruned and res.pruned[0]["fault_id"] == 2
    assert not res.fallback_used
    assert len(res.tool_calls) == 1 and res.tool_calls[0]["n_results"] == 6
    assert res.usage["calls"] == len(SEEN)
    print(f"OK: {len(SEEN)} HTTP calls, faults={[f.to_dict() for f in res.faults]}, "
          f"pruned={res.pruned}, usage={res.usage}")


if __name__ == "__main__":
    main()

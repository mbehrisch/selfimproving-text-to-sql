"""Run one Hermes conversation in its own process: python -m birdevolve.hermes_worker request.json

`hermes -z` (0.19) is not used because it starts the first turn while MCP servers are
still connecting, so the database tools can be missing, and it ignores agent.max_turns.
Written against the Hermes version pinned in pyproject.toml.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def main() -> int:
    request = json.loads(Path(sys.argv[1]).read_text("utf-8"))
    from run_agent import AIAgent
    from tools.mcp_tool import discover_mcp_tools

    if "bird" in request["toolsets"]:
        discover_mcp_tools()
    agent = AIAgent(
        base_url=request["base_url"], api_key=request["api_key"], provider="custom",
        model=request["model"], max_iterations=request["max_turns"],
        max_tokens=request["max_tokens"], request_overrides=request["overrides"],
        enabled_toolsets=request["toolsets"], quiet_mode=True, platform="cli",
        skip_context_files=True,
    )
    missing = [n for n in request["need"] if not any(t.endswith(n) for t in agent.valid_tool_names)]
    if missing:
        raise RuntimeError(f"Hermes did not load the tools {missing}")
    result = agent.run_conversation(request["prompt"])
    Path(request["output"]).write_text(json.dumps({
        "text": result.get("final_response") or "",
        "tokens": result.get("total_tokens") or 0,
        "api_calls": result.get("api_calls") or 0,
        "failed": bool(result.get("failed")),
        "error": str(result.get("error") or ""),
    }), "utf-8")
    return 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    # Hermes leaves background threads behind that can delay a normal exit.
    os._exit(code)

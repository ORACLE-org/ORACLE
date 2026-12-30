#!/usr/bin/env python3
"""Convert finished agent runs to vLLM Semantic Router's ``agent-run-recording.v1`` format.

Their ``bench/agent_run_replay/replay.py`` replays recorded runs through a running router.  This
script writes such recordings, one JSON object per line, from the run records of three agents:

==============  ======================  ====================================================
``format``      benchmark               what ``path`` points to
==============  ======================  ====================================================
``mini-swe``    SWE-bench               a mini-SWE-agent trajectory (``*.traj.json``)
``terminus``    Terminal-Bench 2.0      a Harbor trajectory of terminus-2 (``trajectory.json``, ATIF)
``sql-agent``   BIRD                    a JSON file ``{"system", "task", "trace": [{"tools": [...]}]}``
==============  ======================  ====================================================

    python tools/agent_run_recordings.py --index runs.jsonl --out recordings.jsonl

``runs.jsonl`` names the runs, one per line; relative paths are read from its folder:

    {"run_id": "swe-1-large", "task_id": "swe-1", "model": "large", "format": "mini-swe",
     "path": "swe-1.traj.json", "outcome": true, "cost_usd": 0.21}

``outcome`` is the benchmark checker's verdict and may be ``null``, as may ``cost_usd``.  Runs and
recordings hold benchmark tasks and model output: check the dataset's licence before sharing them.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

SCHEMA_VERSION = "agent-run-recording.v1"
TERMINAL_STATE = "\n\nCurrent terminal state:"
Step = Dict[str, Any]
Opening = Tuple[str, str]


class ConversionError(ValueError):
    pass


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):  # OpenAI content parts
        return "\n".join(_text(p.get("text")) if isinstance(p, dict) and "text" in p else _text(p) for p in value)
    return json.dumps(value, ensure_ascii=False)


def _command(call: Dict[str, Any]) -> str:
    """The shell command of one tool call; any other arguments as JSON."""
    args = (call.get("function") or {}).get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return args
    return _text(args["command"]) if isinstance(args, dict) and "command" in args else _text(args)


def _step(reply: str, commands: Iterable[str], observations: Iterable[str]) -> Step:
    step: Step = {"reply": reply}
    command, observation = "\n".join(c for c in commands if c), "\n".join(o for o in observations if o)
    if command:
        step["command"] = command
    if observation:
        step["observation"] = observation
    return step


def from_mini_swe(record: Dict[str, Any]) -> Tuple[Opening, List[Step]]:
    """Every assistant message is a step; the tool or user messages up to the next one are its observation."""
    messages = [m for m in record.get("messages") or [] if m.get("role") != "exit"]  # the exit message repeats the submission
    first = next((i for i, m in enumerate(messages) if m.get("role") == "user"), None)
    if first is None:
        raise ConversionError("the trajectory has no user message")
    system = "\n".join(_text(m.get("content")) for m in messages[:first])
    steps: List[Step] = []
    for i, m in enumerate(messages):
        if i <= first or m.get("role") != "assistant":
            continue
        actions = (m.get("extra") or {}).get("actions")
        commands = [_text(a.get("command")) for a in actions] if actions else [_command(c) for c in m.get("tool_calls") or []]
        observations = []
        for n in messages[i + 1:]:
            if n.get("role") == "assistant":
                break
            observations.append(_text(n.get("content")))
        steps.append(_step(_text(m.get("content")), commands, observations))
    return (system, _text(messages[first].get("content"))), steps


def from_terminus(record: Dict[str, Any]) -> Tuple[Opening, List[Step]]:
    """The first message holds instructions and task.  The terminal's screen at the end of it differs from run
    to run (container id), and the replay needs one opening per task, so it is left out."""
    events = record.get("steps") or []
    task = next((_text(e.get("message")) for e in events if e.get("source") == "user"), "")
    steps = []
    for e in events:
        if e.get("source") != "agent":
            continue
        args = [c.get("arguments") for c in e.get("tool_calls") or []]
        commands = [_text(a["keystrokes"]) if isinstance(a, dict) and "keystrokes" in a else _text(a) for a in args]
        steps.append(_step(_text(e.get("message")), commands, [_text(r.get("content")) for r in (e.get("observation") or {}).get("results") or []]))
    return ("", task.split(TERMINAL_STATE)[0].rstrip()), steps


def from_sql_agent(record: Dict[str, Any]) -> Tuple[Opening, List[Step]]:
    """One step per model call; a tool call reads ``tool(sql)``."""
    steps = []
    for call in record.get("trace") or []:
        tools = call.get("tools") or []
        steps.append(_step(_text(call.get("text")), [f"{t.get('name')}({_text(t.get('sql', t.get('arguments')))})" for t in tools], [_text(t.get("observation")) for t in tools]))
    return (_text(record.get("system")), _text(record.get("task"))), steps


FORMATS: Dict[str, Callable[[Dict[str, Any]], Tuple[Opening, List[Step]]]] = {"mini-swe": from_mini_swe, "terminus": from_terminus, "sql-agent": from_sql_agent}


def convert(run: Dict[str, Any], record: Dict[str, Any]) -> Dict[str, Any]:
    """One recording from an index line and the run record it points to."""
    for k in ("run_id", "task_id", "model"):
        if not isinstance(run.get(k), str) or not run[k]:
            raise ConversionError(f"{k} must be a nonempty string")
    if run.get("format") not in FORMATS:
        raise ConversionError(f"format must be one of {sorted(FORMATS)}, got {run.get('format')!r}")
    if run.get("outcome") is not None and not isinstance(run["outcome"], bool):
        raise ConversionError("outcome must be true, false or null")
    (system, task), steps = FORMATS[run["format"]](record)
    if not task:
        raise ConversionError("the run record holds no task text")
    if not steps:
        raise ConversionError("the run record holds no agent step")
    return {"schema_version": SCHEMA_VERSION, "run_id": run["run_id"], "task_id": run["task_id"], "model": run["model"], "outcome": run.get("outcome"), "cost_usd": run.get("cost_usd"), "system": system, "task": task, "steps": steps}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--index", type=Path, required=True, help="JSONL file that names the runs")
    ap.add_argument("--out", type=Path, required=True, help="recordings file to write")
    args = ap.parse_args(argv)
    written, skipped = 0, 0
    with open(args.index, encoding="utf-8") as index, open(args.out, "w", encoding="utf-8") as out:
        for n, line in enumerate(index, 1):
            if not line.strip():
                continue
            run = json.loads(line)
            try:
                record = json.loads((args.index.parent / run["path"]).read_text(encoding="utf-8"))
                recording = convert(run, record)
            except (ConversionError, KeyError, OSError, ValueError) as e:
                print(f"line {n} ({run.get('run_id')}): skipped, {type(e).__name__}: {e}", file=sys.stderr)
                skipped += 1
                continue
            out.write(json.dumps(recording, ensure_ascii=False) + "\n")
            written += 1
    print(f"{written} recordings written, {skipped} runs skipped")
    return 1 if skipped else 0


if __name__ == "__main__":
    sys.exit(main())

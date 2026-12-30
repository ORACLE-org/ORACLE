"""tools/agent_run_recordings.py: run records of three agents to vLLM Semantic Router's agent-run-recording.v1."""
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("agent_run_recordings", Path(__file__).parents[1] / "tools" / "agent_run_recordings.py")
rec = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rec)

SWE = {"messages": [
    {"role": "system", "content": "You use a shell."},
    {"role": "user", "content": "Fix the bug."},
    {"role": "assistant", "content": "Look first.", "extra": {"actions": [{"command": "ls"}, {"command": "cat a.py"}]}, "tool_calls": [{"function": {"name": "bash", "arguments": "{\"command\": \"ls\"}"}}]},
    {"role": "tool", "content": "a.py"},
    {"role": "tool", "content": "x = 1"},
    {"role": "assistant", "content": None, "tool_calls": [{"function": {"name": "bash", "arguments": "{\"command\": \"submit\"}"}}]},
    {"role": "exit", "content": "diff --git"},
]}
TERMINUS = {"steps": [
    {"source": "user", "message": "Solve tasks.\n\nTask Description:\nSort the file.\n\n\nCurrent terminal state:\nroot@4f2a:/app#"},
    {"source": "agent", "message": "Sort it.", "tool_calls": [{"arguments": {"keystrokes": "sort f\n", "duration": 1}}], "observation": {"results": [{"content": "a\nb"}]}},
    {"source": "agent", "message": "Done.", "tool_calls": [], "observation": None},
]}
SQL = {"system": "You write SQL.", "task": "How many users?", "trace": [
    {"tools": [{"name": "execute_sql", "sql": "SELECT 1", "observation": "1"}]},
    {"text": "Submitting.", "tools": [{"name": "submit_sql", "sql": "SELECT COUNT(*) FROM users"}]},
]}


def line(fmt, **kw):
    return {"run_id": "r", "task_id": "t", "model": "large", "format": fmt, "outcome": True, "cost_usd": 0.1, **kw}


def test_mini_swe_steps_pair_replies_with_their_observations():
    r = rec.convert(line("mini-swe"), SWE)
    assert (r["schema_version"], r["system"], r["task"], r["outcome"], r["cost_usd"]) == ("agent-run-recording.v1", "You use a shell.", "Fix the bug.", True, 0.1)
    assert r["steps"] == [{"reply": "Look first.", "command": "ls\ncat a.py", "observation": "a.py\nx = 1"}, {"reply": "", "command": "submit"}]


def test_terminus_leaves_out_the_screen_that_differs_between_runs():
    r = rec.convert(line("terminus", outcome=None), TERMINUS)
    assert r["task"].endswith("Sort the file.") and "4f2a" not in r["task"] and r["outcome"] is None
    assert r["steps"] == [{"reply": "Sort it.", "command": "sort f\n", "observation": "a\nb"}, {"reply": "Done."}]


def test_sql_agent_steps():
    r = rec.convert(line("sql-agent"), SQL)
    assert r["steps"] == [{"reply": "", "command": "execute_sql(SELECT 1)", "observation": "1"}, {"reply": "Submitting.", "command": "submit_sql(SELECT COUNT(*) FROM users)"}]


@pytest.mark.parametrize("run, record", [
    (line("other"), SQL), (line("sql-agent", outcome=1), SQL), (line("sql-agent", model=""), SQL),
    (line("sql-agent"), {"task": "q", "trace": []}), (line("terminus"), {"steps": []}), (line("mini-swe"), {"messages": []}),
])
def test_unusable_runs_are_refused(run, record):
    with pytest.raises(rec.ConversionError):
        rec.convert(run, record)


def test_command_line_writes_recordings_and_reports_skipped_runs(tmp_path, capsys):
    (tmp_path / "a.json").write_text(json.dumps(SQL))
    (tmp_path / "index.jsonl").write_text(json.dumps(line("sql-agent", path="a.json")) + "\n\n" + json.dumps(line("sql-agent", run_id="gone", path="missing.json")) + "\n")
    assert rec.main(["--index", str(tmp_path / "index.jsonl"), "--out", str(tmp_path / "out.jsonl")]) == 1
    rows = [json.loads(x) for x in (tmp_path / "out.jsonl").read_text().splitlines()]
    assert [r["run_id"] for r in rows] == ["r"]
    captured = capsys.readouterr()
    assert "1 recordings written, 1 runs skipped" in captured.out and "gone" in captured.err

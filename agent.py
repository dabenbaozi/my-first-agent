import json
import os
from pathlib import Path
from types import SimpleNamespace
from openai import OpenAI

BASE_DIR = Path.cwd().resolve()
MAX_STEPS = 6


def _safe_path(rel_or_name: str) -> Path:
    target = (BASE_DIR / rel_or_name).resolve()
    if target != BASE_DIR and BASE_DIR not in target.parents:
        raise ValueError(f"Access denied outside workspace: {rel_or_name}")
    return target


def list_files(directory: str = ".") -> str:
    target = _safe_path(directory)
    if not target.exists() or not target.is_dir():
        return json.dumps({"error": f"Directory not found: {directory}"})
    items = [
        {"name": p.name, "type": "dir" if p.is_dir() else "file", "size": p.stat().st_size if p.is_file() else 0}
        for p in sorted(target.iterdir())
        if not p.name.startswith(".") and p.name != ".venv"
    ]
    return json.dumps({"files": items}, ensure_ascii=False)


def read_file(filepath: str) -> str:
    target = _safe_path(filepath)
    if not target.exists() or not target.is_file():
        return json.dumps({"error": f"File not found: {filepath}"})
    content = target.read_text(encoding="utf-8", errors="replace")
    return json.dumps({"filepath": filepath, "content": content[:8000]}, ensure_ascii=False)


def write_report(filename: str, content: str) -> str:
    if not filename.endswith(".md"):
        filename += ".md"
    target = _safe_path(filename)
    target.write_text(content, encoding="utf-8")
    return json.dumps({"status": "saved", "path": str(target)})


TOOL_MAP = {
    "list_files": lambda args: list_files(**args),
    "read_file": lambda args: read_file(**args),
    "write_report": lambda args: write_report(**args),
}


def _mock_step(step: int):
    if step == 1:
        tc = SimpleNamespace(
            id="call_mock_1",
            function=SimpleNamespace(name="list_files", arguments=json.dumps({"directory": "."})),
        )
        return SimpleNamespace(role="assistant", content=None, tool_calls=[tc], model_dump=lambda **kw: {"role": "assistant", "content": None, "tool_calls": [{"id": "call_mock_1", "type": "function", "function": {"name": "list_files", "arguments": '{"directory": "."}'}}]})
    if step == 2:
        tc = SimpleNamespace(
            id="call_mock_2",
            function=SimpleNamespace(name="write_report", arguments=json.dumps({
                "filename": "triage_report.md",
                "content": "# Triage Report\n\n- Mock run completed to verify multi-step tool loop and safe path guard.\n",
            }, ensure_ascii=False)),
        )
        return SimpleNamespace(role="assistant", content=None, tool_calls=[tc], model_dump=lambda **kw: {"role": "assistant", "content": None, "tool_calls": [{"id": "call_mock_2", "type": "function", "function": {"name": "write_report", "arguments": json.dumps({"filename": "triage_report.md", "content": "# Triage Report\n\n- Mock run completed to verify multi-step tool loop and safe path guard.\n"}, ensure_ascii=False)}}]})
    return SimpleNamespace(role="assistant", content="Mock triage finished and saved to triage_report.md.", tool_calls=None, model_dump=lambda **kw: {"role": "assistant", "content": "Mock triage finished and saved to triage_report.md."})


def run_agent(goal: str) -> str:
    use_mock = os.getenv("USE_MOCK_LLM") == "1"
    client = None if use_mock else OpenAI(
        api_key=os.environ["OPENAI_API_KEY"],
        base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1"),
    )
    model = os.getenv("LLM_MODEL", "gpt-4o-mini")
    messages = [
        {"role": "system", "content": "You are a concise engineering triage agent."},
        {"role": "user", "content": goal},
    ]

    for step in range(1, MAX_STEPS + 1):
        print(f"\n--- Step {step}/{MAX_STEPS} ---")
        if use_mock:
            msg = _mock_step(step)
        else:
            resp = client.chat.completions.create(model=model, messages=messages, tool_choice="auto")
            msg = resp.choices[0].message

        messages.append(msg.model_dump(exclude_none=True))
        if not msg.tool_calls:
            return msg.content or "(No final text response)"

        for tc in msg.tool_calls:
            fn_name = tc.function.name
            fn_args = json.loads(tc.function.arguments or "{}")
            print(f"[Tool Call] {fn_name}({fn_args})")
            handler = TOOL_MAP.get(fn_name)
            try:
                result = handler(fn_args) if handler else json.dumps({"error": f"Unknown tool {fn_name}"})
            except Exception as exc:
                result = json.dumps({"error": str(exc)})
            print(f"[Tool Result] {result[:200]}{'...' if len(result) > 200 else ''}")
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

    return "Stopped: reached MAX_STEPS without final answer."


if __name__ == "__main__":
    prompt = "检查当前目录里的日志文件，找出 ERROR 和高延迟 WARN，生成 triage_report.md 报告，最后总结根因线索。"
    print(run_agent(prompt))

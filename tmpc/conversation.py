"""Helpers for chat messages."""


def with_system(messages, default, extra=""):
    rest = [m for m in messages if m["role"] != "system"]
    base = next((m["content"] for m in messages if m["role"] == "system"), default)
    return [{"role": "system", "content": f"{base}\n\n{extra}" if extra else base}] + rest


def render(messages):
    turns = [m for m in messages if m["role"] != "system"]
    if len(turns) == 1:
        return turns[0]["content"]
    return "\n\n".join(f"[{m['role']}]\n{m['content']}" for m in turns)

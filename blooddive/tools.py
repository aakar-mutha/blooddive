"""Native Gemma 4 tool calling: desktop tool schema, prompt rendering, and tool-call parsing.

The rendered text matches Gemma 4's own `chat_template.jinja` token for token, so the model sees the
`<|tool>`, `<|tool_call>`, and `<|tool_response>` syntax it was trained on.
"""

from __future__ import annotations

import json
import re
from typing import Any

QUOTE = '<|"|>'
TOOL_CALL_OPEN = "<|tool_call>"
TOOL_CALL_CLOSE = "<tool_call|>"
CHANNEL_OPEN = "<|channel>"
CHANNEL_CLOSE = "<channel|>"


class ToolContextLost(RuntimeError):
    """The engine no longer holds the pending tool call; restate the goal in a new user turn."""


# ---------------------------------------------------------------------------
# Tool Schema
# ---------------------------------------------------------------------------

def _tool(name: str, description: str, properties: dict[str, Any], required: tuple[str, ...] = ()) -> dict[str, Any]:
    params: dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        params["required"] = list(required)
    return {"type": "function", "function": {"name": name, "description": description, "parameters": params}}


DESKTOP_TOOLS: tuple[dict[str, Any], ...] = (
    _tool(
        "click",
        "Click a listed UI Automation control by id.",
        {"id": {"type": "string", "description": "Control id from the Controls list, e.g. e5"}},
        ("id",),
    ),
    _tool(
        "click_point",
        "Click a visible element in the screenshot that is not in the Controls list. "
        "Coordinates are normalized: 0,0 is top-left and 1000,1000 is bottom-right.",
        {
            "x": {"type": "integer", "description": "Horizontal position from 0 to 1000"},
            "y": {"type": "integer", "description": "Vertical position from 0 to 1000"},
            "label": {"type": "string", "description": "Short name of the element"},
        },
        ("x", "y"),
    ),
    _tool(
        "type_text",
        "Type text into an input control. Never type an in-page search query into the browser Address and search bar.",
        {
            "text": {"type": "string", "description": "Full text to type"},
            "id": {"type": "string", "description": "Input control id; omit if it is already focused"},
            "submit": {
                "type": "boolean",
                "description": "Press Enter afterwards. Set true only when asked to press Enter, search, or submit",
            },
        },
        ("text",),
    ),
    _tool(
        "press",
        "Press a keyboard key or shortcut.",
        {
            "keys": {
                "type": "array",
                "description": "Keys pressed together, e.g. ctrl and t, alt and left, or enter",
                "items": {"type": "string"},
            }
        },
        ("keys",),
    ),
    _tool(
        "scroll",
        "Scroll the active window.",
        {
            "direction": {"type": "string", "description": "Scroll direction", "enum": ["up", "down", "left", "right"]},
            "amount": {"type": "integer", "description": "Wheel notches from 1 to 15"},
        },
        ("direction",),
    ),
    _tool(
        "open_url",
        "Navigate the browser to a URL.",
        {"url": {"type": "string", "description": "Full URL, e.g. https://mail.google.com"}},
        ("url",),
    ),
    _tool(
        "open_app",
        "Launch or focus a Windows app by name.",
        {"app": {"type": "string", "description": "App name, e.g. Brave, Notepad, or Settings"}},
        ("app",),
    ),
    _tool(
        "wait",
        "Wait for a loading webpage or app, then observe the screen again.",
        {"seconds": {"type": "integer", "description": "Seconds to wait, from 1 to 3"}},
    ),
)

_SYSTEM_INSTRUCTIONS = (
    "You are bloodDive, a local Windows desktop agent. Carry out the user's request step by step using the declared tools.\n"
    "Call one tool at a time. After each call you receive its result and the updated screen and controls: "
    "verify the screen against the goal, call another tool if more steps are needed, or reply concisely in plain text once the goal is complete. "
    "To answer a question without acting, reply in plain text.\n"
    "Keep your thought channel very brief (1-2 short sentences; never list all controls). "
    "Control ids change after every step, so use only ids from the latest Controls list. Never click disabled controls. "
    "Never type in-page search queries into the browser 'Address and search bar'; use the site's own search box."
)


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

# Any Gemma control token: `<|name>`, `<name|>`, `<|name|>`, or the `<|"|>` string quote
_CONTROL_TOKEN_RE = re.compile(r'<\|(?:[a-z_]+|")\|?>|<[a-z_]+\|>')


def strip_control_tokens(text: str) -> str:
    """Remove Gemma control tokens, so on-screen text can't close a string or pose as another turn."""
    while True:
        # Repeat: removing one token may join the halves of another
        clean = _CONTROL_TOKEN_RE.sub("", text)
        if clean == text:
            return clean
        text = clean


def _sorted_items(mapping: dict[str, Any]) -> list[tuple[str, Any]]:
    return sorted(mapping.items(), key=lambda kv: str(kv[0]).lower())  # like Jinja's `dictsort`


def format_gemma_value(val: Any) -> str:
    """Render a value the way the template's `format_argument(..., escape_keys=False)` does."""
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return str(val)
    if isinstance(val, dict):
        return "{" + ",".join(f"{strip_control_tokens(str(k))}:{format_gemma_value(v)}" for k, v in _sorted_items(val)) + "}"
    if isinstance(val, (list, tuple)):
        return "[" + ",".join(format_gemma_value(v) for v in val) + "]"
    return f"{QUOTE}{strip_control_tokens(str(val))}{QUOTE}"


def format_gemma_tool_response(tool_name: str, fields: dict[str, Any]) -> str:
    """Render the body that goes between `<|tool_response>` and `<tool_response|>`."""
    return f"response:{tool_name}{format_gemma_value(fields)}"


def _format_property(spec: dict[str, Any]) -> str:
    parts: list[str] = []
    if spec.get("description"):
        parts.append(f"description:{format_gemma_value(spec['description'])}")
    if spec.get("enum"):
        parts.append(f"enum:{format_gemma_value(spec['enum'])}")
    if spec.get("items"):
        parts.append(f"items:{{type:{format_gemma_value(spec['items']['type'].upper())}}}")
    parts.append(f"type:{format_gemma_value(spec['type'].upper())}")
    return "{" + ",".join(parts) + "}"


def format_gemma_tool_declaration(tool: dict[str, Any]) -> str:
    """Render one tool as `<|tool>declaration:name{...}<tool|>`."""
    fn = tool["function"]
    params = fn["parameters"]
    props = ",".join(f"{name}:{_format_property(spec)}" for name, spec in _sorted_items(params["properties"]))
    required = f"required:{format_gemma_value(params['required'])}," if params.get("required") else ""
    return (
        f"<|tool>declaration:{fn['name']}{{description:{format_gemma_value(fn['description'])},"
        f"parameters:{{properties:{{{props}}},{required}type:{format_gemma_value(params['type'].upper())}}}}}<tool|>"
    )


def build_gemma4_system_prompt(has_vision: bool = True) -> str:
    """System turn text: instructions followed by every tool declaration."""
    tools = [t for t in DESKTOP_TOOLS if has_vision or t["function"]["name"] != "click_point"]
    return _SYSTEM_INSTRUCTIONS + "".join(format_gemma_tool_declaration(t) for t in tools)


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

_CALL_HEAD_RE = re.compile(r"\s*(?:call:)?\s*([A-Za-z_][\w.-]*)\s*(?=\{)")
_NUMBER_RE = re.compile(r"-?\d+(\.\d+)?([eE][+-]?\d+)?")
_LITERALS: dict[str, Any] = {"true": True, "false": False, "null": None, "none": None}


class _ValueParser:
    """Recursive-descent parser for Gemma 4 call arguments; raises `ValueError` on malformed input."""

    def __init__(self, text: str, pos: int) -> None:
        self.text = text
        self.pos = pos

    def _skip_ws(self) -> None:
        while self.pos < len(self.text) and self.text[self.pos].isspace():
            self.pos += 1

    def _accept(self, token: str) -> bool:
        self._skip_ws()
        if self.text.startswith(token, self.pos):
            self.pos += len(token)
            return True
        return False

    def _expect(self, token: str) -> None:
        if not self._accept(token):
            raise ValueError(f"expected {token!r} at offset {self.pos}")

    def _quoted(self) -> str | None:
        """Parse a `<|"|>...<|"|>` or JSON-style `"..."` string, or return None if there is none here."""
        if self._accept(QUOTE):
            end = self.text.find(QUOTE, self.pos)
            if end == -1:
                raise ValueError("unterminated string")
            val = self.text[self.pos:end]
            self.pos = end + len(QUOTE)
            return val
        if self.text.startswith('"', self.pos):
            val, self.pos = json.JSONDecoder(strict=False).raw_decode(self.text, self.pos)
            return val
        return None

    def _bare(self, stops: str) -> str:
        start = self.pos
        while self.pos < len(self.text) and self.text[self.pos] not in stops:
            self.pos += 1
        word = self.text[start:self.pos].strip()
        if not word or "<|" in word or "|>" in word:
            raise ValueError(f"expected a value at offset {start}")
        return word

    def value(self) -> Any:
        self._skip_ws()
        if self.text.startswith("{", self.pos):
            return self.object()
        if self._accept("["):
            items: list[Any] = []
            while not self._accept("]"):
                items.append(self.value())
                if not self._accept(","):
                    self._expect("]")
                    break
            return items
        quoted = self._quoted()
        if quoted is not None:
            return quoted
        word = self._bare(",}]")
        if word.lower() in _LITERALS:
            return _LITERALS[word.lower()]
        m = _NUMBER_RE.fullmatch(word)
        if m:
            return float(word) if m.group(1) or m.group(2) else int(word)
        return word

    def object(self) -> dict[str, Any]:
        self._expect("{")
        out: dict[str, Any] = {}
        while not self._accept("}"):
            self._skip_ws()
            key = self._quoted()
            if key is None:
                key = self._bare(":,{}[]")
            self._expect(":")
            out[key] = self.value()
            if not self._accept(","):
                self._expect("}")
                break
        return out


def parse_gemma_tool_calls(raw: str) -> tuple[str, list[tuple[str, dict[str, Any]]], str]:
    """Split a raw Gemma 4 reply into `(thought, [(tool_name, args), ...], plain_text)`.

    A malformed or truncated call is dropped rather than guessed at, so a cut-off `type_text` never
    types half of its text.
    """
    text = raw or ""
    thoughts: list[str] = []
    calls: list[tuple[str, dict[str, Any]]] = []
    plain: list[str] = []
    pos = 0
    # When gemma4.exe runs with thinking enabled, the prompt already opens `<|channel>thought\n`,
    # so stdout starts mid-thought and closes it with `<channel|>`.
    first_close = text.find(CHANNEL_CLOSE)
    first_open = text.find(CHANNEL_OPEN)
    if first_close != -1 and (first_open == -1 or first_close < first_open):
        thoughts.append(re.sub(r"^\s*thought\b", "", text[:first_close]).strip())
        pos = first_close + len(CHANNEL_CLOSE)

    def find(token: str, start: int) -> int:
        at = text.find(token, start)
        return len(text) if at == -1 else at

    while pos < len(text):
        channel, call = find(CHANNEL_OPEN, pos), find(TOOL_CALL_OPEN, pos)
        nxt = min(channel, call)
        plain.append(text[pos:nxt])
        if nxt == len(text):
            break
        if channel < call:
            start = channel + len(CHANNEL_OPEN)
            # A thought that was never closed ends where a tool call starts
            close, limit = find(CHANNEL_CLOSE, start), find(TOOL_CALL_OPEN, start)
            thoughts.append(re.sub(r"^\s*thought\b", "", text[start:min(close, limit)]).strip())
            pos = close + len(CHANNEL_CLOSE) if close < limit else limit
            continue
        start = call + len(TOOL_CALL_OPEN)
        head = _CALL_HEAD_RE.match(text, start)
        try:
            if head is None:
                raise ValueError("not a tool call")
            parser = _ValueParser(text, head.end())
            args = parser.object()
            parser._accept(TOOL_CALL_CLOSE)
            calls.append((head.group(1), args))
            pos = parser.pos
        except ValueError:
            close, limit = find(TOOL_CALL_CLOSE, start), find(TOOL_CALL_OPEN, start)
            pos = close + len(TOOL_CALL_CLOSE) if close < limit else limit

    return (
        "\n".join(t for t in thoughts if t),
        calls,
        strip_control_tokens("".join(plain)).strip(),
    )

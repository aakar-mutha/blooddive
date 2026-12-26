"""Local stdio MCP server for bloodDive (`blooddive mcp`).

Exposes safe Windows desktop tools (`look`, `windows`, `click`, `type`, `press`, `scroll`,
`open`, `screenshot`) over stdio JSON-RPC 2.0 so coding agents can inspect and interact
with Windows apps under bloodDive's safety guardrails (blocking terminals, password apps,
UAC prompts, secret fields, and irreversible actions without approval).
"""

from __future__ import annotations

import base64
import json
import sys
from typing import Any, Optional

from .apps import APP_INDEX
from .capture import capture_rect_png
from .executor import WindowsExecutor
from .grammar import _parse_key_combo
from .safety import evaluate_safety
from .screen import UIAWalker, list_visible_windows
from .types import ActionKind, AppPolicy, AuditLogger, Config, ProposedAction, ScreenSnapshot


TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "look",
        "description": "Read the foreground Windows application's UI Automation tree, returning each control with an id like [e12]. Optional `find` filters matching elements.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "find": {"type": "string", "description": "Optional substring filter on element labels or roles."},
                "max_items": {"type": "integer", "description": "Max elements to return (default 80)."},
            },
        },
    },
    {
        "name": "windows",
        "description": "List visible top-level Windows applications and their window titles.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "click",
        "description": "Click a UI control by its element id from `look` (e.g. 'e12'). Refuses risky/blocked targets.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "element_id": {"type": "string", "description": "Element id from `look`, e.g. 'e5'."},
                "double": {"type": "boolean", "description": "Double-click instead of single click."},
                "right": {"type": "boolean", "description": "Right-click instead of left click."},
            },
            "required": ["element_id"],
        },
    },
    {
        "name": "type",
        "description": "Type text into the focused field or an element id from `look`. Blocks password/secret fields and terminals.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "element_id": {"type": "string", "description": "Optional target control id to click before typing."},
            },
            "required": ["text"],
        },
    },
    {
        "name": "press",
        "description": "Press a Windows key or shortcut like 'ctrl+t', 'ctrl+l', 'enter', 'alt+left'.",
        "inputSchema": {
            "type": "object",
            "properties": {"keys": {"type": "string", "description": "Key combo string, e.g. 'ctrl+f'."}},
            "required": ["keys"],
        },
    },
    {
        "name": "scroll",
        "description": "Scroll the foreground window up, down, left, or right.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "direction": {"type": "string", "enum": ["up", "down", "left", "right"]},
                "amount": {"type": "integer", "description": "Wheel notches (default 4)."},
            },
            "required": ["direction"],
        },
    },
    {
        "name": "open",
        "description": "Open an installed Windows application by name or an http(s) URL.",
        "inputSchema": {
            "type": "object",
            "properties": {"target": {"type": "string", "description": "App name (e.g. 'Notepad') or URL."}},
            "required": ["target"],
        },
    },
    {
        "name": "screenshot",
        "description": "Capture a PNG screenshot of the foreground window (requires `--allow-screenshot`).",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


class BloodDiveMCPServer:
    """Minimal, zero-dependency JSON-RPC 2.0 MCP stdio server."""

    def __init__(
        self,
        config: Config,
        allow_actions: bool = False,
        allow_screenshot: bool = False,
    ) -> None:
        self.config = config
        self.allow_actions = allow_actions
        self.allow_screenshot = allow_screenshot
        self.walker = UIAWalker(cache_ttl_s=0.5)
        self.executor = WindowsExecutor(config)
        self.audit = AuditLogger(config)
        self._last_snap: Optional[ScreenSnapshot] = None
        self._allowed_apps: set[str] = set()
        if allow_actions and self.config.policy == AppPolicy.ASK_PER_APP:
            self.config.policy = AppPolicy.ALLOW_ALL

    def call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "windows":
            wins = list_visible_windows()
            return {"content": [{"type": "text", "text": json.dumps(wins, indent=2)}]}

        if name == "look":
            snap = self.walker.snapshot(use_cache=False)
            self._last_snap = snap
            if self.config.is_app_blocked(snap.app_name) or snap.is_uac_or_secure:
                return {"content": [{"type": "text", "text": "Blocked: cannot read password manager or secure prompt."}], "isError": True}
            query = str(args.get("find") or "").strip().lower()
            max_items = int(args.get("max_items") or 80)
            if query:
                filtered = [el for el in snap.elements if query in el.label.lower() or query in el.role.lower()]
                tmp = ScreenSnapshot(
                    hwnd=snap.hwnd,
                    window_title=snap.window_title,
                    app_name=snap.app_name,
                    process_id=snap.process_id,
                    window_rect=snap.window_rect,
                    elements=filtered,
                    walk_ms=snap.walk_ms,
                )
                return {"content": [{"type": "text", "text": tmp.to_text(max_items=max_items)}]}
            return {"content": [{"type": "text", "text": snap.to_text(max_items=max_items)}]}

        if name == "screenshot":
            if not self.allow_screenshot:
                return {
                    "content": [{"type": "text", "text": "Screenshots are disabled. Launch with `blooddive mcp --allow-screenshot`."}],
                    "isError": True,
                }
            snap = self.walker.snapshot(use_cache=True)
            if self.config.is_app_blocked(snap.app_name) or snap.is_uac_or_secure:
                return {"content": [{"type": "text", "text": "Blocked on sensitive/secure window."}], "isError": True}
            cap = capture_rect_png(snap.window_rect)
            b64 = base64.b64encode(cap.png_bytes).decode("ascii")
            return {"content": [{"type": "image", "data": b64, "mimeType": "image/png"}]}

        # Mutating tools require --allow-actions
        if not self.allow_actions:
            return {
                "content": [{"type": "text", "text": "MCP is in read-only mode. Start with `--allow-actions` to permit safe desktop actions."}],
                "isError": True,
            }

        snap = self._last_snap or self.walker.snapshot(use_cache=False)
        action: Optional[ProposedAction] = None

        if name == "click":
            eid = str(args.get("element_id") or "")
            el = snap.element_by_id(eid)
            if el is None:
                return {"content": [{"type": "text", "text": f"Element {eid!r} not found. Call `look` again."}], "isError": True}
            kind = ActionKind.DOUBLE_CLICK if args.get("double") else (ActionKind.RIGHT_CLICK if args.get("right") else ActionKind.CLICK)
            action = ProposedAction(kind=kind, description=f"Click {el.role} {el.label!r}", stage="mcp", element=el, x=el.rect.cx, y=el.rect.cy)

        elif name == "type":
            txt = str(args.get("text") or "")
            eid = str(args.get("element_id") or "")
            el = snap.element_by_id(eid) if eid else None
            action = ProposedAction(
                kind=ActionKind.TYPE,
                description=f"Type {txt!r}",
                stage="mcp",
                element=el,
                x=el.rect.cx if el else None,
                y=el.rect.cy if el else None,
                text=txt,
            )

        elif name == "press":
            raw_keys = str(args.get("keys") or "")
            combo = _parse_key_combo(raw_keys)
            if not combo:
                return {"content": [{"type": "text", "text": f"Invalid key combo: {raw_keys!r}"}], "isError": True}
            action = ProposedAction(kind=ActionKind.PRESS, description=f"Press {'+'.join(combo)}", stage="mcp", keys=combo)

        elif name == "scroll":
            direction = str(args.get("direction") or "down")
            amount = int(args.get("amount") or 4)
            action = ProposedAction(kind=ActionKind.SCROLL, description=f"Scroll {direction}", stage="mcp", direction=direction, amount=amount)

        elif name == "open":
            target = str(args.get("target") or "").strip()
            if target.lower().startswith(("http://", "https://")):
                action = ProposedAction(kind=ActionKind.OPEN_URL, description=f"Open {target}", stage="mcp", target_app=target)
            else:
                entry = APP_INDEX.resolve(target)
                if entry is None:
                    return {"content": [{"type": "text", "text": f"No installed app matches {target!r}."}], "isError": True}
                action = ProposedAction(kind=ActionKind.OPEN_APP, description=f"Open {entry.name}", stage="mcp", target_app=entry.name, text=entry.launch)

        else:
            return {"content": [{"type": "text", "text": f"Unknown tool: {name}"}], "isError": True}

        dec = evaluate_safety(action, snap, action.description, self.config, self._allowed_apps, is_mcp_agent=True)
        if dec.blocked:
            return {"content": [{"type": "text", "text": f"Safety block: {dec.block_reason}"}], "isError": True}
        if dec.needs_confirmation:
            return {
                "content": [{"type": "text", "text": f"Requires human confirmation (refused for unattended MCP agent): {dec.confirmation_reason}"}],
                "isError": True,
            }

        res = self.executor.execute(action, snap=snap)
        self.audit.record("mcp_exec", task=action.description, app_name=snap.app_name, window_title=snap.window_title, action=action, status="ok" if res.ok else "error")
        self._last_snap = None
        return {"content": [{"type": "text", "text": res.message}], "isError": not res.ok}

    def serve_stdio(self) -> None:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except Exception:
                continue
            req_id = req.get("id")
            method = req.get("method", "")
            params = req.get("params") or {}

            if method == "initialize":
                resp = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "bloodDive", "version": "0.1.0"},
                    },
                }
            elif method == "notifications/initialized":
                continue
            elif method == "tools/list":
                resp = {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOL_DEFINITIONS}}
            elif method == "tools/call":
                result = self.call_tool(str(params.get("name", "")), params.get("arguments") or {})
                resp = {"jsonrpc": "2.0", "id": req_id, "result": result}
            elif req_id is not None:
                resp = {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}
            else:
                continue

            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()

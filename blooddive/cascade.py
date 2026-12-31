"""Skyfall-grade hybrid decision cascade for Windows.

Combines Skyfall's two key speed + accuracy principles:
1. Instant Layer (< 1 ms, zero model): handles everyday actions (`search for X`, `open app`,
   `in a new tab go to url`, `scroll`, `new tab`, `back`, `reload`, `find`, exact visible control
   match, and SQLite memory commands) deterministically with 100% accuracy.
2. Fast Compact Local NPU Model (~350-650 ms on Qwen3.5-0.8B Hexagon HMX NPU, or Dory2.0-4B /
   Gemma 4 E2B QAT): runs a single compact JSON tool-call over the top 24 synonym-ranked UIA
   controls, with window-chrome guards, Windows Native OCR / Gemma 4 vision fallback, and
   human-in-the-loop safety checks.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from typing import Any, Optional, Protocol

from .apps import APP_INDEX
from .capture import OCR_CACHE, capture_rect_png, capture_rect_rgb_scaled
from .grammar import check_session_control, normalize_request, normalize_spoken_url, parse_instant
from .memory import MemoryStore
from .safety import evaluate_safety
from .tools import QUOTE, TOOL_CALL_CLOSE, TOOL_CALL_OPEN, ToolContextLost, parse_gemma_tool_calls
from .types import (
    ActionKind,
    Config,
    ProposedAction,
    ScreenSnapshot,
    StepRecord,
    UIElement,
)


class ModelBackend(Protocol):
    name: str
    supports_vision: bool

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 96,
        image: Optional[tuple[bytes, int, int]] = None,
    ) -> str:
        ...

    def ground_vision(
        self,
        png_bytes: bytes,
        target: str,
        width: int,
        height: int,
        image_rgb: Optional[tuple[bytes, int, int]] = None,
    ) -> Optional[tuple[int, int]]:
        ...


_WORD_RE = re.compile(r"[a-z0-9]+")

# Skyfall ScreenCandidates.swift synonym groups for semantic candidate ranking
_CONTROL_SYNONYMS: tuple[set[str], ...] = (
    {"sign", "log", "login", "logout", "signin", "signout"},
    {"out", "off", "logout", "signout"},
    {"delete", "remove", "trash", "discard", "erase", "bin"},
    {"settings", "preferences", "options", "configuration"},
    {"search", "find", "lookup", "query"},
    {"send", "submit", "post"},
    {"new", "create", "add", "compose"},
    {"close", "dismiss"},
    {"edit", "modify", "change", "rename"},
    {"photo", "picture", "image"},
    {"mail", "email", "message", "messages"},
    {"reload", "refresh"},
    {"buy", "purchase", "checkout", "order"},
    {"cart", "basket", "bag"},
    {"next", "continue", "proceed", "forward"},
    {"previous", "back"},
    {"ok", "accept", "agree", "allow", "confirm"},
    {"cancel", "decline", "reject", "deny"},
    {"profile", "account"},
    {"download", "downloads", "save"},
    {"play", "resume"},
    {"pause", "stop"},
    {"favorite", "favourite", "star", "like", "bookmark"},
    {"help", "support"},
    {"share", "export"},
)

_SYNONYM_INDEX: dict[str, set[int]] = {}
for _gid, _grp in enumerate(_CONTROL_SYNONYMS):
    for _w in _grp:
        _SYNONYM_INDEX.setdefault(_w, set()).add(_gid)

_STOP_WORDS: set[str] = {
    "the", "to", "of", "in", "on", "for", "and", "it", "me", "this", "that",
    "with", "is", "at", "please", "click", "press", "tap", "open", "can", "you",
}

_WINDOW_CHROME_LABELS: set[str] = {
    "minimize", "maximize", "restore", "close",
    "expand tabs", "tab search", "bookmark this tab", "view site information",
    "brave shields", "brave rewards", "brave wallet", "leo ai", "vpn",
    "extensions", "show sidebar", "more tools", "customize and control",
}

_TEXT_INPUT_ROLES: set[str] = {"Edit", "ComboBox", "Document"}


def _tokens(s: str) -> set[str]:
    return {w for w in _WORD_RE.findall((s or "").lower()) if len(w) >= 2 and w not in _STOP_WORDS}


def search_field_target(elements: list[UIElement]) -> Optional[UIElement]:
    """Skyfall FieldText.swift equivalent: find the page's actual search text input.

    Strictly requires a text-input role (Edit/ComboBox — NEVER Button 'Search by image'!)
    and prefers an in-page search box over the browser's 'Address and search bar'.
    """
    in_page: list[UIElement] = []
    address_bar: list[UIElement] = []
    for el in elements:
        if not el.is_enabled or el.role not in ("Edit", "ComboBox") or el.is_password:
            continue
        lbl = (el.label or "").lower()
        aid = (el.automation_id or "").lower()
        combined = f"{lbl} {aid}"
        if "address" in lbl or "location" in lbl or "url" in lbl:
            address_bar.append(el)
            continue
        if any(k in combined for k in ("search", "find", "query", "ask")):
            in_page.append(el)
    if in_page:
        return in_page[0]
    # Only fall back to a focused Edit/ComboBox if it is NOT clearly a chat/message/composer box
    _NON_SEARCH_HINTS = ("message", "chat", "copilot", "reply", "comment", "compose", "prompt", "terminal", "code")
    for el in elements:
        if el.is_enabled and el.has_focus and el.role in ("Edit", "ComboBox") and not el.is_password:
            lbl = (el.label or "").lower()
            if not any(h in lbl for h in _NON_SEARCH_HINTS):
                return el
    if address_bar:
        return address_bar[0]
    return None


def rank_candidates(
    elements: list[UIElement],
    task: str,
    limit: int = 24,
    habit_counts: Optional[dict[str, int]] = None,
) -> list[UIElement]:
    """Rank visible UIA elements using Skyfall's exact/synonym/stem scoring + SQLite habits."""
    task_low = (task or "").lower()
    task_toks = _tokens(task)
    task_groups: set[int] = set()
    for tw in task_toks:
        task_groups.update(_SYNONYM_INDEX.get(tw, set()))
    habits = habit_counts or {}

    def score(el: UIElement) -> tuple[int, int, int]:
        lbl_low = (el.label or "").strip().lower()
        label_toks = _tokens(f"{el.label} {el.value}")
        s = 0
        for lw in label_toks:
            if lw in task_toks:
                s += 10
            elif _SYNONYM_INDEX.get(lw) and (_SYNONYM_INDEX[lw] & task_groups):
                s += 6
            elif len(lw) >= 4 and any(len(tw) >= 4 and (tw.startswith(lw) or lw.startswith(tw)) for tw in task_toks):
                s += 3
        is_chrome = lbl_low in _WINDOW_CHROME_LABELS and not (lbl_low and lbl_low in task_low)
        if is_chrome:
            s -= 8
        if el.role not in ("Text", "Pane", "Group", "Window", "Document"):
            s += 2
        if el.role in ("Edit", "ComboBox"):
            s += 2
        if not el.is_enabled:
            s -= 20
        s += min(3, habits.get(lbl_low, 0))
        return (s, 1 if el.has_focus else 0, -el.depth)

    return sorted(elements, key=score, reverse=True)[:limit]


def _format_controls(elements: list[UIElement]) -> str:
    if not elements:
        return "(none)"
    lines: list[str] = []
    for el in elements:
        lbl = (el.label or "").replace("\n", " ").strip()[:55]
        val = (el.value or "").replace("\n", " ").strip()[:28]
        parts = [f"[{el.id}] {el.role}"]
        if lbl:
            parts.append(f'"{lbl}"')
        if val and val.lower() != lbl.lower():
            parts.append(f"val={val!r}")
        if el.has_focus:
            parts.append("*focused*")
        lines.append(" ".join(parts))
    return "\n".join(lines)


def _extract_json_object(raw: str) -> Optional[dict[str, Any]]:
    text = raw.strip()
    if not text:
        return None
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start : i + 1])
                        if isinstance(obj, dict):
                            return obj
                    except Exception:
                        return None
    return None


def _find_element_by_name(name: str, elements: list[UIElement], exact_only: bool = False) -> Optional[UIElement]:
    q = (name or "").strip(" .!?\"'").lower()
    if not q or len(q) < 2:
        return None
    q_clean = re.sub(r"^(?:click|tap|press|hit|select|choose|pick|open|use|go to)\s+(?:on\s+)?(?:the\s+)?", "", q)
    q_clean = re.sub(r"^(?:the\s+)?(?:profile|button|link|tab|card|item|icon)\s+", "", q_clean)
    q_clean = re.sub(r"\s+(?:profile|button|link|tab|card|item|icon)$", "", q_clean).strip(" .!?\"'")
    if not q_clean or len(q_clean) < 2:
        return None

    exact = [
        el for el in elements
        if el.is_enabled and el.role not in ("Window", "Pane", "Group", "Document")
        and (
            (el.label and el.label.strip().lower() in (q, q_clean))
            or (el.value and el.value.strip().lower() in (q, q_clean))
        )
    ]
    if exact:
        clickable = [el for el in exact if el.role not in ("Text",)]
        if len(clickable) == 1:
            return clickable[0]
        if len(exact) == 1:
            return exact[0]
        buttons = [el for el in clickable if el.role in ("Button", "Hyperlink", "MenuItem", "TabItem", "ListItem")]
        if len(buttons) == 1:
            return buttons[0]

    if exact_only:
        return None

    sub = [
        el for el in elements
        if el.is_enabled and el.role not in ("Text", "Pane", "Group", "Window", "Document")
        and ((el.label and q_clean in el.label.lower()) or (el.value and q_clean in el.value.lower()))
    ]
    if len(sub) == 1:
        return sub[0]
    return None


_ACTION_START_RE = re.compile(
    r"^(?:open|launch|start|run|click|tap|press|hit|type|write|enter|scroll|swipe|close|quit|exit|"
    r"go|navigate|visit|switch|search|find|look\s+up|google|show|point|highlight|move|snap|"
    r"maximize|minimize|save|copy|paste|cut|undo|redo|delete|remove|send|submit|play|pause|stop|"
    r"turn|toggle|enable|disable|select|choose|pick|reload|refresh|zoom|remember|note|alias|correct)\b",
    re.IGNORECASE,
)

_QUESTION_START_RE = re.compile(
    r"^(?:what'?s|whats|what\s+(?:is|are|was|were|does|do|did|am|can|color|app|window|page|website|tab|text|time|happened|changed|going)|"
    r"who'?s|who\s+(?:is|are|sent|wrote)|"
    r"where\s+(?:is|are|am|was|were)|"
    r"how\s+(?:many|much|do|does|is|are|long)|"
    r"is\s+(?:there|this|that|it)|are\s+there|"
    r"why\s+(?:is|are|did|do|does|was|were|would)|"
    r"do\s+you\s+see|(?:can|could|would|will)\s+you\s+(?:please\s+)?(?:see|read|tell|describe|explain|summarize)|"
    r"describe|explain|summarize|read\s+(?:this|the|what|my|aloud)|tell\s+me\s+(?:what|who|where|how|if|about))\b",
    re.IGNORECASE,
)


# Spoken lead-ins before the actual request ("Okay, can you ...", "Hey bloodDive, could you ...")
_LEAD_IN_RE = re.compile(r"^(?:(?:hey|ok|okay|so|um|uh|well|blooddive|computer)\b[\s,.!]*)+", re.IGNORECASE)
_POLITE_REQUEST_RE = re.compile(r"^(?:please|(?:can|could|would|will)\s+you)\b", re.IGNORECASE)


def _is_screen_question(task: str) -> bool:
    """True when `task` asks a read-only question about the screen rather than requesting a UI action.

    A trailing `?` alone is weak evidence: Parakeet adds one to polite requests ("Can you optimize
    this?"), so those only count as questions when they ask for perception ("Can you see ...").
    """
    raw = (task or "").strip()
    if not raw:
        return False
    norm = normalize_request(raw).strip()
    if not norm:
        return False
    if _ACTION_START_RE.match(norm):
        return False
    body = _LEAD_IN_RE.sub("", raw)
    if _QUESTION_START_RE.match(body) or _QUESTION_START_RE.match(norm):
        return True
    return raw.endswith("?") and not _POLITE_REQUEST_RE.match(body)


# ---------------------------------------------------------------------------
# Multi-Step Helpers
# ---------------------------------------------------------------------------

_TERMINAL_KINDS: frozenset[ActionKind] = frozenset({
    ActionKind.ANSWER, ActionKind.ASK, ActionKind.DECLINE, ActionKind.STOP,
    ActionKind.DONE, ActionKind.POINT, ActionKind.HIGHLIGHT,
})

_QUOTED_RE = re.compile(r"\"[^\"]*\"|(?<!\w)'[^']*'(?!\w)")
_MULTI_STEP_CUE_RE = re.compile(
    r"\s(?:and|then|after)\s"
    r"|\b(?:open|launch|start|switch|go)\b.*\sinto\s"
    r"|\b(?:use|open|click|go\s+to|switch\s+to)\b.+\bto\s+[a-z]{3,}\b"
    r"|\b(?:search\s+for|find|look\s+for|check)\b.+\b(?:in|on)\s+[a-z0-9]"
    r"|\b(?:optimize|edit|update|compose|fill\s+out|sign\s+in|log\s+in)\b",
    re.IGNORECASE,
)


def _has_multi_step_cues(task: str) -> bool:
    """True when `task` reads like several UI steps; quoted text to type is ignored."""
    return _MULTI_STEP_CUE_RE.search(_QUOTED_RE.sub(" ", task or "")) is not None


def screen_signature(snap: ScreenSnapshot) -> str:
    """Fast screen fingerprint used to notice that an action changed nothing."""
    key = (snap.hwnd, snap.window_title, len(snap.elements), [el.label for el in snap.elements[:10]])
    return hashlib.sha1(repr(key).encode("utf-8", "replace")).hexdigest()[:16]


def _is_stuck(history: list[StepRecord], snap: ScreenSnapshot) -> bool:
    """True when the last two steps repeated one action and the screen still looks the same."""
    if len(history) < 2:
        return False
    a, b = history[-2:]
    return (
        (a.action_kind, a.description) == (b.action_kind, b.description)
        and a.screen_sig == b.screen_sig == screen_signature(snap)
    )


def _format_history(history: list[StepRecord], limit: int = 5) -> str:
    lines: list[str] = []
    for rec in history[-limit:]:
        where = f" in {rec.app_name}" if rec.app_name else ""
        result = f" -> {rec.result[:80]}" if rec.result else ""
        lines.append(f"{rec.step}. {rec.description[:80]}{where}{result}")
    return "\n".join(lines)


def _parse_done_flag(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in ("true", "false"):
        return value.strip().lower() == "true"
    return None


# ---------------------------------------------------------------------------
# Skyfall Hybrid Decision Cascade
# ---------------------------------------------------------------------------

class DecisionCascade:
    """Instant < 1 ms Skyfall rule layer + fast compact local NPU model + OCR/vision + safety."""

    def __init__(
        self,
        config: Config,
        model: Optional[ModelBackend] = None,
        memory: Optional[MemoryStore] = None,
        escalator: Optional[Any] = None,
    ) -> None:
        self.config = config
        self.model = model
        self.memory = memory
        self.escalator = escalator
        self._active_plan: Optional[tuple[str, list[str], int]] = None

    def _try_memory_command(self, task: str) -> Optional[ProposedAction]:
        if self.memory is None:
            return None
        low = task.lower().strip(" .!?")
        m_rem = re.match(r"^(?:remember(?:\s+that)?|note(?:\s+that)?)\s+(.+)$", task.strip(), re.IGNORECASE)
        if m_rem:
            fact = self.memory.save_fact(m_rem.group(1))
            if fact:
                return ProposedAction(kind=ActionKind.ANSWER, description="Saved to local memory", stage="memory", confidence=1.0, text=f"Remembered: {fact}")
        m_alias = re.match(r"^(?:alias|correct)\s+[\"']?(.+?)[\"']?\s+(?:to|with|as)\s+[\"']?(.+?)[\"']?$", task.strip(" .!?"), re.IGNORECASE) or re.match(
            r"^when i say\s+[\"']?(.+?)[\"']?\s+i mean\s+[\"']?(.+?)[\"']?$", task.strip(" .!?"), re.IGNORECASE
        )
        if m_alias:
            s, r = m_alias.group(1).strip(), m_alias.group(2).strip()
            self.memory.save_alias(s, r)
            return ProposedAction(kind=ActionKind.ANSWER, description=f"Saved alias {s!r} → {r!r}", stage="memory", confidence=1.0, text=f"Saved voice alias: {s!r} → {r!r}.")
        if re.match(r"^(?:what do you remember|list memories|show memory)\b", low):
            q = re.sub(r"^(?:what do you remember(?:\s+about)?|list memories|show memory)", "", low).strip()
            facts = self.memory.list_facts(query=q, limit=8)
            return ProposedAction(
                kind=ActionKind.ANSWER, description="Recalled from local memory", stage="memory", confidence=1.0,
                text="\n".join(f"• {f['content']}" for f in facts) if facts else "Nothing saved in memory yet.",
            )
        if re.match(r"^(?:what did (?:i|we|you) (?:just )?do|recent actions|history|last action)\b", low):
            rec = self.memory.recent_interactions(limit=5)
            return ProposedAction(
                kind=ActionKind.ANSWER, description="Recent history", stage="memory", confidence=1.0,
                text="\n".join(f"• {r['task']} → {r['description'] or r['action_kind']} ({r['app_name']})" for r in rec) if rec else "No recorded actions yet.",
            )
        return None

    def _try_instant_layer(self, task: str, snap: ScreenSnapshot, allow_ocr: Optional[bool]) -> Optional[ProposedAction]:
        """Stage 1 (< 1 ms): Skyfall-style instant rules before touching any model."""
        # 1. SQLite memory commands BEFORE self-correction (so "when i say X i mean Y" isn't split on "i mean")
        mem_act = self._try_memory_command(task)
        if mem_act is not None:
            return mem_act

        norm = normalize_request(task)
        if not norm:
            return None

        # 2. "<action> in <app>" (e.g. "open work profile in brave")
        m_in_app = re.match(r"^(?P<head>.+?)\s+in\s+(?P<app>[a-z0-9 ._-]{2,28})$", norm.strip(" .!?"), re.IGNORECASE)
        if m_in_app:
            app_q = m_in_app.group("app").strip()
            entry = APP_INDEX.resolve(app_q)
            if entry is not None and (entry.name.lower() == app_q.lower() or app_q.lower() in (a.lower() for a in entry.aliases)):
                front_low = (snap.app_name or "").lower()
                if front_low and (front_low in entry.name.lower() or front_low in entry.launch.lower() or any(front_low == a for a in entry.aliases)):
                    norm = m_in_app.group("head").strip()
                else:
                    return ProposedAction(
                        kind=ActionKind.OPEN_APP,
                        description=f"Open {entry.name} (then: {m_in_app.group('head').strip()})",
                        stage="instant",
                        confidence=1.0,
                        target_app=entry.name,
                        text=entry.launch,
                        remainder=m_in_app.group("head").strip(),
                    )

        # 3. Grammar commands (search, open URL / in new tab, open app, shortcuts, scroll, type, point)
        instant = parse_instant(norm)
        if instant is not None:
            # Resolve Skyfall `search for <query>` against the page's actual search text input!
            if instant.kind == ActionKind.TYPE and instant.target_app == "__search__":
                field = search_field_target(snap.elements)
                if field is not None:
                    instant.target_app = "__replace__"  # Ctrl+A before typing so follow-up searches replace old text
                    instant.element = field
                    instant.x = field.rect.cx
                    instant.y = field.rect.cy
                    instant.description = f"Search {instant.text!r} in {field.label or field.role}"
                    return instant
                instant.target_app = ""
                # Browser with no visible search box -> search via address bar (Ctrl+L -> query -> Enter)
                if (snap.app_name or "").lower() in ("brave", "chrome", "msedge", "firefox", "opera", "vivaldi", "arc"):
                    return ProposedAction(
                        kind=ActionKind.OPEN_URL,
                        description=f"Search {instant.text!r} in {snap.app_name}",
                        stage="instant",
                        confidence=1.0,
                        target_app=instant.text,
                        remainder=instant.remainder,
                    )
                return instant

            if instant.kind == ActionKind.POINT:
                el = _find_element_by_name(instant.text, snap.elements)
                if el is not None:
                    instant.element = el
                    instant.x = el.rect.cx
                    instant.y = el.rect.cy
                    instant.description = f"Pointing at {el.role} {el.label!r}"
                    instant.text = f"{el.role}: {el.label}"
                    return instant
                return None  # Let model/OCR locate it

            return instant

        # 4. Exact unique visible UIA control match ("Open work", "Open the profile work", "Sign in with Google", "click Archive")
        exact = _find_element_by_name(norm, snap.elements, exact_only=True)
        if exact is not None:
            return ProposedAction(
                kind=ActionKind.CLICK,
                description=f"Click {exact.role} {exact.label!r}",
                stage="instant",
                confidence=1.0,
                element=exact,
                x=exact.rect.cx,
                y=exact.rect.cy,
            )

        return None

    def decide(
        self,
        raw_task: str,
        snap: ScreenSnapshot,
        session_allowed_apps: Optional[set[str]] = None,
        allow_ocr: Optional[bool] = None,
        is_mcp_agent: bool = False,
        history: Optional[list[StepRecord]] = None,
        step_num: int = 1,
        max_steps: Optional[int] = None,
    ) -> ProposedAction:
        """Propose the next action for `raw_task`.

        Pass `history` and `step_num > 1` to continue a multi-step goal: the instant layer is skipped
        so the model judges the new screen against the goal and can report it done.
        """
        t0 = time.perf_counter()
        if self.memory is not None:
            raw_task = self.memory.apply_aliases(raw_task)
        task = raw_task.strip()
        allowed = session_allowed_apps if session_allowed_apps is not None else set()

        # Emergency stop
        if check_session_control(task) == "stop":
            return ProposedAction(kind=ActionKind.STOP, description="Stop current task", stage="instant", confidence=1.0, latency_ms=(time.perf_counter() - t0) * 1000.0)

        continuing = step_num > 1 or bool(history)
        if history and _is_stuck(history, snap):
            return ProposedAction(
                kind=ActionKind.ASK,
                description="Stopped: screen did not change",
                stage="planner",
                confidence=1.0,
                text=f"I tried {history[-1].description!r} twice but the screen did not change. How should I continue with {task!r}?",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # --- Stage 1: Instant Skyfall Layer (< 1 ms, zero model!) ---
        inst = None if continuing else self._try_instant_layer(task, snap, allow_ocr)
        if inst is not None:
            inst.done = inst.kind in _TERMINAL_KINDS or not inst.remainder
            inst.latency_ms = (time.perf_counter() - t0) * 1000.0
            self._apply_safety(inst, snap, task, allowed, is_mcp_agent)
            return inst

        # --- Stage 2: Compact Fast Local NPU Model ---
        if self.model is not None:
            action = self._decide_with_model(task, snap, allow_ocr, history=history, step_num=step_num, max_steps=max_steps)
            action.latency_ms = (time.perf_counter() - t0) * 1000.0
            self._apply_safety(action, snap, task, allowed, is_mcp_agent)
            return action

        # --- Offline Fallback (when --no-model) ---
        el = None if continuing else _find_element_by_name(normalize_request(task), snap.elements)
        if el is not None:
            act = ProposedAction(kind=ActionKind.CLICK, description=f"Click {el.role} {el.label!r}", stage="instant", confidence=0.9, element=el, x=el.rect.cx, y=el.rect.cy, latency_ms=(time.perf_counter() - t0) * 1000.0)
            self._apply_safety(act, snap, task, allowed, is_mcp_agent)
            return act
        return ProposedAction(kind=ActionKind.ASK, description="No local model loaded", stage="instant", confidence=0.0, text=f"No local model is loaded to handle {task!r}.", latency_ms=(time.perf_counter() - t0) * 1000.0)

    def _has_recent_streamed_frame(self, snap: ScreenSnapshot, max_age_s: float = 1.2) -> bool:
        fn = getattr(self.model, "has_recent_frame", None)
        if callable(fn) and snap.hwnd > 1:
            try:
                return bool(fn(snap.hwnd, snap.window_title, max_age_s=max_age_s))
            except TypeError:
                return bool(fn(snap.hwnd, snap.window_title, max_age_s))
            except Exception:
                return False
        return False

    def _prepare_visual_delta(
        self, snap: ScreenSnapshot, force_fresh: bool = False
    ) -> tuple[Optional[tuple[bytes, int, int]], bool, Optional[tuple[str, bytes]]]:
        """Resolve whether to reuse persistent KV visual context or attach a fresh delta image.

        Returns `(image_tuple_or_None, has_streamed_context, seen_frame_meta_or_None)`.
        When `force_fresh` is True (e.g. step 2+ of a multi-step goal right after acting),
        always captures the current screen rather than trusting a pre-action cached frame.
        """
        if not force_fresh and self._has_recent_streamed_frame(snap, max_age_s=1.2):
            return (None, True, None)

        if not (
            self.config.enable_vision_in_llm
            and self.model is not None
            and getattr(self.model, "supports_vision", False)
            and snap.hwnd > 1
            and snap.window_rect.is_valid
        ):
            return (None, False, None)

        try:
            rgb_cap = capture_rect_rgb_scaled(snap.window_rect, max_tokens=160)
        except Exception:
            return (None, False, None)

        same_fn = getattr(self.model, "has_same_frame", None)
        if not force_fresh and callable(same_fn):
            try:
                if same_fn(
                    snap.hwnd,
                    snap.window_title,
                    sha256=rgb_cap.sha256,
                    rgb_bytes=rgb_cap.rgb_bytes,
                ):
                    return (None, True, None)
            except Exception:
                pass

        return (
            (rgb_cap.rgb_bytes, rgb_cap.width, rgb_cap.height),
            False,
            (rgb_cap.sha256, rgb_cap.rgb_bytes),
        )

    def _mark_model_frame_seen(
        self, snap: ScreenSnapshot, seen_meta: Optional[tuple[str, bytes]]
    ) -> None:
        if seen_meta is None or self.model is None:
            return
        fn = getattr(self.model, "mark_frame_seen", None)
        if callable(fn):
            try:
                fn(snap.hwnd, snap.window_title, sha256=seen_meta[0], rgb_bytes=seen_meta[1])
            except Exception:
                pass

    def _capture_llm_image(self, snap: ScreenSnapshot) -> Optional[tuple[bytes, int, int]]:
        if (
            self.config.enable_vision_in_llm
            and self.model is not None
            and getattr(self.model, "supports_vision", False)
            and snap.hwnd > 1
            and snap.window_rect.is_valid
        ):
            try:
                rgb_cap = capture_rect_rgb_scaled(snap.window_rect, max_tokens=160)
                return (rgb_cap.rgb_bytes, rgb_cap.width, rgb_cap.height)
            except Exception:
                return None
        return None

    def _call_model_generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 64,
        image: Optional[tuple[bytes, int, int]] = None,
    ) -> str:
        assert self.model is not None
        if image is not None:
            try:
                return self.model.generate(system_prompt, user_prompt, max_tokens=max_tokens, image=image)
            except TypeError:
                return self.model.generate(system_prompt, user_prompt, max_tokens=max_tokens)
        return self.model.generate(system_prompt, user_prompt, max_tokens=max_tokens)

    def _ranked_controls(self, task: str, snap: ScreenSnapshot) -> str:
        habits = self.memory.get_habit_counts(snap.app_name) if self.memory else None
        return _format_controls(rank_candidates(snap.elements, task, limit=24, habit_counts=habits))

    def _memory_section(self, task: str) -> str:
        """Saved facts and recent actions relevant to `task`, or an empty string."""
        if self.memory is None:
            return ""
        parts: list[str] = []
        facts = self.memory.list_facts(query=task, limit=3)
        if facts:
            parts.append("Memory:\n" + "\n".join(f"- {f['content']}" for f in facts))
        low_t = task.lower()
        if any(w in low_t for w in ("again", "last", "previous", "before", "history", "recent", "remember")):
            recent = self.memory.format_recent_context(limit=3)
            if recent:
                parts.append("Recent:\n" + recent)
        return "\n" + "\n".join(parts) + "\n" if parts else ""

    def _decide_with_native_tools(
        self,
        task: str,
        snap: ScreenSnapshot,
        allow_ocr: Optional[bool],
        history: Optional[list[StepRecord]],
        step_num: int,
        max_steps: Optional[int],
    ) -> ProposedAction:
        """Plan the next step through the model's native tool calls.

        Step 1 opens a user turn. Later steps answer the model's last tool call with the result and the
        new screen, so it checks the outcome and either calls another tool or says that it is finished.
        """
        assert self.model is not None
        model: Any = self.model
        controls_str = self._ranked_controls(task, snap)
        app, window = snap.app_name or "Desktop", snap.window_title or "(none)"
        image, _, seen_meta = self._prepare_visual_delta(snap, force_fresh=step_num > 1 or bool(history))

        raw: Optional[str] = None
        if history and history[-1].tool_name:
            # By now the request is far back in context: without a reminder E2B keeps acting after it is done
            result = (
                f"{history[-1].result or 'ok'}. The request was: {task}. "
                "If the screen shows it is done, reply in plain text without calling a tool."
            )
            fields = {"app": app, "controls": controls_str, "result": result, "window": window}
            try:
                raw = model.send_tool_response(history[-1].tool_name, fields, image=image)
            except ToolContextLost:
                pass  # Restate the goal and its progress in a new turn below
        if raw is None:
            prompt = f"App: {app} | Window: {window}\nControls:\n{controls_str}\n{self._memory_section(task)}User request: {task}"
            if history:
                limit = max_steps if max_steps is not None else self.config.max_steps_per_task
                prompt += f"\nStep {step_num}/{limit}. Steps so far:\n{_format_history(history)}"
            raw = model.call_with_tools(prompt, image=image)
        self._mark_model_frame_seen(snap, seen_meta)

        thought, calls, plain = parse_gemma_tool_calls(raw)
        if calls:
            tname, targs = calls[0]
            action = self._map_tool_call(tname, targs, task, snap, allow_ocr)
            action.tool_name = tname
            action.thought = thought
            action.done = action.kind in _TERMINAL_KINDS or not self.config.enable_multi_step
            return action

        if history and not raw.strip():
            # The model ended its turn at once: it sees nothing left to do
            return ProposedAction(
                kind=ActionKind.DONE,
                description="Goal complete",
                stage="model",
                confidence=0.6,
                text=f"No further steps needed. Last step: {history[-1].description}",
            )
        # The remains of a cut-off or garbled call must never pass for a final answer
        if not plain or any(token in raw for token in (TOOL_CALL_OPEN, TOOL_CALL_CLOSE, QUOTE)):
            return ProposedAction(
                kind=ActionKind.ASK,
                description="Could not parse model action",
                stage="model",
                confidence=0.2,
                text=f"I stopped without a clear next step. Please check whether {task!r} is complete.",
                thought=thought,
            )
        obj = _extract_json_object(plain)
        if obj is not None and obj.get("action"):
            return self._resolve_json_action(obj, task, snap, allow_ocr, step_num=step_num)
        finished = step_num > 1
        return ProposedAction(
            kind=ActionKind.DONE if finished else ActionKind.ANSWER,
            description="Goal complete" if finished else "Answer",
            stage="model",
            confidence=0.9,
            text=plain,
            thought=thought,
        )

    def _map_tool_call(
        self,
        tname: str,
        targs: dict[str, Any],
        task: str,
        snap: ScreenSnapshot,
        allow_ocr: Optional[bool],
    ) -> ProposedAction:
        """Map a native tool call onto an action, tolerating the argument slips small models make."""

        def number(name: str, default: int) -> int:
            try:
                return int(float(targs.get(name) or default))
            except (TypeError, ValueError, OverflowError):
                return default

        def refuse(description: str, text: str) -> ProposedAction:
            return ProposedAction(kind=ActionKind.ASK, description=description, stage="model", confidence=0.3, text=text)

        args = dict(targs)
        if tname == "wait":
            secs = max(1, min(3, number("seconds", 2)))
            return ProposedAction(kind=ActionKind.WAIT, description=f"Wait {secs}s", stage="model", confidence=0.95, amount=secs)
        if tname == "type_text":
            eid = str(args.get("id") or "").strip("[] ")
            if not str(args.get("text") or ""):
                return refuse("No text to type", f"I wasn't sure what to type for {task!r}.")
            # Typing into whatever has focus instead could put the text anywhere
            if eid and snap.element_by_id(eid) is None:
                return refuse("Target not found on screen", f"I couldn't find input {eid!r} on {snap.app_name or 'this screen'}.")
            args["submit"] = _parse_done_flag(args.get("submit")) is True
        elif tname == "scroll":
            args["amount"] = number("amount", 4)
        elif tname == "press" and isinstance(args.get("keys"), list):
            args["keys"] = [part for k in args["keys"] for part in (str(k).split("+") if len(str(k)) > 1 else [str(k)])]
        elif tname not in ("click", "click_point", "press", "open_url", "open_app"):
            return refuse(f"Unknown tool {tname!r}", f"I tried an unavailable tool {tname!r} for {task!r}.")
        args["action"] = "type" if tname == "type_text" else tname
        return self._map_json_action(args, task, snap, allow_ocr)

    def _should_use_decision_readout(self) -> bool:
        if self.model is None or not getattr(self.config, "enable_decision_readout", False):
            return False
        if not getattr(self.model, "supports_decision_scoring", False):
            return False
        if getattr(self.model, "supports_native_tools", False) and not getattr(self.config, "force_decision_readout", False):
            return False
        return True

    def _decide_with_readout(
        self,
        task: str,
        snap: ScreenSnapshot,
        allow_ocr: Optional[bool],
        history: Optional[list[StepRecord]],
        step_num: int,
    ) -> ProposedAction:
        from .decider import DecisionReadoutEngine

        habits = self.memory.get_habit_counts(snap.app_name) if self.memory else None
        # Reuse cached Step-1 plan & cursor across steps of the same multi-step goal; clear on new step 1.
        cached_plan: Optional[list[str]] = None
        cached_cursor: int = 0
        if step_num <= 1 and not history:
            self._active_plan = None
        elif self._active_plan is not None and self._active_plan[0] == task:
            cached_plan = self._active_plan[1]
            cached_cursor = self._active_plan[2]

        engine = DecisionReadoutEngine(self.model, self.config, escalator=self.escalator)
        action, new_plan, new_cursor = engine.decide_step(
            task,
            snap,
            history=history,
            step_num=step_num,
            habit_counts=habits,
            image=None,  # UIA text-first fast path; OCR/vision runs on fallback when confidence is low
            multi_step=self.config.enable_multi_step,
            plan=cached_plan,
            plan_cursor=cached_cursor,
        )
        if new_plan and len(new_plan) >= 2:
            self._active_plan = (task, new_plan, new_cursor)
        if action.kind in _TERMINAL_KINDS:
            self._active_plan = None

        # Normalize OPEN_APP / OPEN_URL through bloodDive's APP_INDEX & URL helper
        if action.kind == ActionKind.OPEN_APP and action.target_app:
            app_name = action.target_app
            maybe_url = normalize_spoken_url(app_name)
            if maybe_url is not None:
                action.kind = ActionKind.OPEN_URL
                action.target_app = maybe_url
                action.text = ""
                action.description = f"Open {maybe_url}"
            else:
                entry = APP_INDEX.resolve(app_name)
                if entry is not None:
                    action.target_app = entry.name
                    action.text = entry.launch
                    action.description = f"Open {entry.name}"
                else:
                    on_screen = _find_element_by_name(app_name, snap.elements)
                    if on_screen is not None:
                        action.kind = ActionKind.CLICK
                        action.element = on_screen
                        action.x = on_screen.rect.cx
                        action.y = on_screen.rect.cy
                        action.description = f"Click {on_screen.role} {on_screen.label!r}"
        elif action.kind == ActionKind.OPEN_URL and action.target_app:
            norm_url = normalize_spoken_url(action.target_app) or action.target_app
            if norm_url and not norm_url.lower().startswith(("http://", "https://")):
                norm_url = "https://" + norm_url
            action.target_app = norm_url
            action.description = f"Open {norm_url}"
        elif action.kind == ActionKind.ASK and action.description == "Target not found on screen":
            # Only attempt OCR / vision grounding if we have a real live window
            grounded = self._ground_non_uia(task, snap, allow_ocr)
            if grounded is not None:
                return grounded

        # When a multi-step plan is active, always re-observe after acting so Step N+1 can pick
        # the next subgoal or verify DONE via the decision model (no static regex routing!).
        if action.kind not in _TERMINAL_KINDS and self.config.enable_multi_step and new_plan:
            action.done = False
        return action

    def _decide_with_model(
        self,
        task: str,
        snap: ScreenSnapshot,
        allow_ocr: Optional[bool],
        history: Optional[list[StepRecord]] = None,
        step_num: int = 1,
        max_steps: Optional[int] = None,
    ) -> ProposedAction:
        assert self.model is not None
        if self._should_use_decision_readout():
            if step_num <= 1 and not history and _is_screen_question(task):
                return self._answer_question_directly(task, snap)
            return self._decide_with_readout(task, snap, allow_ocr, history, step_num)
        if getattr(self.model, "supports_native_tools", False):
            return self._decide_with_native_tools(task, snap, allow_ocr, history, step_num, max_steps)
        if step_num <= 1 and not history and _is_screen_question(task):
            return self._answer_question_directly(task, snap)
        controls_str = self._ranked_controls(task, snap)
        mem_section = self._memory_section(task)

        image, has_streamed, seen_meta = self._prepare_visual_delta(snap, force_fresh=step_num > 1)
        multi = self.config.enable_multi_step

        # Ultra-compact prompt (~240 tokens) with thought/done inline so models actually emit them!
        if image is not None:
            intro = "Windows desktop agent with attached screenshot. "
            guidance = (
                "Click a listed UIA control by id, OR click any visible non-UIA element using normalized "
                "0..1000 coordinates on the attached screenshot, OR answer visual questions directly from the screenshot.\n"
            )
        elif has_streamed:
            intro = "Windows desktop agent. Use the live streamed screen history in context. "
            guidance = (
                "Click a listed UIA control by id, OR click any visible non-UIA element using normalized "
                "0..1000 coordinates on the latest streamed screen, OR answer visual/history questions directly from context.\n"
            )
        else:
            intro = "Windows desktop agent. "
            guidance = ""

        has_vision_ctx = image is not None or has_streamed
        if multi:
            cp = '{"thought":"...","action":"click_point","x":0..1000,"y":0..1000,"done":false} | ' if has_vision_ctx else ""
            sys_prompt = (
                f"{intro}Reply with ONLY ONE JSON object using these exact keys:\n"
                f'{{"thought":"brief reason","action":"click","id":"eN","done":false}} | {cp}'
                '{"thought":"...","action":"type","text":"full text","id":"eN","submit":false,"done":false} | '
                '{"thought":"...","action":"press","keys":["ctrl","t"],"done":false} | '
                '{"thought":"...","action":"scroll","direction":"down","done":false} | '
                '{"thought":"...","action":"open_url","url":"https://...","done":false} | '
                '{"thought":"...","action":"open_app","app":"Name","done":false} | '
                '{"thought":"...","action":"done","text":"what was accomplished"} | '
                '{"thought":"...","action":"answer","text":"..."} | {"thought":"...","action":"ask","text":"..."}\n'
                "Rules: Do ONE next step toward Goal. Set done:false if more steps remain after this action; use action:done only when Goal is ALREADY complete on screen. "
                "Never type an in-page search query into the browser 'Address and search bar' — use the site's own search box. "
                "Only set submit:true if asked to search/send/submit; type the full requested text.\n"
                f"{guidance}"
                f"App: {snap.app_name or 'Desktop'} | Window: {snap.window_title or '(none)'}\n"
                f"Controls:\n{controls_str}{mem_section}"
            )
        else:
            cp = '{"action":"click_point","x":0..1000,"y":0..1000} | ' if has_vision_ctx else ""
            sys_prompt = (
                f"{intro}Reply with ONLY ONE JSON object:\n"
                f'{{"action":"click","id":"eN"}} | {cp}'
                '{"action":"type","text":"...","id":"eN","submit":true} | '
                '{"action":"press","keys":["ctrl","t"]} | {"action":"scroll","direction":"down"} | '
                '{"action":"open_url","url":"https://..."} | {"action":"open_app","app":"Name"} | '
                '{"action":"point","id":"eN"} | {"action":"remember","fact":"..."} | '
                '{"action":"answer","text":"..."} | {"action":"ask","text":"..."}\n'
                f"{guidance}"
                f"App: {snap.app_name or 'Desktop'} | Window: {snap.window_title or '(none)'}\n"
                f"Controls:\n{controls_str}{mem_section}"
            )

        user_prompt = f"Request: {task}"
        if multi:
            limit = max_steps if max_steps is not None else self.config.max_steps_per_task
            user_prompt = f"Goal: {task}\nStep {step_num}/{limit}"
            if history:
                user_prompt += "\nSteps so far:\n" + _format_history(history)

        # Leave room for `thought` so the JSON object is never truncated mid-way
        raw = self._call_model_generate(sys_prompt, user_prompt, max_tokens=112 if multi else 64, image=image)
        self._mark_model_frame_seen(snap, seen_meta)
        obj = _extract_json_object(raw)
        if obj is None:
            cleaned = raw.strip()
            if cleaned and not cleaned.startswith("{"):
                return ProposedAction(kind=ActionKind.ANSWER, description="Model reply", stage="model", confidence=0.75, text=cleaned)
            return ProposedAction(kind=ActionKind.ASK, description="Could not parse model action", stage="model", confidence=0.2, text=f"I wasn't sure how to act on {task!r}.")

        return self._resolve_json_action(obj, task, snap, allow_ocr, step_num=step_num)

    def _resolve_json_action(
        self,
        obj: dict[str, Any],
        task: str,
        snap: ScreenSnapshot,
        allow_ocr: Optional[bool],
        step_num: int = 1,
    ) -> ProposedAction:
        """Map the model's JSON onto an action, then attach its `thought` and `done` state."""
        action = self._map_json_action(obj, task, snap, allow_ocr)
        action.thought = str(obj.get("thought") or "").strip()
        if action.kind in _TERMINAL_KINDS or not self.config.enable_multi_step:
            action.done = True
        else:
            explicit = _parse_done_flag(obj.get("done"))
            is_multi_goal = step_num > 1 or _has_multi_step_cues(task)
            # If step 1 of an obvious multi-step goal only performed a navigation/app/tab switch,
            # always re-observe the resulting screen even if the model optimistically set done=true.
            is_nav_step = action.kind in (ActionKind.OPEN_APP, ActionKind.OPEN_URL) or (
                action.kind == ActionKind.CLICK
                and action.element is not None
                and action.element.role in ("Hyperlink", "TabItem", "ListItem", "MenuItem")
            )
            if step_num == 1 and _has_multi_step_cues(task) and is_nav_step:
                action.done = False
            else:
                action.done = explicit if explicit is not None else not is_multi_goal
        return action

    def _map_json_action(
        self,
        obj: dict[str, Any],
        task: str,
        snap: ScreenSnapshot,
        allow_ocr: Optional[bool],
    ) -> ProposedAction:
        act = str(obj.get("action") or "").strip().lower()

        if act == "done":
            return ProposedAction(kind=ActionKind.DONE, description="Goal complete", stage="model", confidence=0.95, text=str(obj.get("text") or "").strip() or "Completed.")

        if act in ("click", "double_click", "right_click", "point"):
            eid = str(obj.get("id") or "").strip("[] ")
            label_hint = str(obj.get("label") or obj.get("target") or "").strip()
            el = snap.element_by_id(eid) if eid else None
            if el is None and label_hint:
                el = _find_element_by_name(label_hint, snap.elements)
            if el is None:
                el = _find_element_by_name(task, snap.elements)
            if el is not None:
                lbl_low = (el.label or "").strip().lower()
                # Never blindly click a disabled control, full-page Document background, or unrequested window chrome
                if (
                    not el.is_enabled
                    or el.role == "Document"
                    or (lbl_low in ("minimize", "maximize", "restore", "close") and lbl_low not in task.lower())
                ):
                    grounded = self._ground_non_uia(label_hint or task, snap, allow_ocr)
                    if grounded is not None:
                        return grounded
                    return ProposedAction(kind=ActionKind.ASK, description=f"Refused ungrounded click on {el.role} {el.label!r}", stage="model", confidence=0.25, text=f"I couldn't find a specific control matching {task!r} on {snap.app_name or 'this screen'}.")
                kind = {"double_click": ActionKind.DOUBLE_CLICK, "right_click": ActionKind.RIGHT_CLICK, "point": ActionKind.POINT}.get(act, ActionKind.CLICK)
                return ProposedAction(
                    kind=kind,
                    description=f"{'Pointing at' if kind == ActionKind.POINT else 'Click'} {el.role} {el.label!r}",
                    stage="model",
                    confidence=0.92,
                    element=el,
                    x=el.rect.cx,
                    y=el.rect.cy,
                    text=f"{el.role}: {el.label}" if kind == ActionKind.POINT else "",
                )
            grounded = self._ground_non_uia(label_hint or task, snap, allow_ocr)
            if grounded is not None:
                if act == "point":
                    grounded.kind = ActionKind.POINT
                    grounded.needs_confirmation = False
                return grounded
            return ProposedAction(kind=ActionKind.ASK, description="Target not found on screen", stage="model", confidence=0.3, text=f"I couldn't find {label_hint or eid or task!r} on {snap.app_name or 'this screen'}.")

        if act == "click_point":
            raw_x = obj.get("x")
            raw_y = obj.get("y")
            if raw_x is not None and raw_y is not None and snap.window_rect.is_valid:
                try:
                    nx = float(raw_x)
                    ny = float(raw_y)
                except (TypeError, ValueError):
                    nx = -1.0
                    ny = -1.0
                if 0.0 <= nx <= 1000.0 and 0.0 <= ny <= 1000.0:
                    gx = snap.window_rect.x + int(nx * snap.window_rect.width / 1000.0)
                    gy = snap.window_rect.y + int(ny * snap.window_rect.height / 1000.0)
                    label_hint = str(obj.get("label") or obj.get("target") or "").strip()
                    desc = (
                        f"Click visual target {label_hint!r} at ({gx}, {gy})"
                        if label_hint
                        else f"Click visual point ({gx}, {gy})"
                    )
                    return ProposedAction(
                        kind=ActionKind.CLICK_POINT,
                        description=desc,
                        stage="vision",
                        confidence=0.84,
                        needs_confirmation=True,
                        confirmation_reason="Vision-grounded click requires confirmation",
                        x=gx,
                        y=gy,
                    )
            return ProposedAction(
                kind=ActionKind.ASK,
                description="Invalid visual coordinates",
                stage="vision",
                confidence=0.25,
                text=f"I couldn't locate valid coordinates for {task!r} on {snap.app_name or 'this screen'}.",
            )

        if act == "type":
            text = str(obj.get("text") or "")
            eid = str(obj.get("id") or "").strip("[] ")
            el = snap.element_by_id(eid) if eid else None
            submit = bool(obj.get("submit", False))
            # Typing into a browser address bar without Enter leaves the URL un-navigated.
            if not submit and el is not None and el.label:
                lbl_low = el.label.lower()
                if "address" in lbl_low or "location bar" in lbl_low:
                    submit = True
            return ProposedAction(
                kind=ActionKind.TYPE,
                description=f"Type {text!r}" + (f" into {el.label!r}" if el and el.label else "") + (" + Enter" if submit else ""),
                stage="model",
                confidence=0.92,
                element=el,
                x=el.rect.cx if el else None,
                y=el.rect.cy if el else None,
                text=text,
                keys=["enter"] if submit else [],
            )

        if act == "press":
            raw_keys = obj.get("keys")
            if isinstance(raw_keys, list):
                keys = [str(k).strip().lower() for k in raw_keys if str(k).strip()]
            elif isinstance(raw_keys, str):
                keys = [k.strip().lower() for k in re.split(r"[+\s]+", raw_keys) if k.strip()]
            else:
                keys = []
            alias = {"cmd": "ctrl", "command": "ctrl", "return": "enter", "esc": "escape", "option": "alt", "super": "win", "meta": "win"}
            keys = [alias.get(k, k) for k in keys]
            if keys:
                return ProposedAction(kind=ActionKind.PRESS, description=f"Press {'+'.join(keys)}", stage="model", confidence=0.92, keys=keys)

        if act == "scroll":
            direction = str(obj.get("direction") or "down").strip().lower()
            if direction not in ("up", "down", "left", "right"):
                direction = "down"
            amount = int(obj.get("amount") or 4)
            return ProposedAction(kind=ActionKind.SCROLL, description=f"Scroll {direction}", stage="model", confidence=0.92, direction=direction, amount=max(1, min(15, amount)))

        if act == "open_url":
            raw_url = str(obj.get("url") or "").strip()
            host = re.sub(r"^https?://(?:www\.)?", "", raw_url.lower()).split("/")[0]
            stem = host.split(".")[0] if "." in host else host
            if stem and "." not in task.lower() and " dot " not in task.lower():
                app_entry = APP_INDEX.resolve(stem)
                if app_entry is not None and stem in task.lower() and (app_entry.name.lower() == stem or stem in (a.lower() for a in app_entry.aliases)):
                    return ProposedAction(kind=ActionKind.OPEN_APP, description=f"Open {app_entry.name}", stage="model", confidence=0.94, target_app=app_entry.name, text=app_entry.launch)
            url = normalize_spoken_url(raw_url) or raw_url
            if url and not url.lower().startswith(("http://", "https://")):
                url = "https://" + url
            if url:
                return ProposedAction(kind=ActionKind.OPEN_URL, description=f"Open {url}", stage="model", confidence=0.94, target_app=url)

        if act == "open_app":
            app_name = str(obj.get("app") or obj.get("name") or "").strip()
            maybe_url = normalize_spoken_url(app_name)
            if maybe_url is not None:
                return ProposedAction(kind=ActionKind.OPEN_URL, description=f"Open {maybe_url}", stage="model", confidence=0.92, target_app=maybe_url)
            on_screen = _find_element_by_name(app_name, snap.elements)
            entry = APP_INDEX.resolve(app_name)
            if on_screen is not None and entry is None:
                return ProposedAction(kind=ActionKind.CLICK, description=f"Click {on_screen.role} {on_screen.label!r}", stage="model", confidence=0.92, element=on_screen, x=on_screen.rect.cx, y=on_screen.rect.cy)
            if entry is not None:
                return ProposedAction(kind=ActionKind.OPEN_APP, description=f"Open {entry.name}", stage="model", confidence=0.94, target_app=entry.name, text=entry.launch)
            grounded = self._ground_non_uia(app_name, snap, allow_ocr)
            if grounded is not None:
                return grounded
            return ProposedAction(kind=ActionKind.ASK, description=f"Unknown app or item {app_name!r}", stage="model", confidence=0.35, text=f"I couldn't find an installed app or visible control matching {app_name!r}.")

        if act == "remember":
            fact = str(obj.get("fact") or obj.get("text") or "").strip()
            if self.memory is not None and fact:
                saved = self.memory.save_fact(fact)
                return ProposedAction(kind=ActionKind.ANSWER, description="Saved to local memory", stage="memory", confidence=1.0, text=f"Remembered: {saved}")

        if act == "answer":
            return ProposedAction(kind=ActionKind.ANSWER, description="Answer", stage="model", confidence=0.9, text=str(obj.get("text") or "").strip() or "I couldn't read enough detail from the screen.")

        if act == "decline":
            return ProposedAction(kind=ActionKind.DECLINE, description="Cannot fulfil on this screen", stage="model", confidence=0.85, text=str(obj.get("text") or f"Nothing on {snap.app_name or 'this screen'} fulfils {task!r}."))

        ask_txt = str(obj.get("text") or "").strip()
        return ProposedAction(kind=ActionKind.ASK, description="Clarification needed", stage="model", confidence=0.5, text=ask_txt or f"Could you clarify what you want me to do for {task!r}?")

    def _answer_question_directly(self, task: str, snap: ScreenSnapshot) -> ProposedAction:
        assert self.model is not None
        image, has_streamed, seen_meta = self._prepare_visual_delta(snap)
        if image is not None:
            sys_p = (
                "Answer the user's question directly in 1-2 concise sentences based on the attached screenshot.\n"
                f"Active App: {snap.app_name or 'Desktop'} | Window: {snap.window_title or '(none)'}"
            )
        elif has_streamed:
            sys_p = (
                "Answer the user's question directly in 1-2 concise sentences. Use the live streamed screen history in context.\n"
                f"Active App: {snap.app_name or 'Desktop'} | Window: {snap.window_title or '(none)'}"
            )
        else:
            controls_str = _format_controls(snap.elements[:30])
            sys_p = f"Answer in 1-2 short sentences using this Windows screen:\nApp: {snap.app_name} | Window: {snap.window_title}\nControls:\n{controls_str}"
        ans = self._call_model_generate(sys_p, task, max_tokens=96, image=image).strip()
        self._mark_model_frame_seen(snap, seen_meta)
        return ProposedAction(
            kind=ActionKind.ANSWER,
            description="Answer from screen",
            stage="vision" if (image is not None or has_streamed) else "model",
            confidence=0.90,
            text=ans or "I couldn't read enough detail from the screen.",
        )

    def _ground_non_uia(
        self, target: str, snap: ScreenSnapshot, allow_ocr: Optional[bool]
    ) -> Optional[ProposedAction]:
        use_ocr = self.config.enable_ocr_fallback if allow_ocr is None else allow_ocr
        cap = None
        if use_ocr and snap.hwnd > 1 and snap.window_rect.is_valid:
            cap = capture_rect_png(snap.window_rect)
            lines = OCR_CACHE.recognize(cap)
            q = (target or "").strip(" .!?\"'").lower()
            if q and lines:
                exact = [ln for ln in lines if ln.text.strip().lower() == q]
                hit = exact[0] if len(exact) == 1 else next((ln for ln in lines if q in ln.text.strip().lower()), None)
                if hit is not None:
                    return ProposedAction(
                        kind=ActionKind.CLICK_POINT,
                        description=f"Click OCR text {hit.text!r}",
                        stage="ocr",
                        confidence=0.85,
                        needs_confirmation=True,
                        confirmation_reason="OCR screenshot click requires confirmation",
                        x=hit.rect.cx,
                        y=hit.rect.cy,
                        text=hit.text,
                    )

        if (
            self.config.enable_vision_fallback
            and self.model is not None
            and getattr(self.model, "supports_vision", False)
            # A grounding turn would cut into the pending tool call, whose response must come next
            and not getattr(self.model, "awaiting_tool_response", False)
            and snap.hwnd > 1
            and snap.window_rect.is_valid
        ):
            image_rgb: Optional[tuple[bytes, int, int]] = None
            try:
                rgb_cap = capture_rect_rgb_scaled(snap.window_rect, max_tokens=160)
                image_rgb = (rgb_cap.rgb_bytes, rgb_cap.width, rgb_cap.height)
            except Exception:
                image_rgb = None
            if cap is None:
                cap = capture_rect_png(snap.window_rect)
            try:
                pt = self.model.ground_vision(
                    cap.png_bytes,
                    target,
                    snap.window_rect.width,
                    snap.window_rect.height,
                    image_rgb=image_rgb,
                )
            except TypeError:
                pt = self.model.ground_vision(
                    cap.png_bytes,
                    target,
                    snap.window_rect.width,
                    snap.window_rect.height,
                )
            if pt is not None:
                gx = snap.window_rect.x + pt[0]
                gy = snap.window_rect.y + pt[1]
                return ProposedAction(
                    kind=ActionKind.CLICK_POINT,
                    description=f"Click visual target {target!r} at ({gx}, {gy})",
                    stage="vision",
                    confidence=0.82,
                    needs_confirmation=True,
                    confirmation_reason="Vision-grounded click requires confirmation",
                    x=gx,
                    y=gy,
                )
        return None

    def _apply_safety(
        self,
        action: ProposedAction,
        snap: ScreenSnapshot,
        task: str,
        allowed: set[str],
        is_mcp_agent: bool,
    ) -> None:
        dec = evaluate_safety(action, snap, task, self.config, allowed, is_mcp_agent=is_mcp_agent)
        if dec.blocked:
            action.kind = ActionKind.DECLINE
            action.done = True
            action.description = dec.block_reason
            action.text = dec.block_reason
            action.needs_confirmation = False
        elif dec.needs_confirmation:
            action.needs_confirmation = True
            action.confirmation_reason = dec.confirmation_reason

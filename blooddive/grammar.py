"""Instant-layer natural-language grammar, self-correction resolver, and Windows keymap.

Resolves everyday desktop commands in < 1 ms with zero LLM latency before falling through
to the local Hexagon NPU model router.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from .apps import APP_INDEX
from .types import ActionKind, ProposedAction

# ---------------------------------------------------------------------------
# Self-Correction & Filler Normalization
# ---------------------------------------------------------------------------

_POLITE_PREFIXES = (
    "hey blooddive",
    "ok blooddive",
    "okay blooddive",
    "blooddive",
    "hey computer",
    "please",
    "could you please",
    "could you",
    "can you please",
    "can you",
    "would you please",
    "would you",
    "go ahead and",
    "i want you to",
    "i'd like you to",
    "um",
    "uh",
    "okay",
    "ok",
    "so",
)

_CORRECTION_MARKERS = (
    ", actually ",
    " actually, ",
    " actually ",
    ", wait no, ",
    " wait no, ",
    " wait no ",
    ", no wait, ",
    " no wait ",
    ", i mean ",
    " i mean ",
    ", sorry, ",
    " scratch that, ",
    " scratch that ",
    ", never mind, ",
    " instead ",
)

_SESSION_CONTROL_MAP: dict[str, str] = {
    "stop": "stop",
    "cancel": "stop",
    "abort": "stop",
    "halt": "stop",
    "quit": "stop",
    "never mind": "stop",
    "nevermind": "stop",
    "pause": "pause",
    "wait": "pause",
    "hold on": "pause",
    "resume": "resume",
    "continue": "resume",
    "yes": "confirm",
    "yeah": "confirm",
    "yep": "confirm",
    "confirm": "confirm",
    "allow": "confirm",
    "do it": "confirm",
    "go ahead": "confirm",
    "no": "deny",
    "nope": "deny",
    "deny": "deny",
    "don't": "deny",
}

_URL_RE = re.compile(
    r"^(?:open|go to|navigate to|visit|browse to|load|take me to)\s+"
    r"(?P<url>(?:https?://)?(?:www\.)?[a-z0-9-]+(?:\.[a-z0-9-]+)+(?:/[^\s]*)?)"
    r"(?:\s+in\s+(?P<browser>[a-z0-9 ._-]+))?$",
    re.IGNORECASE,
)

_BARE_DOMAIN_RE = re.compile(
    r"^(?:https?://)?(?:www\.)?[a-z0-9-]+(?:\.[a-z]{2,12})+(?:/[^\s]*)?$",
    re.IGNORECASE,
)

COMMON_WEBSITES: dict[str, str] = {
    "google": "https://www.google.com",
    "youtube": "https://www.youtube.com",
    "gmail": "https://mail.google.com",
    "github": "https://github.com",
    "reddit": "https://www.reddit.com",
    "wikipedia": "https://www.wikipedia.org",
    "amazon": "https://www.amazon.com",
    "netflix": "https://www.netflix.com",
    "linkedin": "https://www.linkedin.com",
    "notion": "https://www.notion.so",
    "chatgpt": "https://chatgpt.com",
    "claude": "https://claude.ai",
    "hacker news": "https://news.ycombinator.com",
    "x": "https://x.com",
    "twitter": "https://x.com",
}


def normalize_spoken_url(raw: str) -> Optional[str]:
    """Turn 'google.com.', 'google dot com', or 'youtube' into a clean https:// URL, or None."""
    s = raw.strip(" .,!?;:\"'")
    if not s:
        return None
    # Convert spoken "google dot com" -> "google.com"
    s_dot = re.sub(r"\s+dot\s+", ".", s, flags=re.IGNORECASE)
    if _BARE_DOMAIN_RE.match(s_dot):
        return s_dot if s_dot.lower().startswith(("http://", "https://")) else "https://" + s_dot.lower()
    low = s.lower()
    if low in COMMON_WEBSITES:
        return COMMON_WEBSITES[low]
    return None

# Canonical Windows key shortcuts for everyday commands
WINDOWS_KEYMAP: dict[str, tuple[list[str], str]] = {
    "new tab": (["ctrl", "t"], "Open a new tab"),
    "open a new tab": (["ctrl", "t"], "Open a new tab"),
    "open new tab": (["ctrl", "t"], "Open a new tab"),
    "close tab": (["ctrl", "w"], "Close the current tab"),
    "close this tab": (["ctrl", "w"], "Close the current tab"),
    "close the tab": (["ctrl", "w"], "Close the current tab"),
    "reopen tab": (["ctrl", "shift", "t"], "Reopen the last closed tab"),
    "reopen closed tab": (["ctrl", "shift", "t"], "Reopen the last closed tab"),
    "next tab": (["ctrl", "tab"], "Switch to the next tab"),
    "previous tab": (["ctrl", "shift", "tab"], "Switch to the previous tab"),
    "prev tab": (["ctrl", "shift", "tab"], "Switch to the previous tab"),
    "go back": (["alt", "left"], "Go back"),
    "back": (["alt", "left"], "Go back"),
    "go forward": (["alt", "right"], "Go forward"),
    "forward": (["alt", "right"], "Go forward"),
    "reload": (["ctrl", "r"], "Reload"),
    "reload page": (["ctrl", "r"], "Reload page"),
    "refresh": (["ctrl", "r"], "Refresh"),
    "refresh page": (["ctrl", "r"], "Refresh page"),
    "zoom in": (["ctrl", "plus"], "Zoom in"),
    "zoom out": (["ctrl", "minus"], "Zoom out"),
    "actual size": (["ctrl", "0"], "Reset zoom to actual size"),
    "reset zoom": (["ctrl", "0"], "Reset zoom to actual size"),
    "undo": (["ctrl", "z"], "Undo"),
    "redo": (["ctrl", "y"], "Redo"),
    "copy": (["ctrl", "c"], "Copy"),
    "copy that": (["ctrl", "c"], "Copy"),
    "paste": (["ctrl", "v"], "Paste"),
    "cut": (["ctrl", "x"], "Cut"),
    "select all": (["ctrl", "a"], "Select all"),
    "save": (["ctrl", "s"], "Save"),
    "save file": (["ctrl", "s"], "Save file"),
    "print": (["ctrl", "p"], "Print"),
    "new window": (["ctrl", "n"], "Open a new window"),
    "open a new window": (["ctrl", "n"], "Open a new window"),
    "open new window": (["ctrl", "n"], "Open a new window"),
    "focus address bar": (["ctrl", "l"], "Focus address bar"),
    "address bar": (["ctrl", "l"], "Focus address bar"),
    "switch window": (["alt", "tab"], "Switch window"),
    "switch apps": (["alt", "tab"], "Switch window"),
    "show desktop": (["win", "d"], "Show desktop"),
    "minimize all": (["win", "d"], "Show desktop"),
    "screenshot": (["win", "shift", "s"], "Open Snipping Tool"),
    "take a screenshot": (["win", "shift", "s"], "Open Snipping Tool"),
    "open find": (["ctrl", "f"], "Open Find bar"),
    "find on page": (["ctrl", "f"], "Open Find bar"),
    "search page": (["ctrl", "f"], "Open Find bar"),
    "page down": (["pagedown"], "Page down"),
    "page up": (["pageup"], "Page up"),
    "top of page": (["ctrl", "home"], "Jump to top of page"),
    "scroll to top": (["ctrl", "home"], "Jump to top of page"),
    "bottom of page": (["ctrl", "end"], "Jump to bottom of page"),
    "scroll to bottom": (["ctrl", "end"], "Jump to bottom of page"),
}

_WINDOW_SNAP_MAP: dict[str, tuple[list[str], str]] = {
    "snap left": (["win", "left"], "Snap window to left half"),
    "put this window on the left": (["win", "left"], "Snap window to left half"),
    "put this window on the left half": (["win", "left"], "Snap window to left half"),
    "move window left": (["win", "left"], "Snap window to left half"),
    "snap right": (["win", "right"], "Snap window to right half"),
    "put this window on the right": (["win", "right"], "Snap window to right half"),
    "put this window on the right half": (["win", "right"], "Snap window to right half"),
    "move window right": (["win", "right"], "Snap window to right half"),
    "maximize": (["win", "up"], "Maximize window"),
    "maximize window": (["win", "up"], "Maximize window"),
    "maximize this window": (["win", "up"], "Maximize window"),
    "minimize": (["win", "down"], "Minimize window"),
    "minimize window": (["win", "down"], "Minimize window"),
    "minimize this window": (["win", "down"], "Minimize window"),
}

_KEY_ALIASES: dict[str, str] = {
    "control": "ctrl",
    "command": "ctrl",  # Map macOS-habituated "cmd" requests gracefully to Windows Ctrl
    "cmd": "ctrl",
    "windows": "win",
    "super": "win",
    "meta": "win",
    "option": "alt",
    "return": "enter",
    "esc": "escape",
    "del": "delete",
    "spacebar": "space",
    "back": "backspace",
    "pgup": "pageup",
    "pgdn": "pagedown",
}


def resolve_self_correction(text: str) -> str:
    """Apply Skyfall-style speech self-corrections: 'open edge, actually open notepad' -> 'open notepad'."""
    low = text.lower()
    best_idx = -1
    best_len = 0
    for marker in _CORRECTION_MARKERS:
        idx = low.rfind(marker)
        if idx > best_idx:
            best_idx = idx
            best_len = len(marker)
    if best_idx != -1:
        tail = text[best_idx + best_len :].strip(" ,.")
        if tail:
            return tail
    return text.strip()


def strip_polite_prefix(text: str) -> str:
    t = text.strip()
    changed = True
    while changed and t:
        changed = False
        low = t.lower()
        for pref in _POLITE_PREFIXES:
            if low == pref:
                return ""
            if low.startswith(pref + " ") or low.startswith(pref + ","):
                t = t[len(pref) :].lstrip(" ,.!?:;")
                changed = True
                break
    return t.strip()


def normalize_request(text: str) -> str:
    corrected = resolve_self_correction(text)
    return strip_polite_prefix(corrected)


def check_session_control(text: str) -> Optional[str]:
    low = strip_polite_prefix(text).lower().strip(" .,!?")
    return _SESSION_CONTROL_MAP.get(low)


_DANGLING_FRAGMENTS: set[str] = {
    "", "open", "click", "press", "type", "write", "scroll", "go", "go to",
    "show", "show me", "find", "search", "search for", "look up", "select",
    "choose", "close", "quit", "now", "now open", "now click", "and", "the",
    "a", "an", "yo", "yo and", "hey", "hi", "hello", "hmm", "hm", "huh",
    "thanks", "thank you", "cool", "nice", "great", "alright", "all right", "got it",
}


def is_ignorable_voice_fragment(text: str) -> bool:
    """True for bare fillers, acknowledgments, or dangling verbs that shouldn't trigger an action."""
    norm = normalize_request(text).lower().strip(" .,!?;:")
    if not norm or len(norm) <= 1 or norm in _DANGLING_FRAGMENTS:
        return True
    if norm in _SESSION_CONTROL_MAP:
        return True
    # Strip leading "now " ("okay, now open.")
    if norm.startswith("now "):
        rest = norm[4:].strip()
        if rest in _DANGLING_FRAGMENTS:
            return True
    return False


def _parse_key_combo(raw: str) -> Optional[list[str]]:
    cleaned = raw.strip().lower()
    if not cleaned:
        return None
    # Handle "ctrl + shift + t", "ctrl+t", "control c", "enter", "f5", "7"
    parts = re.split(r"\s*\+\s*|\s+", cleaned)
    parts = [_KEY_ALIASES.get(p, p) for p in parts if p]
    if not parts or len(parts) > 4:
        return None
    valid_specials = {
        "ctrl", "alt", "shift", "win", "enter", "escape", "tab", "space",
        "backspace", "delete", "up", "down", "left", "right", "home", "end",
        "pageup", "pagedown", "insert", "plus", "minus",
        *(f"f{i}" for i in range(1, 13)),
    }
    for p in parts:
        if len(p) == 1 and (p.isalnum() or p in "/.,;'-=[]\\`"):
            continue
        if p in valid_specials:
            continue
        return None
    return parts


@dataclass
class GrammarMatch:
    action: ProposedAction


def parse_instant(raw_text: str) -> Optional[ProposedAction]:
    """Attempt to resolve `raw_text` purely via deterministic rules (< 1 ms, zero model)."""
    text = normalize_request(raw_text)
    if not text:
        return None

    low = text.lower().strip(" .!?")

    # 0. Session control
    ctrl = _SESSION_CONTROL_MAP.get(low)
    if ctrl == "stop":
        return ProposedAction(
            kind=ActionKind.STOP,
            description="Stop current task",
            stage="instant",
            confidence=1.0,
        )

    # 1. Split compound requests ("open notepad and type hello", "scroll down then reload")
    remainder = ""
    head_text = text
    for sep in (" then ", " and then ", " and ", ". "):
        idx = text.lower().find(sep)
        if idx > 0:
            candidate_head = text[:idx].strip(" ,.")
            candidate_tail = text[idx + len(sep) :].strip()
            if candidate_head and candidate_tail:
                # Avoid splitting "add 2 and 2" or "copy and paste" unless head is a full command
                parsed_head = _parse_single(candidate_head)
                if parsed_head is not None:
                    parsed_head.remainder = candidate_tail
                    return parsed_head

    return _parse_single(head_text)


def _parse_single(text: str) -> Optional[ProposedAction]:
    low = text.lower().strip(" .!?")

    # 1. Exact Windows keymap
    if low in WINDOWS_KEYMAP:
        keys, desc = WINDOWS_KEYMAP[low]
        return ProposedAction(
            kind=ActionKind.PRESS,
            description=desc,
            stage="instant",
            confidence=1.0,
            keys=list(keys),
        )

    # 2. Window snapping / maximize / minimize
    if low in _WINDOW_SNAP_MAP:
        keys, desc = _WINDOW_SNAP_MAP[low]
        return ProposedAction(
            kind=ActionKind.WINDOW_SNAP,
            description=desc,
            stage="instant",
            confidence=1.0,
            keys=list(keys),
        )

    # 3. Scroll commands
    m_scroll = re.match(
        r"^(?:scroll|move|swipe)\s+(up|down|left|right)(?:\s+(?:a lot|more|far|slightly|a little|\d+))?$",
        low,
    )
    if m_scroll:
        direction = m_scroll.group(1)
        amount = 4
        if "a lot" in low or "far" in low:
            amount = 8
        elif "little" in low or "slightly" in low:
            amount = 2
        else:
            nums = re.findall(r"\d+", low)
            if nums:
                amount = max(1, min(15, int(nums[0])))
        return ProposedAction(
            kind=ActionKind.SCROLL,
            description=f"Scroll {direction}",
            stage="instant",
            confidence=1.0,
            direction=direction,
            amount=amount,
        )

    # 4. Find on page (`find "foo"`) vs Web/Page Search (`search for skydive`, `google skydive`)
    m_search = re.match(
        r"^(?:search\s+for|search|look\s+up|google)\s+(?:\"([^\"]+)\"|'([^']+)'|(.+))$",
        text.strip(" .!?"),
        re.IGNORECASE,
    )
    if m_search:
        query = (m_search.group(1) or m_search.group(2) or m_search.group(3) or "").strip(" .!?")
        query = re.sub(r"\s+(?:now|please)$", "", query, flags=re.IGNORECASE).strip()
        if (
            query
            and query.lower() not in ("for", "the", "a", "it", "this")
            and len(query) <= 120
            and not query.lower().startswith(("me ", "on page", "go to ", "open ", "click ", "switch to "))
        ):
            return ProposedAction(
                kind=ActionKind.TYPE,
                description=f"Search for {query!r}",
                stage="instant",
                confidence=1.0,
                text=query,
                keys=["enter"],
                target_app="__search__",  # Sentinel resolved by cascade against page search box or browser address bar
            )

    m_find = re.match(r"^find\s+(?:[\"'](.+?)[\"']|(.+))$", text.strip(" .!?"), re.IGNORECASE)
    if m_find:
        query = (m_find.group(1) or m_find.group(2) or "").strip()
        if query and len(query) <= 80 and not query.lower().startswith("me "):
            return ProposedAction(
                kind=ActionKind.PRESS,
                description=f"Find {query!r} on page",
                stage="instant",
                confidence=1.0,
                keys=["ctrl", "f"],
                text=query,
            )

    # 5. Direct key press: `press ctrl+l`, `hit enter`, `press 7`
    m_press = re.match(r"^(?:press|hit|tap)\s+(?:the\s+)?(.+?)(?:\s+key)?$", low)
    if m_press:
        combo = _parse_key_combo(m_press.group(1))
        if combo:
            return ProposedAction(
                kind=ActionKind.PRESS,
                description=f"Press {'+'.join(combo)}",
                stage="instant",
                confidence=1.0,
                keys=combo,
            )

    # 6. Direct typing: `type "hello world"` or `type hello world`
    m_type = re.match(
        r'^(?:type|write|enter text|input)\s+(?:"([^"]+)"|\'([^\']+)\'|(.+))$',
        text,
        re.IGNORECASE,
    )
    if m_type:
        payload = (m_type.group(1) or m_type.group(2) or m_type.group(3) or "").strip()
        # Don't swallow "type into the box" or "type hello into the search box" as blind typing
        if (
            payload
            and not re.match(r"^(?:into|in)\s+", payload, re.IGNORECASE)
            and not re.search(r"\s+(?:into|in)\s+(?:the\s+)?\w+", payload, re.IGNORECASE)
        ):
            return ProposedAction(
                kind=ActionKind.TYPE,
                description=f"Type {payload!r}",
                stage="instant",
                confidence=1.0,
                text=payload,
            )

    # 7. Open URL — also supports "in a new tab go to google.com" / "open google.com in a new tab"
    new_tab_url = False
    url_text = text.strip(" .,!?;:")
    m_nt_pre = re.match(r"^(?:in\s+a\s+new\s+tab|open\s+a\s+new\s+tab\s+and)\s+(.+)$", url_text, re.IGNORECASE)
    if m_nt_pre:
        new_tab_url = True
        url_text = m_nt_pre.group(1).strip()
    m_nt_suf = re.match(r"^(.+?)\s+in\s+a\s+new\s+tab$", url_text, re.IGNORECASE)
    if m_nt_suf:
        new_tab_url = True
        url_text = m_nt_suf.group(1).strip()

    cleaned_for_url = re.sub(r"\s+dot\s+", ".", url_text, flags=re.IGNORECASE)
    m_url = _URL_RE.match(cleaned_for_url)
    if m_url:
        url = m_url.group("url").rstrip(".,!?;:")
        if not url.lower().startswith(("http://", "https://")):
            url = "https://" + url
        browser = (m_url.group("browser") or "").strip()
        return ProposedAction(
            kind=ActionKind.OPEN_URL,
            description=(f"Open {url} in a new tab" if new_tab_url else f"Open {url}") + (f" ({browser})" if browser else ""),
            stage="instant",
            confidence=1.0,
            target_app=url,
            text=browser,
            keys=["ctrl", "t"] if new_tab_url else [],
        )

    # Also handle "go to youtube" / "open google" / "in a new tab go to google"
    m_site = re.match(r"^(?:open|go to|navigate to|visit|browse to|load|take me to)\s+(?:the\s+)?(.+)$", url_text.lower())
    if m_site:
        site_url = normalize_spoken_url(m_site.group(1))
        if site_url is not None:
            return ProposedAction(
                kind=ActionKind.OPEN_URL,
                description=f"Open {site_url} in a new tab" if new_tab_url else f"Open {site_url}",
                stage="instant",
                confidence=1.0,
                target_app=site_url,
                keys=["ctrl", "t"] if new_tab_url else [],
            )

    # 8. Open / launch / switch to app
    m_open = re.match(r"^(?:open|launch|start|run|switch to)\s+(.+)$", text.strip(), re.IGNORECASE)
    if m_open:
        app_query = m_open.group(1).strip(" .!?")
        # Guard against "open the first email" or "open settings tab"
        if len(app_query.split()) <= 4:
            entry = APP_INDEX.resolve(app_query)
            if entry is not None:
                return ProposedAction(
                    kind=ActionKind.OPEN_APP,
                    description=f"Open {entry.name}",
                    stage="instant",
                    confidence=1.0,
                    target_app=entry.name,
                    text=entry.launch,
                )

    # 9. Close window / Quit app
    if low in ("close window", "close this window", "close the window"):
        return ProposedAction(
            kind=ActionKind.CLOSE_WINDOW,
            description="Close current window",
            stage="instant",
            confidence=1.0,
            keys=["alt", "f4"],
        )
    m_quit = re.match(r"^(?:quit|exit|close)\s+(.+)$", low)
    if m_quit:
        target = m_quit.group(1).strip()
        entry = APP_INDEX.resolve(target)
        if entry is not None:
            return ProposedAction(
                kind=ActionKind.QUIT_APP,
                description=f"Quit {entry.name}",
                stage="instant",
                confidence=1.0,
                target_app=entry.name,
            )

    # 10. Skydive-style Tutor / Pointing / Highlighting without clicking
    m_point = re.match(
        r"^(?:show me|point at|point to|where is|highlight)\s+(?:the\s+)?(.+?)(?:\s+(?:button|icon|link|field|menu))?$",
        text.strip(),
        re.IGNORECASE,
    )
    if m_point:
        target = m_point.group(1).strip(" .!?\"'")
        if target and len(target) <= 60:
            return ProposedAction(
                kind=ActionKind.POINT,
                description=f"Point at {target!r}",
                stage="instant",
                confidence=0.95,
                text=target,
            )

    return None

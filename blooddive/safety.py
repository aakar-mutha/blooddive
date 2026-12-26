"""Safety engine: irreversible action detection, secret fields, consistency shuffle, and permission policy.

Modeled after Skyfall's Safety.swift, adapted for Windows 11 apps, shortcuts, UAC, and Recycle Bin.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from .types import ActionKind, AppPolicy, Config, ProposedAction, ScreenSnapshot, UIElement

# ---------------------------------------------------------------------------
# Risk Word & App Classifiers
# ---------------------------------------------------------------------------

IRREVERSIBLE_WORDS: tuple[str, ...] = (
    "delete",
    "remove",
    "erase",
    "wipe",
    "format",
    "empty recycle bin",
    "empty trash",
    "permanently",
    "destroy",
    "uninstall",
    "send",
    "submit",
    "post",
    "publish",
    "buy",
    "purchase",
    "pay",
    "checkout",
    "place order",
    "confirm order",
    "transfer",
    "wire",
    "shutdown",
    "shut down",
    "restart",
    "reboot",
    "sign out",
    "log out",
    "revoke",
    "factory reset",
    "clear all",
    "discard",
    "overwrite",
)

SECRET_FIELD_WORDS: tuple[str, ...] = (
    "password",
    "passcode",
    "pin",
    "passphrase",
    "secret",
    "api key",
    "token",
    "credit card",
    "card number",
    "cvv",
    "cvc",
    "ssn",
    "social security",
    "recovery key",
    "2fa",
    "verification code",
)

TERMINAL_APPS: set[str] = {
    "windowsterminal",
    "wt",
    "powershell",
    "pwsh",
    "cmd",
    "conhost",
    "mintty",
    "wezterm-gui",
    "alacritty",
    "kitty",
    "hyper",
    "tabby",
}

CODE_EDITOR_APPS: set[str] = {
    "code",
    "cursor",
    "windsurf",
    "devenv",
    "idea64",
    "pycharm64",
    "zed",
}

CHAT_OR_MAIL_APPS: set[str] = {
    "olk",
    "outlook",
    "hxoutlook",
    "thunderbird",
    "slack",
    "discord",
    "ms-teams",
    "teams",
    "whatsapp",
    "telegram",
    "signal",
}

HARMLESS_LABELS: set[str] = {
    "ok",
    "okay",
    "cancel",
    "done",
    "dismiss",
    "got it",
    "not now",
    "later",
    "skip",
    "back",
    "next",
    "continue",
    "search",
    "close",
}


def _contains_word(text: str, words: tuple[str, ...]) -> Optional[str]:
    low = (text or "").lower()
    for w in words:
        if " " in w:
            if w in low:
                return w
        else:
            if re.search(rf"\b{re.escape(w)}\b", low):
                return w
    return None


def is_secret_field(el: Optional[UIElement]) -> bool:
    if el is None:
        return False
    if el.is_password:
        return True
    return _contains_word(f"{el.label} {el.automation_id}", SECRET_FIELD_WORDS) is not None


def is_terminal_app(app_name: str) -> bool:
    return (app_name or "").lower().removesuffix(".exe") in TERMINAL_APPS


def is_code_editor(app_name: str) -> bool:
    return (app_name or "").lower().removesuffix(".exe") in CODE_EDITOR_APPS


def is_chat_or_mail(app_name: str) -> bool:
    return (app_name or "").lower().removesuffix(".exe") in CHAT_OR_MAIL_APPS


def risky_reason_for_text(text: str) -> Optional[str]:
    hit = _contains_word(text, IRREVERSIBLE_WORDS)
    if hit:
        return f"Irreversible action ({hit!r})"
    return None


def is_destructive_shortcut(keys: list[str], app_name: str, focused: Optional[UIElement], task: str) -> Optional[str]:
    norm = [k.lower() for k in keys]
    key_set = set(norm)
    if key_set == {"alt", "f4"}:
        return "Closes the active application window (Alt+F4)"
    if key_set == {"shift", "delete"}:
        return "Permanently deletes selected item (Shift+Delete)"
    if key_set == {"ctrl", "w"} and is_terminal_app(app_name):
        return "Closes terminal tab/session (Ctrl+W)"
    if "enter" in key_set:
        if "ctrl" in key_set and (is_chat_or_mail(app_name) or is_terminal_app(app_name)):
            return f"May send message or execute command in {app_name}"
        if is_terminal_app(app_name) and "press enter" not in task.lower():
            return f"Executes command in terminal ({app_name})"
        if is_chat_or_mail(app_name) and "press enter" not in task.lower():
            return f"May send message in {app_name}"
    return None


# ---------------------------------------------------------------------------
# Deterministic FNV-1a Shuffle (Skyfall Order-Consistency Check)
# ---------------------------------------------------------------------------

def fnv1a_seed(elements: list[UIElement]) -> int:
    h = 0xCBF29CE484222325
    mask = 0xFFFFFFFFFFFFFFFF
    for el in elements:
        for b in el.role.encode("utf-8"):
            h = ((h ^ b) * 0x100000001B3) & mask
        h = ((h ^ 0x1F) * 0x100000001B3) & mask
        for b in el.label.encode("utf-8"):
            h = ((h ^ b) * 0x100000001B3) & mask
        h = ((h ^ 0x1F) * 0x100000001B3) & mask
    return h


def deterministic_shuffle(elements: list[UIElement], seed: Optional[int] = None) -> list[UIElement]:
    """Deterministic Fisher-Yates permutation using splitmix64 for order-invariance checking."""
    n = len(elements)
    if n <= 1:
        return list(elements)
    perm = list(elements)
    state = (seed if seed is not None else fnv1a_seed(elements)) & 0xFFFFFFFFFFFFFFFF
    mask = 0xFFFFFFFFFFFFFFFF

    def next_u64() -> int:
        nonlocal state
        state = (state + 0x9E3779B97F4A7C15) & mask
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        return (z ^ (z >> 31)) & mask

    for i in range(n - 1, 0, -1):
        j = next_u64() % (i + 1)
        perm[i], perm[j] = perm[j], perm[i]
    return perm


# ---------------------------------------------------------------------------
# Policy & Safety Gate
# ---------------------------------------------------------------------------

@dataclass
class SafetyDecision:
    blocked: bool = False
    block_reason: str = ""
    needs_confirmation: bool = False
    confirmation_reason: str = ""
    needs_app_approval: bool = False
    just_show_only: bool = False


READ_ONLY_ACTIONS: set[ActionKind] = {
    ActionKind.POINT,
    ActionKind.HIGHLIGHT,
    ActionKind.ANSWER,
    ActionKind.ASK,
    ActionKind.DECLINE,
    ActionKind.STOP,
    ActionKind.DONE,
}


def evaluate_safety(
    action: ProposedAction,
    snap: ScreenSnapshot,
    task: str,
    config: Config,
    session_allowed_apps: set[str],
    is_mcp_agent: bool = False,
) -> SafetyDecision:
    """Apply all BloodDive safety rules to a proposed action before execution."""
    dec = SafetyDecision()
    app_low = (snap.app_name or "").lower().removesuffix(".exe")

    # 1. Read-only / tutor / stop actions never click or type. WAIT is just as safe but isn't in
    #    READ_ONLY_ACTIONS, whose members end the goal instead of continuing to the next step.
    if action.kind in READ_ONLY_ACTIONS or action.kind == ActionKind.WAIT:
        return dec

    # 2. Hard blocks: UAC / secure desktop / password managers
    if snap.is_uac_or_secure:
        dec.blocked = True
        dec.block_reason = "Blocked on Windows Security / UAC prompt."
        return dec

    if config.is_app_blocked(app_low):
        dec.blocked = True
        dec.block_reason = f"App {snap.app_name!r} is on the blocked list."
        return dec

    if is_mcp_agent and is_terminal_app(app_low):
        dec.blocked = True
        dec.block_reason = f"MCP agents cannot act inside terminal app {snap.app_name!r}."
        return dec

    # 3. Secret / password field guard
    if action.kind == ActionKind.TYPE and (is_secret_field(action.element) or is_secret_field(snap.focused)):
        dec.blocked = True
        dec.block_reason = "Refusing to type into a password or secret field."
        return dec

    # 4. Just Show Me policy (Skydive tutor mode)
    if config.policy == AppPolicy.JUST_SHOW_ME:
        dec.just_show_only = True
        return dec

    # 5. Irreversible / risky action confirmation (always asked!)
    reasons: list[str] = []
    if action.needs_confirmation and action.confirmation_reason:
        reasons.append(action.confirmation_reason)

    if action.kind in (ActionKind.CLICK, ActionKind.DOUBLE_CLICK, ActionKind.RIGHT_CLICK):
        label = action.element.label if action.element else ""
        if label.strip().lower() not in HARMLESS_LABELS:
            r = risky_reason_for_text(label) or risky_reason_for_text(task)
            if r:
                reasons.append(r)
        # Clicking OK/Yes/Continue on a risky dialog
        if label.strip().lower() in ("ok", "yes", "continue", "confirm", "allow") and risky_reason_for_text(snap.dialog_text):
            reasons.append("Confirms a risky dialog")

    elif action.kind == ActionKind.CLICK_POINT:
        reasons.append(action.confirmation_reason or "OCR/Vision point click requires confirmation")

    elif action.kind == ActionKind.PRESS:
        r = is_destructive_shortcut(action.keys, app_low, snap.focused, task)
        if r:
            reasons.append(r)
        if any(k in ("enter", "space") for k in action.keys) and risky_reason_for_text(snap.dialog_text):
            reasons.append("Dialog contains risky wording")

    elif action.kind == ActionKind.TYPE:
        if is_terminal_app(app_low):
            reasons.append(f"Typing into terminal ({snap.app_name})")
        r = risky_reason_for_text(task)
        if r:
            reasons.append(r)

    elif action.kind in (ActionKind.CLOSE_WINDOW, ActionKind.QUIT_APP):
        reasons.append("Closes application/window")

    elif action.kind in (ActionKind.OPEN_APP, ActionKind.OPEN_URL):
        if config.confirm_app_switches:
            reasons.append(f"Opening {action.target_app}")

    if is_mcp_agent and is_code_editor(app_low):
        reasons.append(f"MCP agent acting inside code editor ({snap.app_name})")

    if config.confirm_routine_actions and not reasons:
        reasons.append("Routine action confirmation enabled")

    if reasons:
        dec.needs_confirmation = True
        dec.confirmation_reason = "; ".join(dict.fromkeys(reasons))

    # 6. Per-app approval gate
    if config.policy == AppPolicy.ASK_PER_APP:
        target_app_key = (
            action.target_app.lower()
            if action.kind in (ActionKind.OPEN_APP, ActionKind.QUIT_APP)
            else app_low
        )
        if (
            target_app_key
            and target_app_key not in session_allowed_apps
            and not config.is_app_always_allowed(target_app_key)
        ):
            dec.needs_app_approval = True

    return dec

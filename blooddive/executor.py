"""Windows SendInput action executor with smooth glide, human-takeover detection, and Esc stop."""

from __future__ import annotations

import ctypes
import math
import os
import subprocess
import time
from ctypes import wintypes
from dataclasses import dataclass
from typing import Callable, Optional

from .apps import APP_INDEX
from .screen import is_point_covered_by_other_window
from .types import ActionKind, Config, ProposedAction, ScreenSnapshot

user32 = ctypes.windll.user32

# ---------------------------------------------------------------------------
# Win32 SendInput Structures
# ---------------------------------------------------------------------------

INPUT_MOUSE = 0
INPUT_KEYBOARD = 1

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_WHEEL = 0x0800
MOUSEEVENTF_HWHEEL = 0x1000
MOUSEEVENTF_VIRTUALDESK = 0x4000
MOUSEEVENTF_ABSOLUTE = 0x8000

KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004

WHEEL_DELTA = 120
VK_ESCAPE = 0x1B
SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", MOUSEINPUT),
        ("ki", KEYBDINPUT),
        ("hi", HARDWAREINPUT),
    ]


class INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUT_UNION)]


user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
user32.SendInput.restype = wintypes.UINT
user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
user32.GetCursorPos.restype = wintypes.BOOL
user32.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
user32.SetCursorPos.restype = wintypes.BOOL
user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
user32.GetAsyncKeyState.restype = ctypes.c_short
user32.GetSystemMetrics.argtypes = [ctypes.c_int]
user32.GetSystemMetrics.restype = ctypes.c_int
user32.SetForegroundWindow.argtypes = [wintypes.HWND]
user32.SetForegroundWindow.restype = wintypes.BOOL


# Virtual-Key codes for Windows shortcuts
VK_MAP: dict[str, int] = {
    "backspace": 0x08,
    "tab": 0x09,
    "enter": 0x0D,
    "return": 0x0D,
    "shift": 0x10,
    "ctrl": 0x11,
    "alt": 0x12,
    "pause": 0x13,
    "capslock": 0x14,
    "escape": 0x1B,
    "esc": 0x1B,
    "space": 0x20,
    "pageup": 0x21,
    "pagedown": 0x22,
    "end": 0x23,
    "home": 0x24,
    "left": 0x25,
    "up": 0x26,
    "right": 0x27,
    "down": 0x28,
    "insert": 0x2D,
    "delete": 0x2E,
    "win": 0x5B,
    "plus": 0xBB,
    "=": 0xBB,
    "minus": 0xBD,
    "-": 0xBD,
    ",": 0xBC,
    ".": 0xBE,
    "/": 0xBF,
    ";": 0xBA,
    "'": 0xDE,
    "[": 0xDB,
    "]": 0xDD,
    "\\": 0xDC,
    "`": 0xC0,
    **{f"f{i}": 0x6F + i for i in range(1, 13)},
    **{str(i): 0x30 + i for i in range(10)},
    **{chr(c): c - 32 for c in range(ord("a"), ord("z") + 1)},
}

EXTENDED_VKS: set[int] = {0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x2D, 0x2E, 0x5B}
BROWSER_APPS: set[str] = {"brave", "chrome", "msedge", "firefox", "opera", "vivaldi", "arc"}


def get_cursor_pos() -> tuple[int, int]:
    pt = wintypes.POINT()
    user32.GetCursorPos(ctypes.byref(pt))
    return (int(pt.x), int(pt.y))


def is_escape_pressed() -> bool:
    return bool(user32.GetAsyncKeyState(VK_ESCAPE) & 0x8000)


def settle_delay_ms(kind: ActionKind, element: Optional[UIElement] = None) -> int:
    """How long the UI needs to settle after `kind` before the next multi-step observation."""
    if kind in (ActionKind.OPEN_APP, ActionKind.OPEN_URL):
        return 1800
    if kind in (ActionKind.CLICK, ActionKind.DOUBLE_CLICK) and element is not None:
        if element.role in ("Hyperlink", "TabItem", "ListItem", "MenuItem"):
            return 1600
    return 700


def _send_inputs(items: list[INPUT]) -> None:
    if not items:
        return
    arr = (INPUT * len(items))(*items)
    user32.SendInput(len(items), arr, ctypes.sizeof(INPUT))


def _to_abs_coords(x: int, y: int) -> tuple[int, int]:
    vx = user32.GetSystemMetrics(SM_XVIRTUALSCREEN)
    vy = user32.GetSystemMetrics(SM_YVIRTUALSCREEN)
    vw = max(1, user32.GetSystemMetrics(SM_CXVIRTUALSCREEN))
    vh = max(1, user32.GetSystemMetrics(SM_CYVIRTUALSCREEN))
    ax = int(((x - vx) * 65535) / max(1, vw - 1))
    ay = int(((y - vy) * 65535) / max(1, vh - 1))
    return (ax, ay)


class UserTakeoverError(Exception):
    """Raised when the user physically moves the mouse or presses Escape during an action."""


@dataclass
class ExecutionResult:
    ok: bool
    message: str
    interrupted: bool = False
    undoable: bool = False


class WindowsExecutor:
    """Executes verified ProposedActions using Win32 SendInput with takeover & occlusion safety."""

    def __init__(
        self,
        config: Config,
        own_hwnds: Optional[set[int]] = None,
        on_cursor_step: Optional[Callable[[int, int, str], None]] = None,
    ) -> None:
        self.config = config
        self.own_hwnds = own_hwnds or set()
        self.on_cursor_step = on_cursor_step

    def _move_cursor(self, tx: int, ty: int, label: str = "") -> None:
        if not self.config.glide_cursor:
            user32.SetCursorPos(tx, ty)
            return
        sx, sy = get_cursor_pos()
        dist = math.hypot(tx - sx, ty - sy)
        if dist < 4:
            user32.SetCursorPos(tx, ty)
            return
        steps = max(8, min(26, int(dist / 35)))
        expected_x, expected_y = sx, sy
        for i in range(1, steps + 1):
            if is_escape_pressed():
                raise UserTakeoverError("Stopped by Escape key.")
            cur_x, cur_y = get_cursor_pos()
            if math.hypot(cur_x - expected_x, cur_y - expected_y) > 22:
                raise UserTakeoverError("Paused: you moved the mouse.")
            t = i / steps
            # Cubic ease-out
            eased = 1.0 - (1.0 - t) ** 3
            nx = int(round(sx + (tx - sx) * eased))
            ny = int(round(sy + (ty - sy) * eased))
            user32.SetCursorPos(nx, ny)
            expected_x, expected_y = nx, ny
            if self.on_cursor_step:
                try:
                    self.on_cursor_step(nx, ny, label)
                except Exception:
                    pass
            time.sleep(0.008)

    def _click_at(self, x: int, y: int, expected_hwnd: int = 0, button: str = "left", clicks: int = 1, label: str = "") -> None:
        if expected_hwnd > 1:
            if is_point_covered_by_other_window(x, y, expected_hwnd, self.own_hwnds):
                # Try bringing the target window to front once before declaring it covered
                user32.SetForegroundWindow(expected_hwnd)
                time.sleep(0.05)
            if is_point_covered_by_other_window(x, y, expected_hwnd, self.own_hwnds):
                raise RuntimeError("Target point is covered by another window; refusing blind click.")
        self._move_cursor(x, y, label=label)
        if is_escape_pressed():
            raise UserTakeoverError("Stopped by Escape key.")
        ax, ay = _to_abs_coords(x, y)
        down_flag = MOUSEEVENTF_RIGHTDOWN if button == "right" else MOUSEEVENTF_LEFTDOWN
        up_flag = MOUSEEVENTF_RIGHTUP if button == "right" else MOUSEEVENTF_LEFTUP
        for _ in range(clicks):
            _send_inputs(
                [
                    INPUT(
                        type=INPUT_MOUSE,
                        mi=MOUSEINPUT(
                            dx=ax,
                            dy=ay,
                            dwFlags=MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK | down_flag,
                        ),
                    ),
                    INPUT(
                        type=INPUT_MOUSE,
                        mi=MOUSEINPUT(
                            dx=ax,
                            dy=ay,
                            dwFlags=MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK | up_flag,
                        ),
                    ),
                ]
            )
            if clicks > 1:
                time.sleep(0.04)

    def _press_keys(self, keys: list[str]) -> None:
        vks: list[int] = []
        for k in keys:
            vk = VK_MAP.get(k.lower())
            if vk is None:
                raise ValueError(f"Unsupported key: {k!r}")
            vks.append(vk)
        inputs: list[INPUT] = []
        for vk in vks:
            flags = KEYEVENTF_EXTENDEDKEY if vk in EXTENDED_VKS else 0
            inputs.append(INPUT(type=INPUT_KEYBOARD, ki=KEYBDINPUT(wVk=vk, dwFlags=flags)))
        for vk in reversed(vks):
            flags = KEYEVENTF_KEYUP | (KEYEVENTF_EXTENDEDKEY if vk in EXTENDED_VKS else 0)
            inputs.append(INPUT(type=INPUT_KEYBOARD, ki=KEYBDINPUT(wVk=vk, dwFlags=flags)))
        _send_inputs(inputs)

    def _type_text(self, text: str) -> None:
        for ch in text:
            if is_escape_pressed():
                raise UserTakeoverError("Stopped by Escape key.")
            if ch == "\n":
                self._press_keys(["enter"])
                continue
            if ch == "\t":
                self._press_keys(["tab"])
                continue
            code = ord(ch)
            _send_inputs(
                [
                    INPUT(type=INPUT_KEYBOARD, ki=KEYBDINPUT(wVk=0, wScan=code, dwFlags=KEYEVENTF_UNICODE)),
                    INPUT(type=INPUT_KEYBOARD, ki=KEYBDINPUT(wVk=0, wScan=code, dwFlags=KEYEVENTF_UNICODE | KEYEVENTF_KEYUP)),
                ]
            )
            time.sleep(0.004)

    def _scroll(self, direction: str, amount: int) -> None:
        horiz = direction in ("left", "right")
        sign = 1 if direction in ("up", "right") else -1
        delta = ctypes.c_uint32(sign * WHEEL_DELTA * max(1, amount)).value
        flag = MOUSEEVENTF_HWHEEL if horiz else MOUSEEVENTF_WHEEL
        _send_inputs([INPUT(type=INPUT_MOUSE, mi=MOUSEINPUT(mouseData=delta, dwFlags=flag))])

    def _wait(self, seconds: int) -> None:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if is_escape_pressed():
                raise UserTakeoverError("Stopped by Escape key.")
            time.sleep(0.05)

    def execute(self, action: ProposedAction, snap: Optional[ScreenSnapshot] = None) -> ExecutionResult:
        """Execute a single approved ProposedAction on Windows."""
        hwnd = snap.hwnd if snap else 0
        try:
            if action.kind in (ActionKind.CLICK, ActionKind.CLICK_POINT, ActionKind.DOUBLE_CLICK, ActionKind.RIGHT_CLICK):
                pt = action.target_point()
                if pt is None:
                    return ExecutionResult(False, "No target coordinates to click.")
                btn = "right" if action.kind == ActionKind.RIGHT_CLICK else "left"
                clicks = 2 if action.kind == ActionKind.DOUBLE_CLICK else 1
                self._click_at(pt[0], pt[1], expected_hwnd=hwnd, button=btn, clicks=clicks, label=action.description)
                return ExecutionResult(True, f"Done: {action.description}", undoable=False)

            if action.kind in (ActionKind.PRESS, ActionKind.WINDOW_SNAP, ActionKind.CLOSE_WINDOW):
                if hwnd > 1:
                    user32.SetForegroundWindow(hwnd)
                    time.sleep(0.03)
                self._press_keys(action.keys)
                # Special case: `find "query"` presses Ctrl+F then types the query
                if action.text and action.keys == ["ctrl", "f"]:
                    time.sleep(0.12)
                    self._type_text(action.text)
                return ExecutionResult(True, f"Done: {action.description}", undoable=(action.keys != ["ctrl", "z"]))

            if action.kind == ActionKind.TYPE:
                pt = action.target_point()
                if pt is not None:
                    self._click_at(pt[0], pt[1], expected_hwnd=hwnd, label=action.description)
                    time.sleep(0.06)
                elif hwnd > 1:
                    user32.SetForegroundWindow(hwnd)
                    time.sleep(0.03)
                if action.target_app == "__replace__":
                    self._press_keys(["ctrl", "a"])
                    time.sleep(0.03)
                self._type_text(action.text)
                if action.keys:
                    time.sleep(0.04)
                    self._press_keys(action.keys)
                return ExecutionResult(True, f"Typed {action.text!r}", undoable=True)

            if action.kind == ActionKind.SCROLL:
                if snap is not None and snap.window_rect.is_valid:
                    self._move_cursor(snap.window_rect.cx, snap.window_rect.cy, label=action.description)
                self._scroll(action.direction or "down", action.amount or 4)
                return ExecutionResult(True, f"Scrolled {action.direction or 'down'}")

            if action.kind == ActionKind.OPEN_APP:
                entry = APP_INDEX.resolve(action.target_app)
                if entry is not None and APP_INDEX.launch(entry):
                    return ExecutionResult(True, f"Opened {entry.name}")
                if action.text:
                    os.startfile(action.text)  # type: ignore[attr-defined]
                    return ExecutionResult(True, f"Opened {action.target_app}")
                return ExecutionResult(False, f"Could not launch {action.target_app!r}")

            if action.kind == ActionKind.OPEN_URL:
                # If a browser window is already active (and no different browser was requested),
                # navigate right inside that active browser/profile (opening a new tab first if requested)!
                front_app = (snap.app_name or "").lower() if snap else ""
                if hwnd > 1 and front_app in BROWSER_APPS and not action.text:
                    user32.SetForegroundWindow(hwnd)
                    time.sleep(0.05)
                    if action.keys == ["ctrl", "t"]:
                        self._press_keys(["ctrl", "t"])
                        time.sleep(0.14)
                    else:
                        self._press_keys(["ctrl", "l"])
                        time.sleep(0.08)
                    self._type_text(action.target_app)
                    time.sleep(0.04)
                    # Dismiss any highlighted Chromium omnibox inline autofill suffix before pressing Enter
                    self._press_keys(["delete"])
                    time.sleep(0.02)
                    self._press_keys(["enter"])
                    return ExecutionResult(True, f"Navigated to {action.target_app} in {snap.app_name}")
                os.startfile(action.target_app)  # type: ignore[attr-defined]
                return ExecutionResult(True, f"Opened {action.target_app}")

            if action.kind == ActionKind.QUIT_APP:
                proc_name = action.target_app
                entry = APP_INDEX.resolve(proc_name)
                if entry and entry.kind == "exe":
                    subprocess.run(
                        ["taskkill", "/IM", os.path.basename(entry.launch)],
                        capture_output=True,
                        creationflags=subprocess.CREATE_NO_WINDOW,
                    )
                    return ExecutionResult(True, f"Requested {entry.name} to close")
                return ExecutionResult(False, f"Could not close {proc_name!r} safely")

            if action.kind == ActionKind.WAIT:
                secs = max(1, min(3, action.amount or 2))
                self._wait(secs)
                return ExecutionResult(True, f"Waited {secs}s")

            if action.kind in (ActionKind.POINT, ActionKind.HIGHLIGHT, ActionKind.ANSWER, ActionKind.ASK, ActionKind.DECLINE, ActionKind.STOP, ActionKind.DONE):
                return ExecutionResult(True, action.text or action.description)

            return ExecutionResult(False, f"Unhandled action kind: {action.kind}")

        except UserTakeoverError as exc:
            return ExecutionResult(False, str(exc), interrupted=True)
        except Exception as exc:
            return ExecutionResult(False, f"Action failed: {exc}")

"""In-process Windows UI Automation (COM) tree walker, window inspection, and snapshot cache.

Zero external dependencies: talks directly to `UIAutomationCore.dll` via COM vtables.
Includes proper BSTR / COM Release cleanup, DPI awareness, secure-desktop / UAC detection,
and a short TTL freshness cache per foreground window.
"""

from __future__ import annotations

import ctypes
import os
import threading
import time
import uuid
from ctypes import wintypes
from typing import Optional

from .types import Rect, ScreenSnapshot, UIElement

# ---------------------------------------------------------------------------
# Win32 / COM bindings
# ---------------------------------------------------------------------------

ole32 = ctypes.windll.ole32
oleaut32 = ctypes.windll.oleaut32
user32 = ctypes.windll.user32
kernel32 = ctypes.windll.kernel32
dwmapi = ctypes.windll.dwmapi

oleaut32.SysFreeString.argtypes = [ctypes.c_void_p]
oleaut32.SysFreeString.restype = None

kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
kernel32.OpenProcess.restype = wintypes.HANDLE
kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
kernel32.CloseHandle.restype = wintypes.BOOL
kernel32.QueryFullProcessImageNameW.argtypes = [
    wintypes.HANDLE,
    wintypes.DWORD,
    wintypes.LPWSTR,
    ctypes.POINTER(wintypes.DWORD),
]
kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL

user32.GetForegroundWindow.restype = wintypes.HWND
user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
user32.GetWindowThreadProcessId.restype = wintypes.DWORD
user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
user32.GetWindowTextLengthW.restype = ctypes.c_int
user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
user32.GetWindowTextW.restype = ctypes.c_int
user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
user32.GetWindowRect.restype = wintypes.BOOL
user32.IsWindowVisible.argtypes = [wintypes.HWND]
user32.IsWindowVisible.restype = wintypes.BOOL
user32.WindowFromPoint.argtypes = [wintypes.POINT]
user32.WindowFromPoint.restype = wintypes.HWND
user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
user32.GetAncestor.restype = wintypes.HWND
user32.GetWindow.argtypes = [wintypes.HWND, wintypes.UINT]
user32.GetWindow.restype = wintypes.HWND

PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
DWMWA_EXTENDED_FRAME_BOUNDS = 9
GA_ROOT = 2
GW_HWNDNEXT = 2

# Ensure DPI awareness so UIA bounding rectangles match SendInput physical screen coordinates
def enable_dpi_awareness() -> None:
    try:
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
        user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            try:
                user32.SetProcessDPIAware()
            except Exception:
                pass


# UIA ControlType IDs -> human-friendly role names
CONTROL_TYPES: dict[int, str] = {
    50000: "Button",
    50001: "Calendar",
    50002: "CheckBox",
    50003: "ComboBox",
    50004: "Edit",
    50005: "Hyperlink",
    50006: "Image",
    50007: "ListItem",
    50008: "List",
    50009: "Menu",
    50010: "MenuBar",
    50011: "MenuItem",
    50012: "ProgressBar",
    50013: "RadioButton",
    50014: "ScrollBar",
    50015: "Slider",
    50016: "Spinner",
    50017: "StatusBar",
    50018: "Tab",
    50019: "TabItem",
    50020: "Text",
    50021: "ToolBar",
    50022: "ToolTip",
    50023: "Tree",
    50024: "TreeItem",
    50025: "Custom",
    50026: "Group",
    50027: "Thumb",
    50028: "DataGrid",
    50029: "DataItem",
    50030: "Document",
    50031: "SplitButton",
    50032: "Window",
    50033: "Pane",
    50034: "Header",
    50035: "HeaderItem",
    50036: "Table",
    50037: "TitleBar",
    50038: "Separator",
    50039: "SemanticZoom",
    50040: "AppBar",
}

INTERACTIVE_ROLES: set[str] = {
    "Button",
    "CheckBox",
    "ComboBox",
    "Edit",
    "Hyperlink",
    "ListItem",
    "MenuItem",
    "RadioButton",
    "Slider",
    "Spinner",
    "SplitButton",
    "TabItem",
    "TreeItem",
    "DataItem",
    "Document",
}

TEXT_ROLES: set[str] = {"Text", "Document", "Edit", "TitleBar", "HeaderItem", "StatusBar"}

SECURE_PROCESSES: set[str] = {
    "consent",
    "credentialuibroker",
    "logonui",
    "lockapp",
    "winlogon",
    "sechealthui",
}


class GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", wintypes.DWORD),
        ("Data2", wintypes.WORD),
        ("Data3", wintypes.WORD),
        ("Data4", ctypes.c_ubyte * 8),
    ]

    def __init__(self, s: str) -> None:
        u = uuid.UUID(s)
        super().__init__(
            u.time_low,
            u.time_mid,
            u.time_hi_version,
            (ctypes.c_ubyte * 8)(*u.bytes[8:]),
        )


CLSID_CUIAutomation = GUID("{FF48DBA4-60EF-4201-AA87-54103EEF594E}")
IID_IUIAutomation = GUID("{30CBE57D-D9D0-452A-AB13-7AC5AC4825EE}")

# UIA Property IDs for GetCurrentPropertyValue
UIA_ValueValuePropertyId = 30045
UIA_ToggleToggleStatePropertyId = 30086


class VARIANT(ctypes.Structure):
    _fields_ = [
        ("vt", wintypes.WORD),
        ("wReserved1", wintypes.WORD),
        ("wReserved2", wintypes.WORD),
        ("wReserved3", wintypes.WORD),
        ("data", ctypes.c_uint64 * 2),
    ]


oleaut32.VariantClear.argtypes = [ctypes.POINTER(VARIANT)]
oleaut32.VariantClear.restype = ctypes.c_long


def _com_call(ptr: ctypes.c_void_p, vtbl_idx: int, restype, *argtypes_and_vals):
    argtypes = [ctypes.c_void_p] + [a[0] for a in argtypes_and_vals]
    vals = [ptr] + [a[1] for a in argtypes_and_vals]
    vtbl = ctypes.cast(ptr, ctypes.POINTER(ctypes.c_void_p))[0]
    fn_addr = ctypes.cast(vtbl, ctypes.POINTER(ctypes.c_void_p))[vtbl_idx]
    fn = ctypes.WINFUNCTYPE(restype, *argtypes)(fn_addr)
    return fn(*vals)


def _com_release(ptr: Optional[ctypes.c_void_p]) -> None:
    if ptr and ptr.value:
        try:
            _com_call(ptr, 2, ctypes.c_ulong)
        except Exception:
            pass


def _read_bstr(ptr: ctypes.c_void_p, vtbl_idx: int) -> str:
    bstr = ctypes.c_void_p()
    hr = _com_call(ptr, vtbl_idx, ctypes.c_long, (ctypes.POINTER(ctypes.c_void_p), ctypes.byref(bstr)))
    if hr != 0 or not bstr.value:
        return ""
    try:
        return ctypes.wstring_at(bstr.value)
    finally:
        oleaut32.SysFreeString(bstr)


def _read_value_str(ptr: ctypes.c_void_p) -> str:
    var = VARIANT()
    hr = _com_call(
        ptr,
        10,  # GetCurrentPropertyValue
        ctypes.c_long,
        (ctypes.c_int, UIA_ValueValuePropertyId),
        (ctypes.POINTER(VARIANT), ctypes.byref(var)),
    )
    if hr != 0:
        return ""
    try:
        if var.vt == 8 and var.data[0]:  # VT_BSTR
            return ctypes.wstring_at(var.data[0])[:120]
    finally:
        oleaut32.VariantClear(ctypes.byref(var))
    return ""


def _read_toggle_state(ptr: ctypes.c_void_p) -> str:
    var = VARIANT()
    hr = _com_call(
        ptr,
        10,
        ctypes.c_long,
        (ctypes.c_int, UIA_ToggleToggleStatePropertyId),
        (ctypes.POINTER(VARIANT), ctypes.byref(var)),
    )
    if hr != 0:
        return ""
    try:
        if var.vt in (3, 2, 19):  # VT_I4 / VT_I2 / VT_UI4
            val = ctypes.c_int32(var.data[0] & 0xFFFFFFFF).value
            return {0: "off", 1: "on"}.get(val, "")
    finally:
        oleaut32.VariantClear(ctypes.byref(var))
    return ""


def get_process_name(pid: int) -> str:
    if pid <= 0:
        return ""
    h = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not h:
        return ""
    try:
        buf = ctypes.create_unicode_buffer(512)
        size = wintypes.DWORD(512)
        if kernel32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size)):
            path = buf.value
            base = path.rsplit("\\", 1)[-1]
            return base[:-4] if base.lower().endswith(".exe") else base
    finally:
        kernel32.CloseHandle(h)
    return ""


def get_window_title(hwnd: int) -> str:
    if not hwnd:
        return ""
    length = user32.GetWindowTextLengthW(hwnd)
    if length <= 0:
        return ""
    buf = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, buf, length + 1)
    return buf.value


def get_window_rect(hwnd: int) -> Rect:
    r = wintypes.RECT()
    hr = dwmapi.DwmGetWindowAttribute(
        wintypes.HWND(hwnd),
        wintypes.DWORD(DWMWA_EXTENDED_FRAME_BOUNDS),
        ctypes.byref(r),
        ctypes.sizeof(r),
    )
    if hr != 0:
        user32.GetWindowRect(hwnd, ctypes.byref(r))
    return Rect(x=r.left, y=r.top, width=max(0, r.right - r.left), height=max(0, r.bottom - r.top))


def get_foreground_info(
    exclude_hwnds: Optional[set[int]] = None,
    exclude_own_pid: bool = True,
) -> tuple[int, str, str, int, Rect]:
    own_pid = os.getpid() if exclude_own_pid else -1

    def _is_excluded(h: int) -> bool:
        if not h:
            return True
        if exclude_hwnds and h in exclude_hwnds:
            return True
        if own_pid > 0:
            p = wintypes.DWORD(0)
            user32.GetWindowThreadProcessId(h, ctypes.byref(p))
            if int(p.value) == own_pid:
                return True
        return False

    hwnd = int(user32.GetForegroundWindow() or 0)
    if _is_excluded(hwnd):
        # Walk Z-order to find the topmost visible non-bloodDive app window behind us
        cur = int(user32.GetWindow(hwnd, GW_HWNDNEXT) or 0) if hwnd else 0
        picked = 0
        hops = 0
        while cur and hops < 128:
            hops += 1
            if not _is_excluded(cur) and user32.IsWindowVisible(cur):
                t = get_window_title(cur)
                r = get_window_rect(cur)
                if t.strip() and r.width >= 80 and r.height >= 80:
                    picked = cur
                    break
            cur = int(user32.GetWindow(cur, GW_HWNDNEXT) or 0)
        hwnd = picked
    if not hwnd:
        return (0, "", "", 0, Rect(0, 0, 0, 0))
    pid = wintypes.DWORD(0)
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    title = get_window_title(hwnd)
    app = get_process_name(pid.value)
    rect = get_window_rect(hwnd)
    return (hwnd, title, app, int(pid.value), rect)


def is_point_covered_by_other_window(x: int, y: int, expected_hwnd: int, own_hwnds: set[int] | None = None) -> bool:
    """Return True if another application's window sits on top of (x, y)."""
    pt = wintypes.POINT(x, y)
    hit = int(user32.WindowFromPoint(pt) or 0)
    if not hit:
        return False
    root = int(user32.GetAncestor(hit, GA_ROOT) or hit)
    if root == expected_hwnd:
        return False
    if own_hwnds and (root in own_hwnds or hit in own_hwnds):
        return False
    # Never treat bloodDive's own process windows (bar, card, overlay) as an occluding third-party app
    pid = wintypes.DWORD(0)
    user32.GetWindowThreadProcessId(root, ctypes.byref(pid))
    if int(pid.value) == os.getpid():
        return False
    return True


def list_visible_windows() -> list[dict[str, object]]:
    """Enumerate top-level visible windows with non-empty titles."""
    results: list[dict[str, object]] = []
    EnumWindowsProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _cb(hwnd, _lparam):
        if not user32.IsWindowVisible(hwnd):
            return True
        title = get_window_title(hwnd)
        if not title.strip():
            return True
        rect = get_window_rect(hwnd)
        if rect.width < 40 or rect.height < 40:
            return True
        pid = wintypes.DWORD(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        app = get_process_name(pid.value)
        results.append(
            {
                "hwnd": int(hwnd),
                "title": title,
                "app": app,
                "pid": int(pid.value),
                "rect": {"x": rect.x, "y": rect.y, "width": rect.width, "height": rect.height},
            }
        )
        return True

    user32.EnumWindows(EnumWindowsProc(_cb), 0)
    return results


# ---------------------------------------------------------------------------
# UI Automation Walker
# ---------------------------------------------------------------------------

class UIAWalker:
    """Thread-safe in-process COM UI Automation tree walker with TTL caching.

    Uses thread-local COM state (`threading.local`) so every worker thread properly calls
    `CoInitializeEx` and owns its own valid `IUIAutomation` + `IUIAutomationTreeWalker`.
    """

    def __init__(self, cache_ttl_s: float = 0.75) -> None:
        enable_dpi_awareness()
        self._tls = threading.local()
        self._cache_ttl_s = cache_ttl_s
        self._cache: Optional[ScreenSnapshot] = None

    def _get_com(self) -> tuple[Optional[ctypes.c_void_p], Optional[ctypes.c_void_p]]:
        uia = getattr(self._tls, "uia", None)
        walker = getattr(self._tls, "walker", None)
        if uia and walker:
            return (uia, walker)
        if not getattr(self._tls, "com_init", False):
            # COINIT_MULTITHREADED (0) works cleanly on worker threads; fallback to STA (2) if thread is already STA
            hr_init = ole32.CoInitializeEx(None, 0)
            if hr_init not in (0, 1):
                ole32.CoInitializeEx(None, 2)
            self._tls.com_init = True
        uia = ctypes.c_void_p()
        hr = ole32.CoCreateInstance(
            ctypes.byref(CLSID_CUIAutomation),
            None,
            1,  # CLSCTX_INPROC_SERVER
            ctypes.byref(IID_IUIAutomation),
            ctypes.byref(uia),
        )
        if hr != 0 or not uia.value:
            return (None, None)
        walker = ctypes.c_void_p()
        hr = _com_call(
            uia,
            14,  # get_ControlViewWalker
            ctypes.c_long,
            (ctypes.POINTER(ctypes.c_void_p), ctypes.byref(walker)),
        )
        if hr != 0 or not walker.value:
            _com_release(uia)
            return (None, None)
        self._tls.uia = uia
        self._tls.walker = walker
        return (uia, walker)

    def invalidate_cache(self) -> None:
        self._cache = None

    def element_at_point(self, x: int, y: int) -> Optional[UIElement]:
        """Inspect the single UIA control directly under screen point (x, y)."""
        uia, _ = self._get_com()
        if not uia:
            return None
        pt = wintypes.POINT(x, y)
        el = ctypes.c_void_p()
        hr = _com_call(
            uia,
            7,  # ElementFromPoint
            ctypes.c_long,
            (wintypes.POINT, pt),
            (ctypes.POINTER(ctypes.c_void_p), ctypes.byref(el)),
        )
        if hr != 0 or not el.value:
            return None
        try:
            return self._extract_element(el, "e0", 0, "")
        finally:
            _com_release(el)

    def snapshot(
        self,
        hwnd: Optional[int] = None,
        max_elements: int = 240,
        max_depth: int = 32,
        max_time_ms: float = 1500.0,
        use_cache: bool = True,
        exclude_hwnds: Optional[set[int]] = None,
    ) -> ScreenSnapshot:
        """Capture the live UIA tree for `hwnd` (defaults to the foreground window)."""
        t0 = time.perf_counter()
        own_pid = os.getpid()
        if hwnd is not None and hwnd > 0:
            pid_chk = wintypes.DWORD(0)
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid_chk))
            if int(pid_chk.value) == own_pid:
                hwnd = None

        if hwnd is None or (exclude_hwnds and hwnd in exclude_hwnds):
            hwnd, title, app, pid, wrect = get_foreground_info(exclude_hwnds=exclude_hwnds, exclude_own_pid=True)
        else:
            pid_dw = wintypes.DWORD(0)
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid_dw))
            pid = int(pid_dw.value)
            title = get_window_title(hwnd)
            app = get_process_name(pid)
            wrect = get_window_rect(hwnd)

        # Check short TTL cache for unchanged foreground window
        if (
            use_cache
            and self._cache is not None
            and self._cache.hwnd == hwnd
            and self._cache.window_title == title
            and (time.time() - self._cache.captured_at) < self._cache_ttl_s
        ):
            cached = self._cache
            cached.from_cache = True
            return cached

        is_secure = app.lower() in SECURE_PROCESSES or hwnd == 0
        snap = ScreenSnapshot(
            hwnd=hwnd,
            window_title=title,
            app_name=app,
            process_id=pid,
            window_rect=wrect,
            is_uac_or_secure=is_secure,
        )

        uia, walker = self._get_com()
        if is_secure or not hwnd or not uia or not walker:
            snap.walk_ms = (time.perf_counter() - t0) * 1000.0
            return snap

        root = ctypes.c_void_p()
        hr = _com_call(
            uia,
            6,  # ElementFromHandle
            ctypes.c_long,
            (wintypes.HWND, hwnd),
            (ctypes.POINTER(ctypes.c_void_p), ctypes.byref(root)),
        )
        if hr != 0 or not root.value:
            snap.walk_ms = (time.perf_counter() - t0) * 1000.0
            return snap

        deadline = t0 + (max_time_ms / 1000.0)
        elements: list[UIElement] = []
        dialog_parts: list[str] = []
        focused_el: Optional[UIElement] = None
        visited = 0
        max_visited = max_elements * 6

        # Iterative DFS stack: (com_ptr, depth, parent_label)
        stack: list[tuple[ctypes.c_void_p, int, str]] = [(root, 0, title)]

        while stack and len(elements) < max_elements and visited < max_visited:
            if (visited & 31) == 0 and time.perf_counter() > deadline:
                break
            cur_ptr, depth, parent_label = stack.pop()
            visited += 1
            next_parent_label = parent_label
            try:
                if depth > 0:
                    el = self._extract_element(cur_ptr, f"e{len(elements) + 1}", depth, parent_label)
                    if el is not None:
                        if el.label:
                            next_parent_label = el.label
                        # Keep interactive controls, meaningful text, or focused elements
                        keep = (
                            el.role in INTERACTIVE_ROLES
                            or el.has_focus
                            or (el.role in TEXT_ROLES and bool(el.label) and len(el.label) >= 2)
                        )
                        if keep and not el.is_offscreen and (el.rect.is_valid or el.has_focus):
                            el.id = f"e{len(elements) + 1}"
                            elements.append(el)
                            if el.has_focus:
                                focused_el = el
                            if el.role == "Text" and el.label and len(dialog_parts) < 6:
                                dialog_parts.append(el.label[:140])

                # Queue children in reverse order for top-to-bottom DFS
                if depth < max_depth:
                    children: list[ctypes.c_void_p] = []
                    child = ctypes.c_void_p()
                    hr_c = _com_call(
                        walker,
                        4,  # GetFirstChildElement
                        ctypes.c_long,
                        (ctypes.c_void_p, cur_ptr),
                        (ctypes.POINTER(ctypes.c_void_p), ctypes.byref(child)),
                    )
                    sib_cap = 0
                    while hr_c == 0 and child.value and sib_cap < 120:
                        children.append(child)
                        sib_cap += 1
                        nxt = ctypes.c_void_p()
                        hr_c = _com_call(
                            walker,
                            6,  # GetNextSiblingElement
                            ctypes.c_long,
                            (ctypes.c_void_p, child),
                            (ctypes.POINTER(ctypes.c_void_p), ctypes.byref(nxt)),
                        )
                        child = nxt
                    for c in reversed(children):
                        stack.append((c, depth + 1, next_parent_label))
            finally:
                _com_release(cur_ptr)

        # Clean up any unvisited stack entries so zero COM objects leak
        while stack:
            p, _, _ = stack.pop()
            _com_release(p)

        _enrich_unlabeled_buttons(elements)
        snap.elements = elements
        snap.focused = focused_el
        snap.dialog_text = " ".join(dialog_parts)
        snap.walk_ms = (time.perf_counter() - t0) * 1000.0
        snap.captured_at = time.time()
        snap.from_cache = False
        self._cache = snap
        return snap

    def _extract_element(
        self, ptr: ctypes.c_void_p, elem_id: str, depth: int, parent_label: str
    ) -> Optional[UIElement]:
        ct = ctypes.c_int(0)
        if _com_call(ptr, 21, ctypes.c_long, (ctypes.POINTER(ctypes.c_int), ctypes.byref(ct))) != 0:
            return None
        role = CONTROL_TYPES.get(ct.value, f"Control{ct.value}")

        is_offscreen = ctypes.c_int(0)
        _com_call(ptr, 38, ctypes.c_long, (ctypes.POINTER(ctypes.c_int), ctypes.byref(is_offscreen)))

        r = wintypes.RECT()
        _com_call(ptr, 43, ctypes.c_long, (ctypes.POINTER(wintypes.RECT), ctypes.byref(r)))
        rect = Rect(x=r.left, y=r.top, width=max(0, r.right - r.left), height=max(0, r.bottom - r.top))

        label = _read_bstr(ptr, 23).strip()
        if not label and role not in INTERACTIVE_ROLES:
            return None

        is_enabled = ctypes.c_int(1)
        _com_call(ptr, 28, ctypes.c_long, (ctypes.POINTER(ctypes.c_int), ctypes.byref(is_enabled)))

        has_focus = ctypes.c_int(0)
        _com_call(ptr, 26, ctypes.c_long, (ctypes.POINTER(ctypes.c_int), ctypes.byref(has_focus)))

        is_pwd = ctypes.c_int(0)
        _com_call(ptr, 35, ctypes.c_long, (ctypes.POINTER(ctypes.c_int), ctypes.byref(is_pwd)))

        auto_id = _read_bstr(ptr, 29).strip()
        cls_name = _read_bstr(ptr, 30).strip()

        value = ""
        if not is_pwd.value:
            if role in ("Edit", "ComboBox", "Document"):
                value = _read_value_str(ptr)
            elif role in ("CheckBox", "RadioButton", "Button"):
                value = _read_toggle_state(ptr)

        if not label and auto_id:
            label = auto_id

        return UIElement(
            id=elem_id,
            role=role,
            label=label[:160],
            rect=rect,
            value=value,
            automation_id=auto_id[:80],
            class_name=cls_name[:80],
            is_enabled=bool(is_enabled.value),
            is_offscreen=bool(is_offscreen.value),
            has_focus=bool(has_focus.value),
            is_password=bool(is_pwd.value),
            depth=depth,
            control_type_id=ct.value,
            parent_label=parent_label[:80],
        )

    def close(self) -> None:
        _com_release(getattr(self._tls, "walker", None))
        _com_release(getattr(self._tls, "uia", None))
        self._tls.walker = None
        self._tls.uia = None


def _enrich_unlabeled_buttons(elements: list[UIElement]) -> None:
    """Attach sibling/adjacent card labels to unlabeled Buttons (e.g. Chrome/Brave profile cards).

    In Chromium's profile picker and many Electron card grids, the clickable card Button has an
    empty Name while its immediately adjacent Edit.value or Text.label holds the visible title.
    """
    n = len(elements)
    for i, el in enumerate(elements):
        if el.role not in ("Button", "ListItem", "Hyperlink") or el.label.strip():
            continue
        if not el.rect.is_valid:
            continue
        best_label = ""
        best_dist = 1e9
        for j in range(max(0, i - 2), min(n, i + 4)):
            if j == i:
                continue
            nb = elements[j]
            cand = ""
            if nb.role == "Edit" and nb.value.strip() and not nb.is_password:
                cand = nb.value.strip()
            elif nb.role == "Text" and nb.label.strip():
                cand = nb.label.strip()
            if not cand or len(cand) > 64:
                continue
            dx = abs(nb.rect.cx - el.rect.cx)
            dy = abs(nb.rect.cy - el.rect.cy)
            if dx <= max(el.rect.width, 120) * 0.65 and dy <= max(el.rect.height, 90) * 1.15:
                dist = dx + dy
                if dist < best_dist:
                    best_dist = dist
                    best_label = cand
        if best_label:
            el.label = best_label


def parse_tree_fixture(text: str, app_name: str = "FixtureApp", window_title: str = "Fixture Window") -> ScreenSnapshot:
    """Parse a lightweight text fixture tree (for unit tests & offline benchmarks).

    Format per line:
      Button "Archive" (120, 48, 80, 28)
      Edit "Search mail" (300, 48, 220, 28) [focused]
    """
    import re

    elements: list[UIElement] = []
    focused: Optional[UIElement] = None
    pat = re.compile(
        r'^\s*(?:\[(?P<id>e\d+)\]\s*)?(?P<role>\w+)\s+"(?P<label>[^"]*)"\s*'
        r'\(\s*(?P<x>-?\d+)\s*,\s*(?P<y>-?\d+)\s*,\s*(?P<w>\d+)\s*,\s*(?P<h>\d+)\s*\)'
        r'(?P<flags>.*)$'
    )
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = pat.match(line)
        if not m:
            continue
        flags = m.group("flags") or ""
        el = UIElement(
            id=m.group("id") or f"e{len(elements) + 1}",
            role=m.group("role"),
            label=m.group("label"),
            rect=Rect(int(m.group("x")), int(m.group("y")), int(m.group("w")), int(m.group("h"))),
            has_focus="[focused]" in flags.lower(),
            is_password="[secret]" in flags.lower() or "[password]" in flags.lower(),
            value="on" if "[on]" in flags.lower() else ("off" if "[off]" in flags.lower() else ""),
        )
        elements.append(el)
        if el.has_focus:
            focused = el
    return ScreenSnapshot(
        hwnd=1,
        window_title=window_title,
        app_name=app_name,
        process_id=1,
        window_rect=Rect(0, 0, 1440, 900),
        elements=elements,
        focused=focused,
    )

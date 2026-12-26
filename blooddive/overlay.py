"""Transparent click-through on-screen overlay (Skydive / Skyfall tutor highlights & action tags).

Uses Win32 `WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOPMOST` plus
`SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)` so bloodDive never steals focus, never blocks
mouse clicks, and never appears inside its own screenshots or OCR captures.
"""

from __future__ import annotations

import ctypes
import tkinter as tk
from ctypes import wintypes
from typing import Optional

from .types import Rect

user32 = ctypes.windll.user32

GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOPMOST = 0x00000008
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000
WDA_EXCLUDEFROMCAPTURE = 0x00000011
LWA_COLORKEY = 0x00000001
GA_ROOT = 2

CHROMA_KEY = "#010203"
CHROMA_COLORREF = 0x00030201  # BGR for #010203


def _root_hwnd(hwnd: int) -> int:
    if not hwnd:
        return 0
    try:
        anc = int(user32.GetAncestor(wintypes.HWND(hwnd), GA_ROOT) or 0)
        return anc or hwnd
    except Exception:
        return hwnd


def apply_window_exstyles(
    hwnd: int,
    click_through: bool = False,
    no_activate: bool = True,
    exclude_capture: bool = True,
    chroma_transparent: bool = False,
) -> None:
    """Configure Win32 extended styles and capture-exclusion affinity on a Tkinter top-level HWND."""
    top = _root_hwnd(hwnd)
    if not top:
        return
    try:
        style = user32.GetWindowLongW(top, GWL_EXSTYLE)
        style |= WS_EX_TOPMOST | WS_EX_TOOLWINDOW
        if no_activate:
            style |= WS_EX_NOACTIVATE
        if click_through:
            style |= WS_EX_LAYERED | WS_EX_TRANSPARENT
        user32.SetWindowLongW(top, GWL_EXSTYLE, style)
        if chroma_transparent:
            user32.SetLayeredWindowAttributes(wintypes.HWND(top), wintypes.DWORD(CHROMA_COLORREF), 0, LWA_COLORKEY)
    except Exception:
        pass
    if exclude_capture:
        try:
            user32.SetWindowDisplayAffinity(wintypes.HWND(top), wintypes.DWORD(WDA_EXCLUDEFROMCAPTURE))
        except Exception:
            pass


class ScreenOverlay:
    """Full-screen transparent click-through canvas for Skydive-style annotations & target rings."""

    def __init__(self, root: tk.Tk, accent_color: str = "#E11D48") -> None:
        self.root = root
        self.accent_color = accent_color
        self.win = tk.Toplevel(root)
        self.win.overrideredirect(True)
        self.win.attributes("-topmost", True)
        self.win.attributes("-transparentcolor", CHROMA_KEY)
        self.win.configure(bg=CHROMA_KEY)

        sw = root.winfo_screenwidth()
        sh = root.winfo_screenheight()
        self.win.geometry(f"{sw}x{sh}+0+0")

        self.canvas = tk.Canvas(self.win, bg=CHROMA_KEY, highlightthickness=0, width=sw, height=sh)
        self.canvas.pack(fill="both", expand=True)
        self.win.update_idletasks()

        self.hwnd = _root_hwnd(int(self.win.winfo_id()))
        apply_window_exstyles(self.hwnd, click_through=True, no_activate=True, exclude_capture=True, chroma_transparent=True)
        self._clear_job: Optional[str] = None
        self.win.withdraw()

    def show_target(
        self,
        rect: Optional[Rect] = None,
        point: Optional[tuple[int, int]] = None,
        label: str = "",
        color: Optional[str] = None,
        duration_ms: int = 3500,
    ) -> None:
        """Draw a glowing highlight box, target ring, and floating Skydive callout pill."""
        c = color or self.accent_color
        self.canvas.delete("all")
        if self._clear_job is not None:
            try:
                self.root.after_cancel(self._clear_job)
            except Exception:
                pass
            self._clear_job = None

        anchor_x, anchor_y = 0, 0
        if rect is not None and rect.is_valid:
            pad = 4
            # Outer halo + crisp inner border
            self.canvas.create_rectangle(
                rect.x - pad - 2, rect.y - pad - 2,
                rect.right + pad + 2, rect.bottom + pad + 2,
                outline="#FDA4AF", width=2,
            )
            self.canvas.create_rectangle(
                rect.x - pad, rect.y - pad,
                rect.right + pad, rect.bottom + pad,
                outline=c, width=3,
            )
            anchor_x, anchor_y = rect.x, rect.y - 34
            if anchor_y < 12:
                anchor_y = rect.bottom + 10

        if point is not None:
            px, py = point
            r = 14
            self.canvas.create_oval(px - r - 4, py - r - 4, px + r + 4, py + r + 4, outline="#FDA4AF", width=2)
            self.canvas.create_oval(px - r, py - r, px + r, py + r, outline=c, width=3)
            self.canvas.create_oval(px - 3, py - 3, px + 3, py + 3, fill=c, outline=c)
            if rect is None or not rect.is_valid:
                anchor_x, anchor_y = px + 20, max(12, py - 24)

        if label:
            pill_text = f"  {label[:52]}  "
            tid = self.canvas.create_text(
                anchor_x + 8, anchor_y + 13,
                text=pill_text, anchor="w",
                fill="#FFFFFF", font=("Segoe UI Semibold", 10),
            )
            bbox = self.canvas.bbox(tid)
            if bbox:
                bg = self.canvas.create_rectangle(
                    bbox[0] - 6, bbox[1] - 4, bbox[2] + 6, bbox[3] + 4,
                    fill="#111827", outline=c, width=2,
                )
                self.canvas.tag_raise(tid, bg)

        self.win.deiconify()
        apply_window_exstyles(self.hwnd, click_through=True, no_activate=True, exclude_capture=True, chroma_transparent=True)
        if duration_ms > 0:
            self._clear_job = self.root.after(duration_ms, self.clear)

    def clear(self) -> None:
        self.canvas.delete("all")
        self.win.withdraw()
        self._clear_job = None

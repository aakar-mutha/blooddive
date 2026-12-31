"""bloodDive floating desktop app (Skydive / Skyfall inspired non-activating bar + action card).

Design highlights:
- Bottom-center floating dark-glass command pill above the Windows taskbar; drag anywhere to move,
  double-click the `bloodDive` wordmark to snap back.
- Action card appears right above the pill with live step status, latency badge, Allow Once /
  Always Allow / Just Show Me / Confirm / Undo / Stop controls.
- Full-screen transparent click-through overlay highlights targets and displays Skydive-style
  on-screen callouts (excluded from screenshots via `WDA_EXCLUDEFROMCAPTURE`).
- Global `Ctrl+Space` hotkey summons input from any Windows app; `Esc` stops any active task.
- Built-in Hexagon HMX NPU voice toggle powered by `blood-npu/parakeet/parakeet.exe --serve`.
"""

from __future__ import annotations

import ctypes
import queue
import threading
import time
import tkinter as tk
from ctypes import wintypes
from typing import Optional

from .capture import capture_rect_rgb_scaled
from .cascade import DecisionCascade, screen_signature
from .executor import WindowsExecutor, is_escape_pressed, settle_delay_ms
from .grammar import check_session_control, is_ignorable_voice_fragment
from .memory import MemoryStore
from .models import create_backend, create_escalation_backend
from .overlay import ScreenOverlay, apply_window_exstyles
from .safety import SafetyDecision, evaluate_safety
from .screen import SECURE_PROCESSES, UIAWalker, enable_dpi_awareness, get_foreground_info
from .screen_stream import ScreenStreamWatcher
from .types import (
    ActionKind,
    AppPolicy,
    AuditLogger,
    Config,
    ProposedAction,
    ScreenSnapshot,
    StepRecord,
)
from .voice import ParakeetSTT, VoiceListener

user32 = ctypes.windll.user32
MOD_CONTROL = 0x0002
MOD_NOREPEAT = 0x4000
VK_SPACE = 0x20
WM_HOTKEY = 0x0312
HOTKEY_SUMMON_ID = 0xBD01

# Dark obsidian + crimson bloodDive palette
BG_BAR = "#0F1117"
BG_CARD = "#141821"
BG_INPUT = "#1B2130"
BG_CHIP = "#1F2636"
BORDER_SUBTLE = "#2B3447"
ACCENT = "#E11D48"
ACCENT_HOVER = "#F43F5E"
AMBER = "#F59E0B"
EMERALD = "#10B981"
TEXT_PRIMARY = "#F8FAFC"
TEXT_MUTED = "#94A3B8"


class GlobalHotkeyThread(threading.Thread):
    """Registers global `Ctrl+Space` via Win32 RegisterHotKey and notifies the UI queue."""

    def __init__(self, on_summon) -> None:
        super().__init__(daemon=True)
        self._on_summon = on_summon
        self._stop = threading.Event()
        self._tid: Optional[int] = None

    def run(self) -> None:
        self._tid = ctypes.windll.kernel32.GetCurrentThreadId()
        ok = user32.RegisterHotKey(None, HOTKEY_SUMMON_ID, MOD_CONTROL | MOD_NOREPEAT, VK_SPACE)
        if not ok:
            return
        msg = wintypes.MSG()
        try:
            while not self._stop.is_set():
                if user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 1):
                    if msg.message == WM_HOTKEY and msg.wParam == HOTKEY_SUMMON_ID:
                        self._on_summon()
                else:
                    time.sleep(0.03)
        finally:
            user32.UnregisterHotKey(None, HOTKEY_SUMMON_ID)

    def stop(self) -> None:
        self._stop.set()


class BloodDiveApp:
    """Interactive Windows desktop overlay app for bloodDive."""

    BAR_WIDTH = 660
    BAR_HEIGHT = 54
    CARD_WIDTH = 660

    def __init__(self, config: Config, preload_model: bool = True) -> None:
        enable_dpi_awareness()
        self.config = config
        self.audit = AuditLogger(config)
        self.memory = MemoryStore(config=config)
        self.walker = UIAWalker(cache_ttl_s=2.5)
        self.session_allowed_apps: set[str] = set()
        self._ui_queue: queue.Queue = queue.Queue()
        self._own_hwnds: set[int] = set()
        self._target_hwnd: int = 0
        self._target_app: str = ""
        self._target_title: str = ""
        self._pending: Optional[tuple[str, ProposedAction, ScreenSnapshot, SafetyDecision]] = None
        self._cancel_evt = threading.Event()
        # Active goal. `_session` changes on every start/stop so late worker results and timers are dropped.
        self._session = 0
        self._goal: str = ""
        self._step_history: list[StepRecord] = []
        self._step_num = 1
        self._executing = False
        self._last_undoable = False
        self._mic_active = False

        # Local NPU inference backend (lazy-warmed on background thread)
        self.backend = None
        self.escalator = None
        self.screen_stream: Optional[ScreenStreamWatcher] = None
        self._delta_lock = threading.Lock()
        self._delta_inflight = threading.Lock()
        self._delta_pause_count = 0
        self._last_delta_key: tuple[int, str] = (0, "")
        self._last_delta_at: float = 0.0
        self.cascade = DecisionCascade(config, model=None, memory=self.memory)
        self.executor = WindowsExecutor(config, own_hwnds=self._own_hwnds)
        self.stt = ParakeetSTT(config)
        self.voice: Optional[VoiceListener] = None

        # --- Build Tk Root (Floating Command Bar) ---
        self.root = tk.Tk()
        self.root.title("bloodDive")
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.configure(bg=BORDER_SUBTLE)

        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        self._default_x = max(20, (sw - self.BAR_WIDTH) // 2)
        self._default_y = max(40, sh - self.BAR_HEIGHT - 64)
        self.root.geometry(f"{self.BAR_WIDTH}x{self.BAR_HEIGHT}+{self._default_x}+{self._default_y}")

        self._build_bar()
        self._build_card()
        self.overlay = ScreenOverlay(self.root, accent_color=config.accent_color or ACCENT)

        self.root.update_idletasks()
        self.bar_hwnd = int(self.root.winfo_id())
        self.card_hwnd = int(self.card.winfo_id())
        self._own_hwnds.update({self.bar_hwnd, self.card_hwnd, self.overlay.hwnd})
        for w in (self.root, self.card, self.overlay.win):
            try:
                fh = int(w.wm_frame(), 16)
                if fh:
                    self._own_hwnds.add(fh)
            except Exception:
                pass
            try:
                anc = int(user32.GetAncestor(wintypes.HWND(int(w.winfo_id())), 2) or 0)
                if anc:
                    self._own_hwnds.add(anc)
            except Exception:
                pass
        apply_window_exstyles(self.bar_hwnd, click_through=False, no_activate=False, exclude_capture=True)
        apply_window_exstyles(self.card_hwnd, click_through=False, no_activate=True, exclude_capture=True)

        self.root.bind("<Escape>", lambda _e: self.stop_current())
        self._hotkeys = GlobalHotkeyThread(on_summon=lambda: self._ui_queue.put(("summon", None)))
        self._hotkeys.start()

        if preload_model:
            threading.Thread(target=self._warmup_models, daemon=True).start()

        self.root.after(120, self._poll_ui_queue)
        self.root.after(1000, self._poll_foreground_app)

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_bar(self) -> None:
        inner = tk.Frame(self.root, bg=BG_BAR, padx=10, pady=8)
        inner.pack(fill="both", expand=True, padx=1, pady=1)

        # Orb status indicator
        self.orb_canvas = tk.Canvas(inner, width=18, height=18, bg=BG_BAR, highlightthickness=0)
        self.orb_id = self.orb_canvas.create_oval(3, 3, 15, 15, fill=ACCENT, outline="#FDA4AF", width=1)
        self.orb_canvas.pack(side="left", padx=(0, 6))

        # Draggable wordmark (double-click snaps back to default position)
        self.brand_lbl = tk.Label(
            inner, text="bloodDive", fg=TEXT_PRIMARY, bg=BG_BAR,
            font=("Segoe UI Semibold", 10), cursor="fleur",
        )
        self.brand_lbl.pack(side="left", padx=(0, 8))
        self.brand_lbl.bind("<ButtonPress-1>", self._start_drag)
        self.brand_lbl.bind("<B1-Motion>", self._on_drag)
        self.brand_lbl.bind("<Double-Button-1>", self._snap_home)

        # Target app chip
        self.app_chip = tk.Label(
            inner, text="Desktop", fg="#E2E8F0", bg=BG_CHIP,
            font=("Segoe UI", 8), padx=7, pady=3,
        )
        self.app_chip.pack(side="left", padx=(0, 8))

        # Command text input
        self.entry_var = tk.StringVar()
        self.entry = tk.Entry(
            inner, textvariable=self.entry_var,
            bg=BG_INPUT, fg=TEXT_PRIMARY, insertbackground=TEXT_PRIMARY,
            relief="flat", font=("Segoe UI", 10), bd=6,
        )
        self.entry.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.entry.bind("<Return>", lambda _e: self._submit_entry())
        self.entry.bind("<Escape>", lambda _e: self.stop_current())

        # Mic toggle button (Parakeet Hexagon NPU)
        self.mic_btn = tk.Button(
            inner, text="Mic", command=self._toggle_mic,
            bg=BG_CHIP, fg=TEXT_MUTED, activebackground=ACCENT, activeforeground=TEXT_PRIMARY,
            relief="flat", font=("Segoe UI Semibold", 8), padx=8, pady=4, cursor="hand2",
        )
        self.mic_btn.pack(side="left", padx=(0, 6))

        # Policy cycle button
        self.policy_btn = tk.Button(
            inner, text=self._policy_label(), command=self._cycle_policy,
            bg=BG_CHIP, fg=TEXT_MUTED, activebackground=BORDER_SUBTLE, activeforeground=TEXT_PRIMARY,
            relief="flat", font=("Segoe UI", 8), padx=7, pady=4, cursor="hand2",
        )
        self.policy_btn.pack(side="left", padx=(0, 6))

        # Quit button
        quit_btn = tk.Button(
            inner, text="×", command=self.quit,
            bg=BG_BAR, fg=TEXT_MUTED, activebackground=ACCENT, activeforeground=TEXT_PRIMARY,
            relief="flat", font=("Segoe UI Bold", 10), padx=5, pady=1, cursor="hand2",
        )
        quit_btn.pack(side="left")

    def _build_card(self) -> None:
        self.card = tk.Toplevel(self.root)
        self.card.overrideredirect(True)
        self.card.attributes("-topmost", True)
        self.card.configure(bg=BORDER_SUBTLE)

        body = tk.Frame(self.card, bg=BG_CARD, padx=14, pady=12)
        body.pack(fill="both", expand=True, padx=1, pady=1)

        header = tk.Frame(body, bg=BG_CARD)
        header.pack(fill="x")
        self.card_title = tk.Label(
            header, text="Ready", fg=TEXT_PRIMARY, bg=BG_CARD,
            font=("Segoe UI Semibold", 10), anchor="w",
        )
        self.card_title.pack(side="left", fill="x", expand=True)

        self.card_meta = tk.Label(
            header, text="", fg=TEXT_MUTED, bg=BG_CARD,
            font=("Consolas", 8), anchor="e",
        )
        self.card_meta.pack(side="right")

        self.card_body = tk.Label(
            body, text="", fg="#CBD5E1", bg=BG_CARD,
            font=("Segoe UI", 9), justify="left", anchor="w", wraplength=self.CARD_WIDTH - 34,
        )
        self.card_body.pack(fill="x", pady=(6, 8))

        self.btn_row = tk.Frame(body, bg=BG_CARD)
        self.btn_row.pack(fill="x")
        self.card.withdraw()

    def _position_card(self) -> None:
        self.card.update_idletasks()
        bx = self.root.winfo_x()
        by = self.root.winfo_y()
        ch = max(96, self.card.winfo_reqheight())
        cy = max(16, by - ch - 10)
        self.card.geometry(f"{self.CARD_WIDTH}x{ch}+{bx}+{cy}")

    def _start_drag(self, event) -> None:
        self._drag_ox = event.x_root - self.root.winfo_x()
        self._drag_oy = event.y_root - self.root.winfo_y()

    def _on_drag(self, event) -> None:
        nx = event.x_root - self._drag_ox
        ny = event.y_root - self._drag_oy
        self.root.geometry(f"+{nx}+{ny}")
        if self.card.state() == "normal":
            self._position_card()

    def _snap_home(self, _event=None) -> None:
        self.root.geometry(f"{self.BAR_WIDTH}x{self.BAR_HEIGHT}+{self._default_x}+{self._default_y}")
        if self.card.state() == "normal":
            self._position_card()

    def _policy_label(self) -> str:
        return {
            AppPolicy.ASK_PER_APP: "Ask / App",
            AppPolicy.JUST_SHOW_ME: "Show Only",
            AppPolicy.ALLOW_ALL: "Allow All",
        }[self.config.policy]

    def _cycle_policy(self) -> None:
        order = [AppPolicy.ASK_PER_APP, AppPolicy.JUST_SHOW_ME, AppPolicy.ALLOW_ALL]
        idx = (order.index(self.config.policy) + 1) % len(order)
        self.config.policy = order[idx]
        self.policy_btn.configure(
            text=self._policy_label(),
            fg=ACCENT if self.config.policy == AppPolicy.ALLOW_ALL else TEXT_MUTED,
        )
        self.config.save()

    def _set_orb(self, color: str) -> None:
        self.orb_canvas.itemconfig(self.orb_id, fill=color)

    # ------------------------------------------------------------------
    # Model & Voice Initialization
    # ------------------------------------------------------------------

    def _warmup_models(self) -> None:
        self._ui_queue.put(("status", ("Loading local NPU model…", self.config.model_backend)))
        try:
            backend = create_backend(self.config)
            if hasattr(backend, "warmup"):
                backend.warmup()
            self.backend = backend
            self.escalator = create_escalation_backend(self.config)
            self.cascade.model = backend
            self.cascade.escalator = self.escalator
            if (
                self.config.enable_persistent_stream
                and self.config.enable_background_stream
                and getattr(backend, "supports_streaming_ingest", False)
            ):
                self.screen_stream = ScreenStreamWatcher(
                    self.config,
                    backend,
                    exclude_hwnds=self._own_hwnds,
                    on_status=lambda s: self._ui_queue.put(("stream_status", s)),
                )
                self.screen_stream.start()
            elif self.config.enable_persistent_stream and getattr(backend, "supports_streaming_ingest", False):
                # Event/delta mode: ingest initial foreground window once; subsequent ingests fire on window/title changes.
                hwnd, title, app, _pid, rect = get_foreground_info(exclude_hwnds=self._own_hwnds)
                self._maybe_ingest_window_delta(hwnd, title, app, rect)
            self._ui_queue.put(("status", (f"Ready · {backend.name}", "Hexagon NPU warm")))
        except Exception as exc:
            self._ui_queue.put(("status", ("Instant rules only (model unavailable)", str(exc)[:70])))

    def _toggle_mic(self) -> None:
        if self._mic_active:
            if self.voice:
                self.voice.stop()
            self._mic_active = False
            self.mic_btn.configure(text="Mic", bg=BG_CHIP, fg=TEXT_MUTED)
            self._set_orb(ACCENT)
            return

        if not self.stt.is_available():
            self._show_card("Parakeet STT missing", "Check blood-npu/parakeet/parakeet.exe and model path.", meta="voice")
            return

        self.voice = VoiceListener(
            self.config,
            stt=self.stt,
            on_transcript=lambda txt, ms: self._ui_queue.put(("voice_text", (txt, ms))),
            on_level=lambda rms, speaking: self._ui_queue.put(("mic_level", (rms, speaking))),
            on_speech_start=self._on_voice_speech_start,
            on_transcribing=lambda: self._ui_queue.put(("voice_state", "Transcribing…")),
        )
        if self.voice.start():
            self._mic_active = True
            self.mic_btn.configure(text="Mic ON", bg=ACCENT, fg=TEXT_PRIMARY)
            threading.Thread(target=self.stt.warmup, daemon=True).start()
        else:
            self._show_card("No Microphone", "No Windows audio input device was detected.", meta="voice")

    # ------------------------------------------------------------------
    # Foreground App Polling & Queue Pump
    # ------------------------------------------------------------------

    def _pause_delta_stream(self) -> None:
        with self._delta_lock:
            self._delta_pause_count += 1
        if self.screen_stream is not None:
            self.screen_stream.pause()

    def _resume_delta_stream(self) -> None:
        with self._delta_lock:
            if self._delta_pause_count > 0:
                self._delta_pause_count -= 1
        if self.screen_stream is not None:
            self.screen_stream.resume()

    def _maybe_ingest_window_delta(self, hwnd: int, title: str, app: str, rect) -> None:
        """Push a single visual delta into persistent KV state when the active window/title changes."""
        if (
            not self.config.enable_persistent_stream
            or self.config.enable_background_stream
            or self.backend is None
            or not getattr(self.backend, "supports_streaming_ingest", False)
            or getattr(self.backend, "awaiting_tool_response", False)
        ):
            return
        if not hwnd or hwnd in self._own_hwnds or not rect.is_valid:
            return
        app_low = (app or "").lower()
        if app_low in SECURE_PROCESSES or self.config.is_app_blocked(app):
            return
        key = (hwnd, title)
        now = time.time()
        with self._delta_lock:
            if self._delta_pause_count > 0:
                return
            if key == self._last_delta_key:
                return
            if self._last_delta_at > 0.0 and (now - self._last_delta_at) < self.config.stream_min_ingest_s:
                return

        if not self._delta_inflight.acquire(blocking=False):
            return

        def _worker() -> None:
            try:
                cap = capture_rect_rgb_scaled(rect, max_tokens=self.config.stream_frame_tokens)
                ts = time.strftime("%H:%M:%S", time.localtime(now))
                meta = f"[Screen {ts} | App: {app or 'Desktop'} | Window: {(title or '')[:80]}]"
                res = self.backend.ingest_frame(
                    cap.rgb_bytes,
                    cap.width,
                    cap.height,
                    meta,
                    hwnd=hwnd,
                    window_title=title,
                    sha256=cap.sha256,
                    nonblocking=True,
                )
                if res is not None:
                    pos, ctx = res
                    with self._delta_lock:
                        self._last_delta_key = key
                        self._last_delta_at = time.time()
                    frames = getattr(self.backend, "ingested_frames", 0)
                    self._ui_queue.put(("stream_status", f"KV delta · {frames}f · {pos}/{ctx}"))
            except Exception:
                pass
            finally:
                self._delta_inflight.release()

        threading.Thread(target=_worker, name="blooddive-delta-ingest", daemon=True).start()

    def _poll_foreground_app(self) -> None:
        hwnd, title, app, _pid, rect = get_foreground_info(exclude_hwnds=self._own_hwnds)
        if hwnd and hwnd not in self._own_hwnds:
            self._target_hwnd = hwnd
            self._target_app = app or "Desktop"
            self._target_title = title
            chip = self._target_app if len(self._target_app) <= 18 else self._target_app[:16] + "…"
            self.app_chip.configure(text=chip)
            self._maybe_ingest_window_delta(hwnd, title, app, rect)
        self.root.after(1000, self._poll_foreground_app)

    def _poll_ui_queue(self) -> None:
        # Between steps another app has focus, so Tk never sees Esc. Skipped while executing (the executor
        # watches Esc itself, and may be pressing it) and while an approval card is already holding the loop.
        if self._goal and not self._executing and self._pending is None and is_escape_pressed():
            self.stop_current()
        while True:
            try:
                kind, payload = self._ui_queue.get_nowait()
            except queue.Empty:
                break
            if kind == "summon":
                self.root.deiconify()
                self.root.lift()
                self.entry.focus_force()
                self.entry.select_range(0, tk.END)
            elif kind == "status":
                title, meta = payload
                self.card_meta.configure(text=meta)
                if self.card.state() == "normal":
                    self.card_title.configure(text=title)
            elif kind == "stream_status":
                if self._pending is None and self.card.state() != "normal":
                    self.card_meta.configure(text=payload)
            elif kind == "mic_level":
                _rms, speaking = payload
                if self._mic_active:
                    self._set_orb("#FB7185" if speaking else EMERALD)
            elif kind == "voice_state":
                if self._mic_active:
                    self.mic_btn.configure(text=payload)
            elif kind == "voice_text":
                if self._mic_active:
                    self.mic_btn.configure(text="Mic ON")
                text, ms = payload
                if text:
                    self._handle_voice_transcript(text, ms)
            elif kind == "proposal":
                self._present_proposal(*payload)
            elif kind == "result":
                self._present_result(*payload)
        self.root.after(60, self._poll_ui_queue)

    def _handle_voice_transcript(self, text: str, stt_ms: float) -> None:
        ctrl = check_session_control(text)
        if ctrl == "stop":
            self.stop_current()
            return
        if self._pending is not None:
            if ctrl == "confirm":
                # Irreversible actions always require a hardware click (Skyfall safety rule)
                _, action, _, dec = self._pending
                if dec.needs_confirmation:
                    self._show_card(
                        "Hardware click required",
                        f"{action.description} is irreversible ({dec.confirmation_reason}). Click Confirm.",
                        meta=f"STT {stt_ms:.0f} ms",
                        buttons=self._approval_buttons(dec),
                    )
                else:
                    self._approve(always=False)
                return
            if ctrl == "deny":
                self.stop_current()
                return
        # Ignore bare fillers ("Yes.", "Okay, now open.", "Yo and") when no approval is pending
        if is_ignorable_voice_fragment(text):
            return
        self.entry_var.set(text)
        self._start_task(text)

    # ------------------------------------------------------------------
    # Request Lifecycle
    # ------------------------------------------------------------------

    def _submit_entry(self) -> None:
        text = self.entry_var.get().strip()
        if not text:
            return
        self.entry_var.set("")
        self._start_task(text)

    def _begin_session(self, goal: str) -> None:
        self._session += 1
        self._goal = goal
        self._step_history = []
        self._step_num = 1
        self._executing = False

    def _end_session(self) -> None:
        self._begin_session("")

    def _is_stale(self, session: int) -> bool:
        return session != self._session or self._cancel_evt.is_set()

    def _step_meta(self, text: str, action: Optional[ProposedAction] = None) -> str:
        """Prefix card metadata with `Step n/max` while a multi-step goal is running."""
        multi = self._step_num > 1 or (action is not None and not action.done and not action.remainder)
        return f"Step {self._step_num}/{self.config.max_steps_per_task} · {text}" if multi else text

    def _start_task(self, task: str) -> None:
        self._cancel_evt.clear()
        self._begin_session(task)
        self._pending = None
        self._plan_step()

    def _plan_step(self) -> None:
        """Observe the current foreground window and plan the next step of the active goal."""
        task = self._goal
        self.overlay.clear()
        hwnd, title, app, _pid, _rect = get_foreground_info(exclude_hwnds=self._own_hwnds)
        if hwnd and hwnd not in self._own_hwnds:
            self._target_hwnd = hwnd
            self._target_app = app or "Desktop"
            self._target_title = title
            chip = self._target_app if len(self._target_app) <= 18 else self._target_app[:16] + "…"
            self.app_chip.configure(text=chip)
        self._set_orb(AMBER)
        self._show_card(
            f"Planning: {task[:58]}",
            f"Reading {self._target_app or 'screen'} via Windows UI Automation…",
            meta=self._step_meta("working"),
            buttons=[("Stop (Esc)", self.stop_current, BG_CHIP)],
        )
        threading.Thread(
            target=self._plan_worker,
            args=(task, self._target_hwnd),
            kwargs={"step_num": self._step_num, "history": list(self._step_history), "session": self._session},
            daemon=True,
        ).start()

    def _continue_goal(self, session: int) -> None:
        if not self._is_stale(session):
            self._plan_step()

    def _continue_remainder(self, session: int, remainder: str) -> None:
        if not self._is_stale(session):
            self._start_task(remainder)

    def _on_voice_speech_start(self) -> None:
        """Skyfall Voice Head Start: pre-walk the live UIA tree WHILE the user is still speaking!"""
        self._ui_queue.put(("voice_state", "Listening…"))
        self.walker.invalidate_cache()
        def _prewalk() -> None:
            try:
                self.walker.snapshot(hwnd=self._target_hwnd or None, use_cache=False, exclude_hwnds=self._own_hwnds)
            except Exception:
                pass
        threading.Thread(target=_prewalk, daemon=True).start()

    def _plan_worker(
        self, task: str, target_hwnd: int, step_num: int, history: list[StepRecord], session: int
    ) -> None:
        self._pause_delta_stream()
        try:
            # Reuse the speculative head-start UIA snapshot if fresh (< 2.5 s) -> ~0 ms UIA latency!
            # Later steps must see the effect of the previous action, so they always re-walk.
            snap = self.walker.snapshot(hwnd=target_hwnd or None, use_cache=step_num == 1, exclude_hwnds=self._own_hwnds)
            if self._is_stale(session):
                return
            action = self.cascade.decide(
                task,
                snap,
                session_allowed_apps=self.session_allowed_apps,
                history=history,
                step_num=step_num,
                max_steps=self.config.max_steps_per_task,
            )
            if self._is_stale(session):
                return
            dec = evaluate_safety(action, snap, task, self.config, self.session_allowed_apps)
            self._ui_queue.put(("proposal", (task, action, snap, dec, session)))
        finally:
            self._resume_delta_stream()

    def _present_proposal(
        self, task: str, action: ProposedAction, snap: ScreenSnapshot, dec: SafetyDecision, session: int
    ) -> None:
        if self._is_stale(session):
            return
        meta = self._step_meta(f"{action.stage} · {action.latency_ms:.1f} ms", action)
        pt = action.target_point()
        rect = action.element.rect if action.element else None

        # Highlight target on screen immediately (Skydive visual feedback)
        if rect is not None or pt is not None:
            self.overlay.show_target(rect=rect, point=pt, label=action.description, duration_ms=5000)

        # Goal completion, read-only answers, pointing, asks, declines
        if action.kind in (ActionKind.DONE, ActionKind.ANSWER, ActionKind.POINT, ActionKind.HIGHLIGHT, ActionKind.ASK, ActionKind.DECLINE, ActionKind.STOP):
            self._end_session()
            self._set_orb(EMERALD if action.kind in (ActionKind.DONE, ActionKind.ANSWER, ActionKind.POINT) else ACCENT)
            self.audit.record("readonly", task=task, app_name=snap.app_name, window_title=snap.window_title, action=action)
            if action.stage != "memory":
                self.memory.record_interaction(task=task, app_name=snap.app_name, window_title=snap.window_title, action=action, status="ok", result_text=action.text)
            self._show_card(
                "Done" if action.kind == ActionKind.DONE else action.description,
                action.text or action.description,
                meta=meta,
                buttons=[("Dismiss", self._hide_card, BG_CHIP)],
            )
            return

        # Blocked by safety
        if dec.blocked:
            self._end_session()
            self._set_orb(ACCENT)
            self.audit.record("blocked", task=task, app_name=snap.app_name, window_title=snap.window_title, action=action, status=dec.block_reason)
            self._show_card("Blocked by safety", dec.block_reason, meta=meta, buttons=[("Dismiss", self._hide_card, BG_CHIP)])
            return

        # Just Show Me tutor mode
        if dec.just_show_only:
            self._end_session()
            self._set_orb(EMERALD)
            self.audit.record("just_show", task=task, app_name=snap.app_name, window_title=snap.window_title, action=action)
            self._show_card(
                f"Just Show Me · {action.description}",
                f"Highlighted on {snap.app_name}. Switch policy from 'Show Only' to execute automatically.",
                meta=meta,
                buttons=[("Dismiss", self._hide_card, BG_CHIP)],
            )
            return

        # Approval / Confirmation gate
        if dec.needs_confirmation or dec.needs_app_approval:
            self._pending = (task, action, snap, dec)
            self._set_orb(AMBER)
            reason = dec.confirmation_reason or f"Allow bloodDive to act in {snap.app_name or 'this app'}?"
            self._show_card(
                f"Review: {action.description}",
                f"{action.thought}\n{reason}" if action.thought else reason,
                meta=meta,
                buttons=self._approval_buttons(dec),
            )
            return

        # Already approved -> execute right away!
        self._execute_async(task, action, snap)

    def _approval_buttons(self, dec: SafetyDecision):
        if dec.needs_confirmation:
            return [
                ("Confirm", lambda: self._approve(always=False), ACCENT),
                ("Just Show Me", self._just_show_pending, BG_CHIP),
                ("Stop", self.stop_current, BG_CHIP),
            ]
        return [
            ("Allow Once", lambda: self._approve(always=False), ACCENT),
            ("Always Allow App", lambda: self._approve(always=True), EMERALD),
            ("Just Show Me", self._just_show_pending, BG_CHIP),
            ("Stop", self.stop_current, BG_CHIP),
        ]

    def _approve(self, always: bool) -> None:
        if self._pending is None:
            return
        task, action, snap, _dec = self._pending
        self._pending = None
        app_key = (action.target_app if action.kind in (ActionKind.OPEN_APP, ActionKind.QUIT_APP) else snap.app_name).lower()
        if app_key:
            self.session_allowed_apps.add(app_key)
            if always:
                self.config.allow_app_always(app_key)
        self._execute_async(task, action, snap)

    def _just_show_pending(self) -> None:
        if self._pending is None:
            return
        _task, action, snap, _dec = self._pending
        self._pending = None
        self._end_session()
        rect = action.element.rect if action.element else None
        self.overlay.show_target(rect=rect, point=action.target_point(), label=action.description, duration_ms=5000)
        self._set_orb(EMERALD)
        self._show_card(
            f"Showing: {action.description}",
            f"Highlighted in {snap.app_name} without clicking.",
            meta="just show",
            buttons=[("Dismiss", self._hide_card, BG_CHIP)],
        )

    def _execute_async(self, task: str, action: ProposedAction, snap: ScreenSnapshot) -> None:
        # Clear full-screen overlay before posting real mouse/keyboard input
        self.overlay.clear()
        self._executing = True
        self._set_orb(ACCENT)
        target_line = f"Target: {snap.app_name or 'Windows'} · Press Esc or move mouse to stop."
        self._show_card(
            f"Acting: {action.description}",
            f"{action.thought}\n{target_line}" if action.thought else target_line,
            meta=self._step_meta(f"{action.stage} · {action.latency_ms:.1f} ms", action),
            buttons=[("Stop (Esc)", self.stop_current, ACCENT)],
        )
        threading.Thread(target=self._exec_worker, args=(task, action, snap, self._session), daemon=True).start()

    def _exec_worker(self, task: str, action: ProposedAction, snap: ScreenSnapshot, session: int) -> None:
        self._pause_delta_stream()
        try:
            res = self.executor.execute(action, snap=snap)
            self.walker.invalidate_cache()
            self.audit.record(
                "execute",
                task=task,
                app_name=snap.app_name,
                window_title=snap.window_title,
                action=action,
                status="ok" if res.ok else ("interrupted" if res.interrupted else "error"),
                extra={"message": res.message},
            )
            self.memory.record_interaction(
                task=task,
                app_name=snap.app_name,
                window_title=snap.window_title,
                action=action,
                status="ok" if res.ok else ("interrupted" if res.interrupted else "error"),
                result_text=res.message,
            )
            if self.backend is not None and getattr(self.backend, "supports_streaming_ingest", False):
                try:
                    self.backend.ingest_event(
                        f"[Action] {task} -> {action.description} ({res.message})",
                        nonblocking=True,
                    )
                except Exception:
                    pass
            self._ui_queue.put(("result", (action, snap, res, session)))
        finally:
            self._resume_delta_stream()

    def _present_result(self, action: ProposedAction, snap: ScreenSnapshot, res, session: int) -> None:
        self._last_undoable = bool(res.undoable)
        if self._is_stale(session):
            return
        self._executing = False
        self._step_history.append(
            StepRecord(
                step=self._step_num,
                action_kind=action.kind.value,
                description=action.description,
                thought=action.thought,
                result=res.message,
                app_name=snap.app_name,
                window_title=snap.window_title,
                screen_sig=screen_signature(snap),
                tool_name=action.tool_name,
            )
        )
        meta = self._step_meta(f"{action.stage} · {action.latency_ms:.1f} ms", action)
        wants_more = res.ok and not action.remainder and self.config.enable_multi_step and not action.done

        # Observe -> reason -> act -> verify: re-plan against the changed screen until the goal is done
        if wants_more and self._step_num < self.config.max_steps_per_task:
            self._set_orb(AMBER)
            self._show_card(
                res.message,
                f"{action.thought}\nChecking the screen for the next step…" if action.thought else "Checking the screen for the next step…",
                meta=meta,
                buttons=[("Stop (Esc)", self.stop_current, BG_CHIP)],
            )
            self._step_num += 1
            self.root.after(settle_delay_ms(action.kind, action.element), lambda: self._continue_goal(session))
            return

        if wants_more:
            self._end_session()
            self._set_orb(ACCENT)
            self._show_card(
                "Step limit reached",
                f"{res.message}\nStopped after {self.config.max_steps_per_task} steps without confirming the goal was complete.",
                meta=meta,
                buttons=[("Dismiss", self._hide_card, BG_CHIP)],
            )
            return

        self._set_orb(EMERALD if res.ok else ACCENT)
        btns = []
        if res.undoable:
            btns.append(("Undo (Ctrl+Z)", self._undo_last, BG_CHIP))
        btns.append(("Dismiss", self._hide_card, BG_CHIP))
        self._show_card(
            "Done" if res.ok else ("Paused" if res.interrupted else "Stopped"),
            res.message,
            meta=meta,
            buttons=btns,
        )
        # Continue compound remainder automatically after a settle delay
        if res.ok and action.remainder:
            rem = action.remainder
            delay_ms = 1800 if action.kind in (ActionKind.OPEN_APP, ActionKind.OPEN_URL) else 650
            self.root.after(delay_ms, lambda: self._continue_remainder(session, rem))
        else:
            self._end_session()

    def _undo_last(self) -> None:
        undo_act = ProposedAction(kind=ActionKind.PRESS, description="Undo", keys=["ctrl", "z"])
        snap = self.walker.snapshot(hwnd=self._target_hwnd or None, use_cache=True, exclude_hwnds=self._own_hwnds)
        self.executor.execute(undo_act, snap=snap)
        self._hide_card()

    def stop_current(self) -> None:
        self._cancel_evt.set()
        self._end_session()
        self._pending = None
        self.overlay.clear()
        self._set_orb(ACCENT)
        self._hide_card()

    def _show_card(self, title: str, body: str, meta: str = "", buttons=None) -> None:
        self.card_title.configure(text=title)
        self.card_body.configure(text=body)
        self.card_meta.configure(text=meta)
        for child in self.btn_row.winfo_children():
            child.destroy()
        for label, cmd, bg in (buttons or []):
            tk.Button(
                self.btn_row, text=label, command=cmd,
                bg=bg, fg=TEXT_PRIMARY, activebackground=ACCENT_HOVER, activeforeground=TEXT_PRIMARY,
                relief="flat", font=("Segoe UI Semibold", 8), padx=10, pady=4, cursor="hand2",
            ).pack(side="left", padx=(0, 6))
        self.card.deiconify()
        self._position_card()
        apply_window_exstyles(self.card_hwnd, click_through=False, no_activate=True, exclude_capture=True)

    def _hide_card(self) -> None:
        self.card.withdraw()
        self.overlay.clear()

    def run(self) -> None:
        try:
            self.root.mainloop()
        finally:
            self.cleanup()

    def quit(self) -> None:
        self.cleanup()
        self.root.quit()

    def cleanup(self) -> None:
        self._hotkeys.stop()
        if self.screen_stream is not None:
            self.screen_stream.stop()
            self.screen_stream = None
        if self.voice:
            self.voice.stop()
        self.stt.close()
        if self.escalator:
            self.escalator.close()
        if self.backend:
            self.backend.close()
        self.walker.close()

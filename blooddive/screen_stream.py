"""Optional change-gated screen streamer into the warm Qwen3.5 persistent KV/DeltaNet context.

Disabled by default (`Config.enable_background_stream = False`) in favor of event/delta streaming
on window switches and user turns; can be enabled explicitly for periodic delta monitoring.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Optional

from .capture import capture_rect_rgb_fixed, capture_rect_rgb_scaled, rgb_frame_mad
from .screen import SECURE_PROCESSES, get_foreground_info
from .types import Config


class ScreenStreamWatcher:
    """Optional background watcher that polls the active window at `config.stream_hz` (default 1 Hz)
    using lightweight 96x64 GDI thumbnails and ingests compact visual keyframes into the warm NPU model
    only when the screen meaningfully changes.
    """

    THUMB_W = 96
    THUMB_H = 64
    WINDOW_DEBOUNCE_S = 0.25
    HEARTBEAT_S = 15.0

    def __init__(
        self,
        config: Config,
        backend: Any,
        exclude_hwnds: Optional[set[int]] = None,
        on_status: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.config = config
        self.backend = backend
        self._exclude_hwnds = exclude_hwnds
        self._on_status = on_status

        self._stop_evt = threading.Event()
        self._pause_lock = threading.Lock()
        self._pause_count = 0
        self._thread: Optional[threading.Thread] = None

        self._last_thumb: bytes = b""
        self._last_hwnd: int = 0
        self._last_title: str = ""
        self._last_ingest_t: float = 0.0

        self._ticks: int = 0
        self._ingested: int = 0
        self._skipped_static: int = 0
        self._skipped_busy: int = 0
        self._skipped_blocked: int = 0
        self._last_mad: float = 0.0
        self._last_ctx_pos: int = 0
        self._last_ctx_limit: int = int(config.qwen35_ctx)

    @property
    def is_paused(self) -> bool:
        with self._pause_lock:
            return self._pause_count > 0

    def pause(self) -> None:
        with self._pause_lock:
            self._pause_count += 1

    def resume(self) -> None:
        with self._pause_lock:
            if self._pause_count > 0:
                self._pause_count -= 1

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_evt.clear()
        self._thread = threading.Thread(
            target=self._run,
            name="blooddive-screen-stream",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        t = self._thread
        self._thread = None
        if t is not None and t.is_alive():
            t.join(timeout=0.5)

    def stats(self) -> dict[str, Any]:
        return {
            "running": bool(self._thread is not None and self._thread.is_alive() and not self._stop_evt.is_set()),
            "paused": self.is_paused,
            "hz": float(self.config.stream_hz),
            "ticks": self._ticks,
            "ingested": self._ingested,
            "skipped_static": self._skipped_static,
            "skipped_busy": self._skipped_busy,
            "skipped_blocked": self._skipped_blocked,
            "last_mad": round(self._last_mad, 2),
            "last_hwnd": self._last_hwnd,
            "last_title": self._last_title,
            "ctx_pos": self._last_ctx_pos,
            "ctx_limit": self._last_ctx_limit,
        }

    def _run(self) -> None:
        interval = 1.0 / max(1.0, float(self.config.stream_hz))
        while not self._stop_evt.is_set():
            t0 = time.perf_counter()
            try:
                self._tick()
            except Exception:
                pass
            rem = interval - (time.perf_counter() - t0)
            if rem > 0.0:
                self._stop_evt.wait(timeout=rem)

    def _tick(self, now: Optional[float] = None) -> bool:
        """Execute one change-detection poll tick. Returns True iff a keyframe was ingested."""
        if self.is_paused:
            return False

        self._ticks += 1
        now_t = time.time() if now is None else float(now)

        hwnd, title, app, _pid, rect = get_foreground_info(
            exclude_hwnds=self._exclude_hwnds,
            exclude_own_pid=True,
        )
        if not hwnd or not rect.is_valid:
            return False

        app_low = (app or "").lower()
        if app_low in SECURE_PROCESSES or self.config.is_app_blocked(app):
            self._skipped_blocked += 1
            return False

        thumb = capture_rect_rgb_fixed(rect, self.THUMB_W, self.THUMB_H)
        mad = rgb_frame_mad(self._last_thumb, thumb.rgb_bytes)
        self._last_mad = mad

        win_changed = hwnd != self._last_hwnd or title != self._last_title
        first_frame = self._last_ingest_t == 0.0
        elapsed = (now_t - self._last_ingest_t) if not first_frame else float("inf")

        should_ingest = (
            first_frame
            or (win_changed and elapsed >= self.WINDOW_DEBOUNCE_S)
            or (mad >= self.config.stream_diff_threshold and elapsed >= self.config.stream_min_ingest_s)
            or (elapsed >= self.HEARTBEAT_S)
        )
        if not should_ingest:
            self._skipped_static += 1
            return False

        cap = capture_rect_rgb_scaled(rect, max_tokens=self.config.stream_frame_tokens)
        ts = time.strftime("%H:%M:%S", time.localtime(now_t))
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
        if res is None:
            self._skipped_busy += 1
            return False

        pos, ctx = res
        self._last_thumb = thumb.rgb_bytes
        self._last_hwnd = hwnd
        self._last_title = title
        self._last_ingest_t = now_t
        self._ingested += 1
        self._last_ctx_pos = pos
        self._last_ctx_limit = ctx

        if self._on_status is not None:
            try:
                self._on_status(f"KV delta · {self._ingested}f · {pos}/{ctx}")
            except Exception:
                pass
        return True

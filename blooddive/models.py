"""Local-only model backends for bloodDive.

Supported backends (all strictly local / loopback-only):
  1. `qwen35`: Warm persistent `blood-npu/qwen35/qwen35.exe` running `Uni-Merge-Qwen3.5-0.8B`
     on Snapdragon X Elite Hexagon v73 HMX NPU + Oryon 12-core CPU (~50-150 ms/turn).
  2. `blood_http`: Loopback `blood_infer.exe` OpenAI HTTP/1.1 server (`http://127.0.0.1:8080`).
  3. `gemma4`: Warm persistent `blood-npu/gemma4/gemma4.exe` running Gemma 4 E2B QAT Mobile
     (text + vision) on the Hexagon HMX NPU, with the same persistent KV delta streaming as `qwen35`.
  4. `gemma4_hf`: The same weights through HuggingFace `transformers` (also what `gemma4` falls back to
     while `gemma4.exe` isn't built).
"""

from __future__ import annotations

import atexit
import hashlib
import json
import os
import queue
import re
import subprocess
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Optional

from .capture import compute_vision_dims, rgb_frame_mad
from .decider import ScoredToken, parse_score_reply
from .tools import TOOL_CALL_OPEN, ToolContextLost, build_gemma4_system_prompt, format_gemma_tool_response
from .types import Config, is_loopback_url

# Shared process-wide Hexagon VTCM lock so Parakeet fused `--backend npu` and LLM HMX prefill
# never contend on the DSP's 300 ms VTCM lock watchdog simultaneously.
HEXAGON_NPU_LOCK = threading.Lock()


def _parse_normalized_point(reply: str, width: int, height: int) -> Optional[tuple[int, int]]:
    """Parse normalized 0..1000 `[x1, y1, x2, y2]` bbox or `x,y` point from a VLM reply."""
    text = reply or ""
    # Prefer Qwen-VL native 4-coordinate bounding box [x1, y1, x2, y2] -> center point
    m4 = re.search(r"(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})", text)
    if m4:
        x1, y1, x2, y2 = (int(m4.group(i)) for i in (1, 2, 3, 4))
        if all(0 <= v <= 1000 for v in (x1, y1, x2, y2)):
            nx = (x1 + x2) / 2.0
            ny = (y1 + y2) / 2.0
            return (int(nx * width / 1000.0), int(ny * height / 1000.0))
    m = re.search(r"(\d{1,4})\s*,\s*(\d{1,4})", text)
    if not m:
        return None
    nx, ny = int(m.group(1)), int(m.group(2))
    if 0 <= nx <= 1000 and 0 <= ny <= 1000:
        return (int(nx * width / 1000.0), int(ny * height / 1000.0))
    return None


_ENGINE_REFUSAL_RE = re.compile(r"FULL pos=\d+ ctx=\d+|ERR [a-z_]+")


def _parse_pos_reply(reply: str) -> Optional[tuple[str, int, int]]:
    """Parse `OK pos=<int> ctx=<int>` or `FULL pos=<int> ctx=<int>` from qwen35 IPC."""
    m = re.search(r"\b(OK|FULL)\s+pos=(\d+)\s+ctx=(\d+)\b", reply or "")
    if not m:
        return None
    return (m.group(1), int(m.group(2)), int(m.group(3)))


# ---------------------------------------------------------------------------
# 1. Warm blood-npu qwen35.exe Backend (Hexagon HMX NPU + Oryon CPU)
# ---------------------------------------------------------------------------

class BloodQwen35Backend:
    """Keeps `qwen35.exe --chat --no-think --mtp --backend tri [--vision]` warm in memory."""

    supports_vision: bool = True
    supports_streaming_ingest: bool = True
    supports_native_tools: bool = False
    supports_decision_scoring: bool = True
    # True while the KV state ends in a tool call: only its response may follow, so nothing is ingested
    awaiting_tool_response: bool = False
    exe_name: str = "qwen35.exe"

    def __init__(self, config: Config) -> None:
        self.config = config
        self.supports_vision = bool(config.enable_vision_in_llm or config.enable_vision_fallback)
        self.supports_streaming_ingest = bool(self.supports_vision)
        self.persistent_context: bool = bool(config.enable_persistent_stream and self.supports_vision)
        self.ctx_pos: int = 0
        self.ctx_limit: int = int(config.qwen35_ctx)
        self.last_ingested_hwnd: int = 0
        self.last_ingested_title: str = ""
        self.last_ingested_at: float = 0.0
        self.last_ingested_sha256: str = ""
        self.last_ingested_rgb: bytes = b""
        self.ingested_frames: int = 0
        self.name = f"blood-qwen35 ({config.npu_backend}" + (", vision" if self.supports_vision else "") + ")"
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._lock = threading.Lock()
        self._stdout_chunks: queue.Queue[bytes] = queue.Queue()
        self._stderr_buf = bytearray()
        self._ready_event = threading.Event()
        self._tmp_dir = Path(tempfile.gettempdir()) / "blooddive_prompts"
        self._tmp_dir.mkdir(parents=True, exist_ok=True)
        atexit.register(self.close)

    @staticmethod
    def _parse_pos_reply(reply: str) -> Optional[tuple[str, int, int]]:
        return _parse_pos_reply(reply)

    def _update_ctx_from_stderr(self) -> bool:
        """Parse exact `(pos, ctx)` from qwen35 stderr trailer `; <pos> of <ctx>]`."""
        text = self._stderr_buf.decode("utf-8", errors="replace")
        matches = re.findall(r"(\d+)\s+of\s+(\d+)\]", text)
        if not matches:
            return False
        pos_s, ctx_s = matches[-1]
        self.ctx_pos = int(pos_s)
        ctx_v = int(ctx_s)
        if ctx_v > 0:
            self.ctx_limit = ctx_v
        return True

    def _clear_ctx_state(self) -> None:
        self.ctx_pos = 0
        self.last_ingested_at = 0.0
        self.last_ingested_hwnd = 0
        self.last_ingested_title = ""
        self.last_ingested_sha256 = ""
        self.last_ingested_rgb = b""

    def _reset_locked(self) -> None:
        self._send_cmd_locked("/reset", timeout_s=10.0)
        self._clear_ctx_state()

    def _ensure_system_locked(self) -> None:
        """Hook for engines that keep a system turn at the start of their KV state."""

    def _start_locked(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        exe = Path(self.config.qwen35_exe)
        model = Path(self.config.qwen35_model)
        if not exe.exists():
            raise FileNotFoundError(f"qwen35.exe not found at {exe}")
        if not model.exists():
            raise FileNotFoundError(f"Uni-Merge-Qwen3.5-0.8B model not found at {model}")

        cmd = [
            str(exe),
            "--model", str(model),
            "--backend", self.config.npu_backend,
            "--mtp",
            "--no-think",
            "--max-tokens", "112",
            "--ctx", str(self.config.qwen35_ctx),
            "--kv-quant", "q8",
            "--temp", "0",
            "--chat",
        ]
        if self.supports_vision:
            cmd.append("--vision")
        dsp = Path(self.config.dsp_dir)
        if dsp.exists():
            cmd.extend(["--dsp-dir", str(dsp)])

        self._spawn_locked(cmd, timeout_s=30.0)

    def _spawn_locked(self, cmd: list[str], timeout_s: float) -> None:
        """Start a warm `--chat` engine with empty context state and wait for its first prompt."""
        self._stdout_chunks = queue.Queue()
        self._stderr_buf.clear()
        self._ready_event.clear()
        self._clear_ctx_state()
        self.ctx_limit = int(self.config.qwen35_ctx)

        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )

        threading.Thread(target=self._read_stdout, args=(self._proc.stdout,), daemon=True).start()
        threading.Thread(target=self._read_stderr, args=(self._proc.stderr,), daemon=True).start()

        # Wait for initial load + `> ` prompt on stderr (typically ~0.9-1.5 s)
        if not self._ready_event.wait(timeout=timeout_s):
            err = self._stderr_buf.decode("utf-8", errors="replace")[-400:]
            self.close()
            raise RuntimeError(f"{self.exe_name} failed to become ready in {timeout_s:.0f}s: {err}")

    def _read_stdout(self, pipe) -> None:
        try:
            while True:
                chunk = pipe.read1(4096) if hasattr(pipe, "read1") else pipe.read(256)
                if not chunk:
                    break
                self._stdout_chunks.put(chunk)
        except Exception:
            pass

    def _read_stderr(self, pipe) -> None:
        try:
            while True:
                ch = pipe.read(1)
                if not ch:
                    break
                self._stderr_buf.extend(ch)
                # `--chat` prints `> ` on stderr when ready for the next turn
                if len(self._stderr_buf) >= 2 and self._stderr_buf[-2:] == b"> ":
                    if len(self._stderr_buf) == 2 or self._stderr_buf[-3:-2] in (b"\n", b"\r"):
                        self._ready_event.set()
        except Exception:
            pass

    def _drain_stdout(self) -> str:
        out = bytearray()
        while True:
            try:
                out.extend(self._stdout_chunks.get_nowait())
            except queue.Empty:
                break
        return out.decode("utf-8", errors="replace")

    def _send_cmd_locked(self, line: str, timeout_s: float = 20.0) -> str:
        assert self._proc is not None and self._proc.stdin is not None
        self._drain_stdout()
        self._stderr_buf.clear()
        self._ready_event.clear()
        self._proc.stdin.write((line + "\n").encode("utf-8"))
        self._proc.stdin.flush()
        if not self._ready_event.wait(timeout=timeout_s):
            raise TimeoutError(f"{self.exe_name} timed out after {timeout_s}s")
        # Give stdout reader a tiny moment to flush final bytes written before `> `
        time.sleep(0.005)
        return self._drain_stdout().strip()

    def warmup(self) -> None:
        with self._lock:
            self._start_locked()

    def reset_context(self) -> None:
        with HEXAGON_NPU_LOCK, self._lock:
            if self._proc is not None and self._proc.poll() is None:
                self._send_cmd_locked("/reset", timeout_s=10.0)
            self._clear_ctx_state()

    def status(self) -> Optional[tuple[int, int]]:
        """Query current `(pos, ctx)` from the warm engine via `/status`."""
        with HEXAGON_NPU_LOCK, self._lock:
            if self._proc is None or self._proc.poll() is not None:
                return None
            reply = self._send_cmd_locked("/status", timeout_s=5.0)
            parsed = self._parse_pos_reply(reply)
            if parsed is None:
                return None
            _, pos, ctx = parsed
            self.ctx_pos = pos
            if ctx > 0:
                self.ctx_limit = ctx
            return (self.ctx_pos, self.ctx_limit)

    def has_recent_frame(self, hwnd: int, window_title: str, max_age_s: float = 1.5) -> bool:
        return bool(
            self.persistent_context
            and self.ctx_pos > 0
            and hwnd > 1
            and self.last_ingested_hwnd == hwnd
            and self.last_ingested_title == window_title
            and (time.time() - self.last_ingested_at) <= max_age_s
        )

    def has_same_frame(
        self,
        hwnd: int,
        window_title: str,
        sha256: str = "",
        rgb_bytes: Optional[bytes] = None,
        diff_threshold: Optional[float] = None,
    ) -> bool:
        """True when the persistent KV state already holds an unchanged frame for this window."""
        if not (self.persistent_context and self.ctx_pos > 0 and hwnd > 1):
            return False
        if self.last_ingested_hwnd != hwnd or self.last_ingested_title != window_title:
            return False
        if sha256 and self.last_ingested_sha256 and sha256 == self.last_ingested_sha256:
            return True
        if rgb_bytes and self.last_ingested_rgb:
            thresh = self.config.stream_diff_threshold if diff_threshold is None else float(diff_threshold)
            if rgb_frame_mad(self.last_ingested_rgb, rgb_bytes) < thresh:
                return True
        return False

    def mark_frame_seen(
        self,
        hwnd: int,
        window_title: str,
        sha256: str = "",
        rgb_bytes: bytes = b"",
    ) -> None:
        """Record that the current window's visual frame is now present in persistent KV state."""
        if not self.persistent_context or hwnd <= 1:
            return
        self.last_ingested_hwnd = hwnd
        self.last_ingested_title = window_title
        self.last_ingested_at = time.time()
        self.last_ingested_sha256 = sha256 or (hashlib.sha256(rgb_bytes).hexdigest()[:16] if rgb_bytes else "")
        self.last_ingested_rgb = rgb_bytes

    def ingest_frame(
        self,
        rgb_bytes: bytes,
        w: int,
        h: int,
        meta: str,
        hwnd: int = 0,
        window_title: str = "",
        sha256: str = "",
        nonblocking: bool = True,
    ) -> Optional[tuple[int, int]]:
        """Prefill a visual keyframe + metadata into warm KV/DeltaNet state with zero generation."""
        if not self.supports_streaming_ingest or w <= 0 or h <= 0 or len(rgb_bytes) != w * h * 3:
            return None
        if nonblocking:
            if not HEXAGON_NPU_LOCK.acquire(blocking=False):
                return None
            if not self._lock.acquire(blocking=False):
                HEXAGON_NPU_LOCK.release()
                return None
        else:
            HEXAGON_NPU_LOCK.acquire()
            self._lock.acquire()

        try:
            if self._proc is None or self._proc.poll() is not None or self.awaiting_tool_response:
                return None
            if self.ctx_limit > 0 and self.ctx_pos >= int(self.ctx_limit * 0.78):
                self._reset_locked()
            self._ensure_system_locked()

            rgb_file = self._tmp_dir / f"ingest_{os.getpid()}.rgb"
            meta_file = self._tmp_dir / f"ingest_{os.getpid()}.txt"
            rgb_file.write_bytes(rgb_bytes)
            meta_file.write_text((meta or "").strip(), encoding="utf-8")
            try:
                cmd = f"/ingest {w} {h} {rgb_file}|{meta_file}"
                reply = self._send_cmd_locked(cmd, timeout_s=20.0)
                parsed = self._parse_pos_reply(reply)
                if (parsed is not None and parsed[0] == "FULL") or reply.startswith("FULL"):
                    self._reset_locked()
                    self._ensure_system_locked()
                    reply = self._send_cmd_locked(cmd, timeout_s=20.0)
                    parsed = self._parse_pos_reply(reply)
            finally:
                try:
                    rgb_file.unlink(missing_ok=True)
                except Exception:
                    pass
                try:
                    meta_file.unlink(missing_ok=True)
                except Exception:
                    pass

            if parsed is None or parsed[0] != "OK":
                return None
            _, pos, ctx = parsed
            self.ctx_pos = pos
            if ctx > 0:
                self.ctx_limit = ctx
            self.last_ingested_hwnd = hwnd
            self.last_ingested_title = window_title
            self.last_ingested_at = time.time()
            self.last_ingested_sha256 = sha256 or hashlib.sha256(rgb_bytes).hexdigest()[:16]
            self.last_ingested_rgb = rgb_bytes
            self.ingested_frames += 1
            return (self.ctx_pos, self.ctx_limit)
        finally:
            self._lock.release()
            HEXAGON_NPU_LOCK.release()

    def ingest_event(
        self,
        text: str,
        nonblocking: bool = True,
    ) -> Optional[tuple[int, int]]:
        """Prefill a compact text event note into persistent KV/DeltaNet state."""
        note = (text or "").strip()
        if not self.supports_streaming_ingest or not note:
            return None
        if nonblocking:
            if not HEXAGON_NPU_LOCK.acquire(blocking=False):
                return None
            if not self._lock.acquire(blocking=False):
                HEXAGON_NPU_LOCK.release()
                return None
        else:
            HEXAGON_NPU_LOCK.acquire()
            self._lock.acquire()

        try:
            if self._proc is None or self._proc.poll() is not None or self.awaiting_tool_response:
                return None
            if self.ctx_limit > 0 and self.ctx_pos >= int(self.ctx_limit * 0.78):
                self._reset_locked()
            self._ensure_system_locked()

            meta_file = self._tmp_dir / f"ingest_evt_{os.getpid()}.txt"
            meta_file.write_text(note, encoding="utf-8")
            try:
                cmd = f"/ingest_text {meta_file}"
                reply = self._send_cmd_locked(cmd, timeout_s=15.0)
                parsed = self._parse_pos_reply(reply)
                if (parsed is not None and parsed[0] == "FULL") or reply.startswith("FULL"):
                    self._reset_locked()
                    self._ensure_system_locked()
                    reply = self._send_cmd_locked(cmd, timeout_s=15.0)
                    parsed = self._parse_pos_reply(reply)
            finally:
                try:
                    meta_file.unlink(missing_ok=True)
                except Exception:
                    pass

            if parsed is None or parsed[0] != "OK":
                return None
            _, pos, ctx = parsed
            self.ctx_pos = pos
            if ctx > 0:
                self.ctx_limit = ctx
            return (self.ctx_pos, self.ctx_limit)
        finally:
            self._lock.release()
            HEXAGON_NPU_LOCK.release()

    def score_prompt(
        self,
        prompt: str,
        image: Optional[tuple[bytes, int, int]] = None,
    ) -> list[ScoredToken]:
        """Single-pass next-token logit scoring via warm `/score_file` or `/score_image` IPC."""
        with HEXAGON_NPU_LOCK, self._lock:
            self._start_locked()
            prompt_file = self._tmp_dir / f"score_{os.getpid()}.txt"
            rgb_file: Optional[Path] = None
            prompt_file.write_text(prompt.strip(), encoding="utf-8", newline="\n")
            try:
                if image is not None and self.supports_vision:
                    rgb_bytes, w, h = image
                    if w > 0 and h > 0 and len(rgb_bytes) == w * h * 3:
                        rgb_file = self._tmp_dir / f"score_{os.getpid()}.rgb"
                        rgb_file.write_bytes(rgb_bytes)
                        reply = self._send_cmd_locked(f"/score_image {w} {h} {rgb_file}|{prompt_file}", timeout_s=30.0)
                    else:
                        reply = self._send_cmd_locked(f"/score_file {prompt_file}", timeout_s=30.0)
                else:
                    reply = self._send_cmd_locked(f"/score_file {prompt_file}", timeout_s=30.0)
            finally:
                prompt_file.unlink(missing_ok=True)
                if rgb_file is not None:
                    rgb_file.unlink(missing_ok=True)
            # `/score_file` and `/score_image` clear engine KV state after emitting logits.
            self._clear_ctx_state()
            return parse_score_reply(reply)

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 48,
        image: Optional[tuple[bytes, int, int]] = None,
        reset: Optional[bool] = None,
    ) -> str:
        with HEXAGON_NPU_LOCK, self._lock:
            self._start_locked()
            do_reset = (not self.persistent_context) if reset is None else bool(reset)
            if self.ctx_limit > 0 and self.ctx_pos >= int(self.ctx_limit * 0.85):
                do_reset = True
            if do_reset:
                self._reset_locked()
            if self.persistent_context:
                self._ensure_system_locked()

            prompt_file = self._tmp_dir / f"turn_{os.getpid()}.txt"
            rgb_file: Optional[Path] = None
            combined = f"{system_prompt.strip()}\n\n{user_prompt.strip()}"
            prompt_file.write_text(combined, encoding="utf-8")
            sent_image = False
            try:
                if image is not None and self.supports_vision:
                    rgb_bytes, w, h = image
                    if w > 0 and h > 0 and len(rgb_bytes) == w * h * 3:
                        rgb_file = self._tmp_dir / f"turn_{os.getpid()}.rgb"
                        rgb_file.write_bytes(rgb_bytes)
                        sent_image = True
                        # IPC contract with blood-npu/qwen35/qwen35.exe --chat --vision:
                        #   /image <width> <height> <rgb_path>|<prompt_file>
                        # Pipe-separated paths prevent spaces in USERPROFILE/Temp paths from breaking splitting.
                        reply = self._send_cmd_locked(f"/image {w} {h} {rgb_file}|{prompt_file}", timeout_s=30.0)
                    else:
                        reply = self._send_cmd_locked(f"/file {prompt_file}", timeout_s=20.0)
                else:
                    reply = self._send_cmd_locked(f"/file {prompt_file}", timeout_s=20.0)
            finally:
                try:
                    prompt_file.unlink(missing_ok=True)
                except Exception:
                    pass
                if rgb_file is not None:
                    try:
                        rgb_file.unlink(missing_ok=True)
                    except Exception:
                        pass
            if not self._update_ctx_from_stderr():
                est_img = ((image[1] // 32) * (image[2] // 32)) if (sent_image and image is not None) else 0
                self.ctx_pos += max(1, (len(combined) + len(reply)) // 4) + est_img
            # Strip any residual <think>...</think> if model emitted one
            reply = re.sub(r"<think>.*?</think>", "", reply, flags=re.DOTALL).strip()
            return reply

    def ground_vision(
        self,
        png_bytes: bytes,
        target: str,
        width: int,
        height: int,
        image_rgb: Optional[tuple[bytes, int, int]] = None,
    ) -> Optional[tuple[int, int]]:
        """Ask Qwen3.5 vision encoder to locate `target` in normalized (0..1000) coordinates."""
        if not self.supports_vision:
            return None
        rgb_tuple = image_rgb
        if rgb_tuple is None and png_bytes:
            try:
                import io
                from PIL import Image  # type: ignore

                img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
                dw, dh = compute_vision_dims(img.width, img.height, max_tokens=160)
                if (img.width, img.height) != (dw, dh):
                    img = img.resize((dw, dh))
                rgb_tuple = (img.tobytes(), dw, dh)
            except Exception:
                return None
        if rgb_tuple is None:
            return None

        sys_prompt = "UI locator. Reply ONLY with bbox_2d as [x1, y1, x2, y2] in 0..1000 coordinates, or none."
        user_prompt = (
            f"Locate {target} and output its bbox_2d as [x1, y1, x2, y2] in 0..1000 coordinates, or none if not visible."
        )
        reply = self.generate(sys_prompt, user_prompt, max_tokens=24, image=rgb_tuple)
        return _parse_normalized_point(reply, width, height)

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None and proc.poll() is None:
            try:
                if proc.stdin:
                    proc.stdin.write(b"/quit\n")
                    proc.stdin.flush()
                proc.wait(timeout=2.0)
            except Exception:
                try:
                    proc.terminate()
                except Exception:
                    pass


# ---------------------------------------------------------------------------
# 1b. Warm blood-npu dory2.exe Backend (Dory2.0-4B on CPU + Adreno GPU + Hexagon NPU)
# ---------------------------------------------------------------------------

class BloodDory2Backend(BloodQwen35Backend):
    """Keeps `dory2.exe --chat --backend tri --loops N --no-think` warm in memory (4B model)."""

    supports_vision: bool = False
    supports_streaming_ingest: bool = False
    exe_name: str = "dory2.exe"

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.supports_vision = False
        self.supports_streaming_ingest = False
        self.persistent_context = False
        self.name = f"blood-dory2-4b ({config.npu_backend}, loops={config.dory2_loops})"

    def ground_vision(
        self,
        png_bytes: bytes,
        target: str,
        width: int,
        height: int,
        image_rgb: Optional[tuple[bytes, int, int]] = None,
    ) -> Optional[tuple[int, int]]:
        return None

    def _start_locked(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        exe = Path(self.config.dory2_exe)
        model = Path(self.config.dory2_model)
        if not exe.exists():
            raise FileNotFoundError(f"dory2.exe not found at {exe}")
        if not model.exists():
            raise FileNotFoundError(f"Dory2.0-4B GGUF not found at {model}")

        cmd = [
            str(exe),
            "--model", str(model),
            "--backend", self.config.npu_backend,
            "--loops", str(max(1, min(4, self.config.dory2_loops))),
            "--no-think",
            "--max-tokens", "112",
            "--context", "4096",
            "--temp", "0",
            "--chat",
        ]
        if self.config.dory2_loops > 1:
            cmd.append("--speculate")
        dsp = Path(self.config.dsp_dir)
        if dsp.exists():
            cmd.extend(["--dsp-dir", str(dsp)])

        self._stdout_chunks = queue.Queue()
        self._stderr_buf.clear()
        self._ready_event.clear()

        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        threading.Thread(target=self._read_stdout, args=(self._proc.stdout,), daemon=True).start()
        threading.Thread(target=self._read_stderr, args=(self._proc.stderr,), daemon=True).start()

        if not self._ready_event.wait(timeout=45.0):
            err = self._stderr_buf.decode("utf-8", errors="replace")[-400:]
            self.close()
            raise RuntimeError(f"dory2.exe failed to become ready in 45s: {err}")


# ---------------------------------------------------------------------------
# 2. Loopback blood_infer.exe HTTP Backend
# ---------------------------------------------------------------------------

class BloodHttpBackend:
    """Talks to a local loopback `blood_infer.exe serve` OpenAI-compatible HTTP server."""

    supports_vision: bool = False
    supports_streaming_ingest: bool = False
    supports_native_tools: bool = False

    def __init__(self, config: Config) -> None:
        if not is_loopback_url(config.blood_http_url):
            raise ValueError(f"Non-loopback URL rejected: {config.blood_http_url}")
        self.config = config
        self.base_url = config.blood_http_url.rstrip("/")
        self.model_id = config.blood_http_model
        self.name = f"blood-http ({self.model_id})"

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 48,
        image: Optional[tuple[bytes, int, int]] = None,
    ) -> str:
        payload = {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": False,
        }
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        choices = data.get("choices") or []
        if not choices:
            return ""
        content = choices[0].get("message", {}).get("content", "")
        content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
        return content

    def ground_vision(
        self,
        png_bytes: bytes,
        target: str,
        width: int,
        height: int,
        image_rgb: Optional[tuple[bytes, int, int]] = None,
    ) -> Optional[tuple[int, int]]:
        return None

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------------
# 3. Gemma 4 E2B QAT Mobile Transformers Backend (Text + Vision Grounding)
# ---------------------------------------------------------------------------

def _find_gemma4_snapshot(config: Config) -> Optional[Path]:
    """Locate downloaded Gemma 4 E2B QAT Mobile weights in models/ or HF hub cache."""
    local_dir = Path(config.gemma4_local_dir)
    if (local_dir / "config.json").exists() and (local_dir / "model.safetensors").exists():
        return local_dir
    hf_hub = Path(os.environ.get("USERPROFILE", str(Path.home()))) / ".cache" / "huggingface" / "hub"
    repo_dir = hf_hub / ("models--" + config.gemma4_model.replace("/", "--")) / "snapshots"
    if repo_dir.exists():
        for snap in sorted(repo_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if (snap / "config.json").exists() and (snap / "model.safetensors").exists():
                return snap
    return None


class Gemma4E2BBackend:
    """Local HuggingFace `google/gemma-4-E2B-it-qat-mobile-transformers` backend.

    Runs text planning AND multimodal screenshot vision grounding locally via `transformers`.
    Auto-discovers weights from either `models/` or `~/.cache/huggingface/hub/`.
    """

    supports_vision: bool = True
    supports_streaming_ingest: bool = False
    supports_native_tools: bool = False

    def __init__(self, config: Config) -> None:
        self.config = config
        snap = _find_gemma4_snapshot(config)
        self.model_source = str(snap) if snap is not None else config.gemma4_model
        self._local_only = snap is not None
        self.name = "gemma-4-E2B-it-qat-mobile"
        self._processor: Any = None
        self._model: Any = None
        self._lock = threading.Lock()

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._processor is not None:
            return
        try:
            import torch
            from transformers import AutoModelForMultimodalLM, AutoProcessor
        except ImportError as exc:
            raise RuntimeError(
                "Gemma 4 backend requires latest `transformers` and `torch`. "
                "Launch with `.\\blooddive.ps1 app --backend gemma4` (uses workspace venv)."
            ) from exc

        self._processor = AutoProcessor.from_pretrained(self.model_source, local_files_only=self._local_only)
        self._model = AutoModelForMultimodalLM.from_pretrained(
            self.model_source,
            dtype="auto",
            device_map="auto" if torch.cuda.is_available() else None,
            local_files_only=self._local_only,
        )
        self._model.eval()

    def warmup(self) -> None:
        with self._lock:
            self._ensure_loaded()

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 64,
        image: Optional[tuple[bytes, int, int]] = None,
    ) -> str:
        with self._lock:
            self._ensure_loaded()
            import torch

            if image is not None:
                from PIL import Image  # type: ignore

                rgb_bytes, w, h = image
                img = Image.frombytes("RGB", (w, h), rgb_bytes)
                messages = [
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": img},
                            {"type": "text", "text": user_prompt},
                        ],
                    },
                ]
            else:
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ]
            inputs = self._processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                enable_thinking=False,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            ).to(self._model.device)
            prompt_len = inputs["input_ids"].shape[-1]
            with torch.inference_mode():
                out = self._model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
            text = self._processor.decode(out[0][prompt_len:], skip_special_tokens=True)
            return re.sub(r"<\|channel>thought.*?<channel\|>", "", text, flags=re.DOTALL).strip()

    def ground_vision(
        self,
        png_bytes: bytes,
        target: str,
        width: int,
        height: int,
        image_rgb: Optional[tuple[bytes, int, int]] = None,
    ) -> Optional[tuple[int, int]]:
        """Ask Gemma 4 E2B QAT to locate `target` in the screenshot as normalized (0..1000) coordinates."""
        with self._lock:
            self._ensure_loaded()
            import io
            import torch
            from PIL import Image  # type: ignore

            if image_rgb is not None:
                rgb_bytes, w, h = image_rgb
                img = Image.frombytes("RGB", (w, h), rgb_bytes)
            else:
                img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": img},
                        {
                            "type": "text",
                            "text": (
                                f"Locate the center of the UI target for: {target}\n"
                                "Reply ONLY with `x,y` where x and y are integers from 0 to 1000 "
                                "(0,0 is top-left and 1000,1000 is bottom-right), or `none` if not visible."
                            ),
                        },
                    ],
                }
            ]
            inputs = self._processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                enable_thinking=False,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            ).to(self._model.device)
            prompt_len = inputs["input_ids"].shape[-1]
            with torch.inference_mode():
                out = self._model.generate(**inputs, max_new_tokens=20, do_sample=False)
            reply = self._processor.decode(out[0][prompt_len:], skip_special_tokens=True).strip()
            return _parse_normalized_point(reply, width, height)

    def close(self) -> None:
        self._model = None
        self._processor = None


# ---------------------------------------------------------------------------
# 3b. Warm blood-npu gemma4.exe Backend (Gemma 4 E2B on Hexagon HMX NPU + Oryon CPU)
# ---------------------------------------------------------------------------

class BloodGemma4Backend(BloodQwen35Backend):
    """Keeps `gemma4.exe --chat --no-think --backend tri [--vision]` warm in memory.

    `gemma4.exe` speaks the same stdin/stdout protocol as `qwen35.exe`, so persistent KV delta
    streaming (`/ingest`, `/ingest_text`, `/image`, `/file`, `/status`, `/reset`) is inherited.

    On top of that it speaks Gemma 4's native tool calling: `/system` loads the instructions and tool
    declarations once per KV state, and `/tool_response` continues the model's turn after a tool ran.
    """

    supports_native_tools: bool = True
    exe_name: str = "gemma4.exe"

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self._system_prompt: str = build_gemma4_system_prompt(has_vision=self.supports_vision)
        self._system_loaded: bool = False
        self._system_pos: int = 0
        self.name = f"blood-gemma4-e2b ({config.npu_backend}" + (", vision" if self.supports_vision else "") + ")"

    def _start_locked(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        exe = Path(self.config.gemma4_exe)
        if not exe.exists():
            raise FileNotFoundError(f"gemma4.exe not found at {exe}")
        model_dir = _find_gemma4_snapshot(self.config)
        if model_dir is None:
            raise FileNotFoundError(
                f"Gemma 4 E2B weights not found in {self.config.gemma4_local_dir} or the HuggingFace cache; "
                "run `.\\blooddive.ps1 models download gemma4`."
            )

        cmd = [
            str(exe),
            "--model", str(model_dir),
            "--backend", self.config.npu_backend,
            "--max-tokens", "512",
            "--ctx", str(self.config.qwen35_ctx),
            "--kv-quant", "q8",
            "--temp", "0",
            "--chat",
        ]
        if self.supports_vision:
            cmd.append("--vision")
            if self.config.gemma4_vision_tokens > 0:
                cmd.extend(["--vision-tokens", str(self.config.gemma4_vision_tokens)])
        dsp = Path(self.config.dsp_dir)
        if dsp.exists():
            cmd.extend(["--dsp-dir", str(dsp)])

        # 2.3 GB of weights take longer to load than the 0.8B model's.
        self._spawn_locked(cmd, timeout_s=60.0)

    def warmup(self) -> None:
        with HEXAGON_NPU_LOCK, self._lock:
            self._start_locked()
            self._ensure_system_locked()

    def _clear_ctx_state(self) -> None:
        super()._clear_ctx_state()
        self._system_loaded = False
        self._system_pos = 0
        self.awaiting_tool_response = False

    def _ensure_system_locked(self) -> None:
        """Prefill the system turn with its tool declarations unless the KV state already starts with it."""
        if self._system_loaded:
            return
        sys_file = self._tmp_dir / f"system_{os.getpid()}.txt"
        sys_file.write_text(self._system_prompt, encoding="utf-8", newline="\n")
        try:
            reply = self._send_cmd_locked(f"/system {sys_file}", timeout_s=30.0)
        finally:
            sys_file.unlink(missing_ok=True)
        parsed = self._parse_pos_reply(reply)
        if parsed is None or parsed[0] != "OK":
            raise RuntimeError(
                f"{self.exe_name} did not accept /system (reply {reply[:120]!r}); rebuild blood-npu/gemma4 with tool-call support"
            )
        # `/system` starts from an empty KV state, so whatever was tracked before it is gone
        self._clear_ctx_state()
        _, self.ctx_pos, ctx = parsed
        if ctx > 0:
            self.ctx_limit = ctx
        self._system_pos = self.ctx_pos
        self._system_loaded = True

    def _nearly_full(self) -> bool:
        return self.ctx_limit > 0 and self.ctx_pos >= int(self.ctx_limit * 0.85)

    def _next_turn_resets(self) -> bool:
        """True when a new user turn can't extend the current KV state.

        That is when it is nearly full, when a tool call was abandoned halfway through the model's turn,
        or when persistence is off and an earlier task is still in it.
        """
        return (
            self._nearly_full()
            or self.awaiting_tool_response
            or (not self.persistent_context and self.ctx_pos > self._system_pos)
        )

    # A frame that the next turn is about to forget must be attached again.
    def has_recent_frame(self, *args: Any, **kwargs: Any) -> bool:
        return not self._next_turn_resets() and super().has_recent_frame(*args, **kwargs)

    def has_same_frame(self, *args: Any, **kwargs: Any) -> bool:
        return not self._next_turn_resets() and super().has_same_frame(*args, **kwargs)

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 48,
        image: Optional[tuple[bytes, int, int]] = None,
        reset: Optional[bool] = None,
    ) -> str:
        if self.awaiting_tool_response:
            reset = True
        reply = super().generate(system_prompt, user_prompt, max_tokens=max_tokens, image=image, reset=reset)
        # Strip Gemma 4 native thinking channel (including pre-opened thought ending at `<channel|>`)
        if "<channel|>" in reply:
            first_close = reply.find("<channel|>")
            first_open = reply.find("<|channel>")
            if first_open == -1 or first_close < first_open:
                reply = reply[first_close + len("<channel|>") :]
            reply = re.sub(r"<\|channel>.*?<channel\|>", "", reply, flags=re.DOTALL)
        return reply.strip()

    def _send_turn_locked(
        self, image_cmd: str, text_cmd: str, text: str, image: Optional[tuple[bytes, int, int]]
    ) -> Optional[str]:
        """Send `text`, with `image` if usable, and return the raw reply, or None if the engine refused the turn."""
        text_file = self._tmp_dir / f"tool_turn_{os.getpid()}.txt"
        rgb_file = self._tmp_dir / f"tool_turn_{os.getpid()}.rgb"
        rgb, w, h = image if image is not None else (b"", 0, 0)
        has_image = self.supports_vision and w > 0 and h > 0 and len(rgb) == w * h * 3
        try:
            text_file.write_text(text, encoding="utf-8", newline="\n")
            if has_image:
                rgb_file.write_bytes(rgb)
                reply = self._send_cmd_locked(f"{image_cmd} {w} {h} {rgb_file}|{text_file}", timeout_s=30.0)
            else:
                reply = self._send_cmd_locked(f"{text_cmd} {text_file}", timeout_s=30.0)
        finally:
            text_file.unlink(missing_ok=True)
            rgb_file.unlink(missing_ok=True)

        # Tool responses report `FULL pos=...` or `ERR no_call`; user turns only leave a note on stderr
        if _ENGINE_REFUSAL_RE.fullmatch(reply) or (not reply and b"context is full" in self._stderr_buf):
            return None
        if not self._update_ctx_from_stderr():
            self.ctx_pos += max(1, (len(text) + len(reply)) // 4) + (self.config.gemma4_vision_tokens if has_image else 0)
        self.awaiting_tool_response = TOOL_CALL_OPEN in reply
        return reply

    def call_with_tools(
        self,
        user_prompt: str,
        image: Optional[tuple[bytes, int, int]] = None,
        max_tokens: int = 128,
    ) -> str:
        """Start a user turn and return the raw reply, with any `<|tool_call>...<tool_call|>` intact.

        `max_tokens` is fixed at launch (`--max-tokens`); the argument mirrors `generate`.
        """
        with HEXAGON_NPU_LOCK, self._lock:
            self._start_locked()
            if self._system_loaded and self._next_turn_resets():
                self._reset_locked()
            self._ensure_system_locked()
            reply = self._send_turn_locked("/image", "/file", user_prompt, image)
            if reply is None:
                self._reset_locked()
                self._ensure_system_locked()
                reply = self._send_turn_locked("/image", "/file", user_prompt, image)
            if reply is None:
                raise RuntimeError(f"The request does not fit in {self.exe_name}'s {self.ctx_limit}-token context")
            return reply

    def send_tool_response(
        self,
        tool_name: str,
        response_fields: dict[str, Any],
        image: Optional[tuple[bytes, int, int]] = None,
        max_tokens: int = 128,
    ) -> str:
        """Continue the model's turn with a tool's result and return the raw next call or final answer.

        Raises `ToolContextLost`, with the system turn freshly reloaded, when the pending call is gone (engine
        restart, reset) or its response no longer fits. The caller knows the goal and must restate it.
        """
        with HEXAGON_NPU_LOCK, self._lock:
            self._start_locked()
            if self.awaiting_tool_response and not self._nearly_full():
                body = format_gemma_tool_response(tool_name, response_fields)
                reply = self._send_turn_locked("/tool_response", "/tool_response_text", body, image)
                if reply is not None:
                    return reply
            if self._system_loaded:
                self._reset_locked()
            self._ensure_system_locked()
            raise ToolContextLost(f"{self.exe_name} no longer holds the {tool_name!r} call")

    def ground_vision(
        self,
        png_bytes: bytes,
        target: str,
        width: int,
        height: int,
        image_rgb: Optional[tuple[bytes, int, int]] = None,
    ) -> Optional[tuple[int, int]]:
        """Ask Gemma 4 for an `x,y` point: its native boxes are y-first, unlike Qwen's `bbox_2d`."""
        if not self.supports_vision:
            return None
        rgb_tuple = image_rgb
        if rgb_tuple is None and png_bytes:
            try:
                import io
                from PIL import Image  # type: ignore

                img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
                dw, dh = compute_vision_dims(img.width, img.height, max_tokens=160)
                if (img.width, img.height) != (dw, dh):
                    img = img.resize((dw, dh))
                rgb_tuple = (img.tobytes(), dw, dh)
            except Exception:
                return None
        if rgb_tuple is None:
            return None

        sys_prompt = "UI locator. Reply ONLY with `x,y` integers from 0 to 1000, or none."
        user_prompt = (
            f"Locate the center of the UI target for: {target}\n"
            "(0,0 is top-left and 1000,1000 is bottom-right). Reply `none` if not visible."
        )
        reply = self.generate(sys_prompt, user_prompt, max_tokens=24, image=rgb_tuple)
        return _parse_normalized_point(reply, width, height)


def download_gemma4(config: Config) -> Path:
    """Download `google/gemma-4-E2B-it-qat-mobile-transformers` locally using huggingface_hub."""
    from huggingface_hub import snapshot_download

    target = Path(config.gemma4_local_dir)
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=config.gemma4_model,
        local_dir=str(target),
    )
    return target


def list_model_status(config: Config) -> list[dict[str, Any]]:
    """Report availability of all local models used by bloodDive."""
    qwen_dir = Path(config.qwen35_model)
    qwen_exe = Path(config.qwen35_exe)
    dory_gguf = Path(config.dory2_model)
    dory_exe = Path(config.dory2_exe)
    para_gguf = Path(config.parakeet_model)
    para_exe = Path(config.parakeet_exe)
    gemma_snap = _find_gemma4_snapshot(config)
    gemma_native = Path(config.gemma4_exe).exists()

    return [
        {
            "id": "qwen35",
            "name": "Uni-Merge-Qwen3.5-0.8B (Hexagon HMX NPU — text + vision)",
            "ready": qwen_exe.exists() and (qwen_dir / "model.safetensors").exists(),
            "path": str(qwen_dir),
            "engine": str(qwen_exe),
            "vision": True,
        },
        {
            "id": "dory2",
            "name": "Dory2.0-4B Q8_0 (blood-npu CPU+GPU+Hexagon HMX NPU — smarter 4B)",
            "ready": dory_exe.exists() and dory_gguf.exists(),
            "path": str(dory_gguf),
            "engine": str(dory_exe),
            "vision": False,
        },
        {
            "id": "gemma4",
            "name": "google/gemma-4-E2B-it-qat-mobile-transformers (Multimodal)",
            "ready": gemma_snap is not None,
            "path": str(gemma_snap or config.gemma4_local_dir),
            "engine": "gemma4.exe (Hexagon HMX NPU — text + vision)" if gemma_native else "transformers (venv)",
            "vision": True,
        },
        {
            "id": "parakeet",
            "name": "Parakeet 0.6B STT (blood-npu Hexagon HMX NPU)",
            "ready": para_exe.exists() and para_gguf.exists(),
            "path": str(para_gguf),
            "engine": str(para_exe),
            "vision": False,
        },
    ]


def create_backend(config: Config):
    """Instantiate the configured local model backend."""
    config.validate()
    if config.model_backend == "qwen35":
        return BloodQwen35Backend(config)
    if config.model_backend == "dory2":
        return BloodDory2Backend(config)
    if config.model_backend == "blood_http":
        return BloodHttpBackend(config)
    if config.model_backend == "gemma4":
        if Path(config.gemma4_exe).exists():
            return BloodGemma4Backend(config)
        return Gemma4E2BBackend(config)
    if config.model_backend == "gemma4_hf":
        return Gemma4E2BBackend(config)
    raise ValueError(f"Unknown model backend: {config.model_backend!r}")


def create_escalation_backend(config: Config):
    """Instantiate an optional lazy secondary decider for low-confidence escalation."""
    choice = getattr(config, "decision_escalation_backend", "none")
    if not choice or choice == "none" or choice == config.model_backend:
        return None
    from dataclasses import replace

    if choice == "dory2":
        esc_cfg = replace(
            config,
            model_backend="dory2",
            dory2_loops=max(1, min(4, int(getattr(config, "decision_escalation_loops", 4)))),
        )
        return BloodDory2Backend(esc_cfg)
    if choice == "gemma4" and Path(config.gemma4_exe).exists():
        esc_cfg = replace(config, model_backend="gemma4")
        return BloodGemma4Backend(esc_cfg)
    return None

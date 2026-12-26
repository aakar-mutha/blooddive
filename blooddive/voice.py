"""Local voice pipeline: zero-dependency WinMM 16 kHz mic capture + adaptive VAD + Hexagon NPU Parakeet STT.

Directly drives `blood-npu/parakeet/parakeet.exe --serve` (accelerated on Hexagon v73 HMX NPU).
Key audio reliability features:
- Dedicated background transcription worker queue so the WinMM audio capture thread NEVER blocks
  and NEVER drops PCM frames between utterances.
- 16 WinMM ring buffers (800 ms headroom) at 16 kHz mono 16-bit PCM.
- Adaptive ambient noise-floor VAD with start/continue hysteresis, 600 ms pre-speech ring buffer
  (keeps the first syllable), and 900 ms end-of-sentence silence (keeps entire multi-clause sentences
  intact instead of chopping mid-sentence).
- Gentle speech peak normalization before handing WAVs to Parakeet for cleaner transcription on
  quiet laptop microphones.
"""

from __future__ import annotations

import atexit
import collections
import ctypes
import math
import os
import queue
import struct
import subprocess
import tempfile
import threading
import time
import wave
from ctypes import wintypes
from pathlib import Path
from typing import Callable, Optional

from .models import HEXAGON_NPU_LOCK
from .types import Config

# ---------------------------------------------------------------------------
# Warm Parakeet Hexagon NPU STT Client (`parakeet.exe --serve`)
# ---------------------------------------------------------------------------

class ParakeetSTT:
    """Persistent warm `parakeet.exe --serve` worker running on Hexagon HMX NPU."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self._proc: Optional[subprocess.Popen[str]] = None
        self._lock = threading.Lock()
        atexit.register(self.close)

    def is_available(self) -> bool:
        return Path(self.config.parakeet_exe).exists() and Path(self.config.parakeet_model).exists()

    def _start_locked(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        exe = Path(self.config.parakeet_exe)
        model = Path(self.config.parakeet_model)
        if not exe.exists():
            raise FileNotFoundError(f"parakeet.exe not found at {exe}")
        if not model.exists():
            raise FileNotFoundError(f"Parakeet GGUF model not found at {model}")

        cmd = [
            str(exe),
            "--serve",
            "--model", str(model),
            "--backend", self.config.parakeet_backend,
            "--quiet",
        ]
        dsp = Path(self.config.dsp_dir)
        if dsp.exists():
            cmd.extend(["--dsp-dir", str(dsp)])

        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )

    def warmup(self) -> None:
        with self._lock:
            self._start_locked()

    def transcribe_file(self, wav_path: str | Path) -> str:
        """Transcribe a WAV file using the warm fused HMX+HVX Hexagon NPU Parakeet server."""
        with HEXAGON_NPU_LOCK, self._lock:
            self._start_locked()
            assert self._proc is not None and self._proc.stdin and self._proc.stdout
            self._proc.stdin.write(f"{Path(wav_path).resolve()}\n")
            self._proc.stdin.flush()
            line = self._proc.stdout.readline()
            return line.strip()

    def transcribe_pcm16(self, pcm_bytes: bytes, sample_rate: int = 16000) -> str:
        """Normalize active speech, write 16-bit mono PCM to a temp WAV, and transcribe via Parakeet."""
        if not pcm_bytes:
            return ""
        pcm_norm = normalize_pcm16(pcm_bytes)
        tmp = Path(tempfile.gettempdir()) / f"blooddive_utt_{os.getpid()}_{int(time.time() * 1000)}.wav"
        try:
            with wave.open(str(tmp), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                wf.writeframes(pcm_norm)
            return self.transcribe_file(tmp)
        finally:
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None and proc.poll() is None:
            try:
                if proc.stdin:
                    proc.stdin.write("/quit\n")
                    proc.stdin.flush()
                proc.wait(timeout=2.0)
            except Exception:
                try:
                    proc.terminate()
                except Exception:
                    pass


# ---------------------------------------------------------------------------
# Pure-ctypes WinMM 16 kHz Mono Microphone Capture + Adaptive Hysteresis VAD
# ---------------------------------------------------------------------------

winmm = ctypes.windll.winmm

WAVE_MAPPER = 0xFFFFFFFF
WAVE_FORMAT_PCM = 1
CALLBACK_NULL = 0
WHDR_DONE = 0x00000001


class WAVEFORMATEX(ctypes.Structure):
    _fields_ = [
        ("wFormatTag", wintypes.WORD),
        ("nChannels", wintypes.WORD),
        ("nSamplesPerSec", wintypes.DWORD),
        ("nAvgBytesPerSec", wintypes.DWORD),
        ("nBlockAlign", wintypes.WORD),
        ("wBitsPerSample", wintypes.WORD),
        ("cbSize", wintypes.WORD),
    ]


class WAVEHDR(ctypes.Structure):
    _fields_ = [
        ("lpData", ctypes.c_char_p),
        ("dwBufferLength", wintypes.DWORD),
        ("dwBytesRecorded", wintypes.DWORD),
        ("dwUser", ctypes.c_size_t),
        ("dwFlags", wintypes.DWORD),
        ("dwLoops", wintypes.DWORD),
        ("lpNext", ctypes.c_void_p),
        ("reserved", ctypes.c_size_t),
    ]


winmm.waveInOpen.argtypes = [
    ctypes.POINTER(ctypes.c_void_p),
    wintypes.UINT,
    ctypes.POINTER(WAVEFORMATEX),
    ctypes.c_size_t,
    ctypes.c_size_t,
    wintypes.DWORD,
]
winmm.waveInOpen.restype = wintypes.UINT
winmm.waveInPrepareHeader.argtypes = [ctypes.c_void_p, ctypes.POINTER(WAVEHDR), wintypes.UINT]
winmm.waveInUnprepareHeader.argtypes = [ctypes.c_void_p, ctypes.POINTER(WAVEHDR), wintypes.UINT]
winmm.waveInAddBuffer.argtypes = [ctypes.c_void_p, ctypes.POINTER(WAVEHDR), wintypes.UINT]
winmm.waveInStart.argtypes = [ctypes.c_void_p]
winmm.waveInStop.argtypes = [ctypes.c_void_p]
winmm.waveInReset.argtypes = [ctypes.c_void_p]
winmm.waveInClose.argtypes = [ctypes.c_void_p]
winmm.waveInGetNumDevs.restype = wintypes.UINT


def pcm16_rms(chunk: bytes) -> float:
    """Compute normalized RMS amplitude (0.0..1.0) for 16-bit signed LE PCM."""
    n = len(chunk) // 2
    if n == 0:
        return 0.0
    samples = struct.unpack(f"<{n}h", chunk[: n * 2])
    acc = sum(s * s for s in samples)
    return math.sqrt(acc / n) / 32768.0


def normalize_pcm16(pcm: bytes, target_peak: float = 0.72, max_gain: float = 12.0) -> bytes:
    """Gently boost quiet speech recordings so Parakeet receives clear Mel energy without clipping."""
    n = len(pcm) // 2
    if n == 0:
        return pcm
    samples = struct.unpack(f"<{n}h", pcm[: n * 2])
    peak = max(abs(s) for s in samples)
    if peak < 150:  # Too quiet / pure noise floor — don't amplify
        return pcm
    cur = peak / 32768.0
    if cur >= 0.45:
        return pcm
    gain = min(max_gain, target_peak / cur)
    scaled = [max(-32768, min(32767, int(s * gain))) for s in samples]
    return struct.pack(f"<{n}h", *scaled)


class VoiceListener:
    """Continuous or single-utterance Windows mic capture -> Adaptive VAD -> Hexagon NPU Parakeet STT."""

    SAMPLE_RATE = 16000
    CHUNK_MS = 50
    CHUNK_BYTES = SAMPLE_RATE * 2 * CHUNK_MS // 1000  # 1600 bytes per 50 ms

    def __init__(
        self,
        config: Config,
        stt: Optional[ParakeetSTT] = None,
        on_transcript: Optional[Callable[[str, float], None]] = None,
        on_level: Optional[Callable[[float, bool], None]] = None,
        on_speech_start: Optional[Callable[[], None]] = None,
        on_transcribing: Optional[Callable[[], None]] = None,
    ) -> None:
        self.config = config
        self.stt = stt or ParakeetSTT(config)
        self.on_transcript = on_transcript
        self.on_level = on_level
        self.on_speech_start = on_speech_start
        self.on_transcribing = on_transcribing
        self._stop_evt = threading.Event()
        self._capture_thread: Optional[threading.Thread] = None
        self._stt_thread: Optional[threading.Thread] = None
        self._utt_queue: queue.Queue[Optional[bytes]] = queue.Queue(maxsize=4)
        self._muted = False

    @staticmethod
    def has_microphone() -> bool:
        try:
            return int(winmm.waveInGetNumDevs()) > 0
        except Exception:
            return False

    def set_muted(self, muted: bool) -> None:
        self._muted = muted

    @property
    def is_running(self) -> bool:
        return self._capture_thread is not None and self._capture_thread.is_alive()

    def start(self) -> bool:
        if self.is_running:
            return True
        if not self.has_microphone():
            return False
        self._stop_evt.clear()
        self._utt_queue = queue.Queue(maxsize=4)
        self._stt_thread = threading.Thread(target=self._stt_worker, daemon=True)
        self._stt_thread.start()
        self._capture_thread = threading.Thread(target=self._run_capture_loop, daemon=True)
        self._capture_thread.start()
        return True

    def stop(self) -> None:
        self._stop_evt.set()
        try:
            self._utt_queue.put_nowait(None)
        except Exception:
            pass
        if self._capture_thread is not None:
            self._capture_thread.join(timeout=2.0)
            self._capture_thread = None
        if self._stt_thread is not None:
            self._stt_thread.join(timeout=2.0)
            self._stt_thread = None

    def record_once(self, max_seconds: float = 10.0) -> str:
        """Record a single spoken sentence (adaptive VAD auto-stop) and transcribe via Parakeet."""
        if not self.has_microphone():
            raise RuntimeError("No Windows microphone input device detected.")

        captured = bytearray()

        def _capture_one() -> None:
            self._capture_stream(
                single_utterance=True,
                max_seconds=max_seconds,
                on_utterance=lambda pcm: captured.extend(pcm),
            )

        self._stop_evt.clear()
        t = threading.Thread(target=_capture_one, daemon=True)
        t.start()
        t.join(timeout=max_seconds + 2.0)
        self._stop_evt.set()
        if not captured:
            return ""
        return self.stt.transcribe_pcm16(bytes(captured), self.SAMPLE_RATE)

    def _run_capture_loop(self) -> None:
        def _enqueue(pcm: bytes) -> None:
            try:
                self._utt_queue.put_nowait(pcm)
            except queue.Full:
                # Drop oldest queued utterance so we stay real-time
                try:
                    self._utt_queue.get_nowait()
                    self._utt_queue.put_nowait(pcm)
                except Exception:
                    pass

        self._capture_stream(single_utterance=False, max_seconds=0.0, on_utterance=_enqueue)

    def _stt_worker(self) -> None:
        while not self._stop_evt.is_set():
            try:
                pcm = self._utt_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if pcm is None:
                break
            if self.on_transcribing:
                try:
                    self.on_transcribing()
                except Exception:
                    pass
            t0 = time.perf_counter()
            text = ""
            try:
                text = self.stt.transcribe_pcm16(pcm, self.SAMPLE_RATE)
            except Exception:
                text = ""
            finally:
                dt_ms = (time.perf_counter() - t0) * 1000.0
                if text:
                    wake = (self.config.wake_phrase or "").strip().lower()
                    if wake and text.lower().startswith(wake):
                        text = text[len(wake) :].lstrip(" ,.!?")
                if self.on_transcript:
                    self.on_transcript(text, dt_ms)

    def _capture_stream(
        self,
        single_utterance: bool,
        max_seconds: float,
        on_utterance: Callable[[bytes], None],
    ) -> None:
        hwi = ctypes.c_void_p()
        wfx = WAVEFORMATEX(
            wFormatTag=WAVE_FORMAT_PCM,
            nChannels=1,
            nSamplesPerSec=self.SAMPLE_RATE,
            nAvgBytesPerSec=self.SAMPLE_RATE * 2,
            nBlockAlign=2,
            wBitsPerSample=16,
            cbSize=0,
        )
        res = winmm.waveInOpen(ctypes.byref(hwi), WAVE_MAPPER, ctypes.byref(wfx), 0, 0, CALLBACK_NULL)
        if res != 0 or not hwi.value:
            return

        # 16 × 50 ms = 800 ms ring headroom so zero PCM frames ever drop
        num_bufs = 16
        raw_bufs = [ctypes.create_string_buffer(self.CHUNK_BYTES) for _ in range(num_bufs)]
        hdrs = [WAVEHDR(lpData=ctypes.cast(b, ctypes.c_char_p), dwBufferLength=self.CHUNK_BYTES) for b in raw_bufs]

        for h in hdrs:
            winmm.waveInPrepareHeader(hwi, ctypes.byref(h), ctypes.sizeof(WAVEHDR))
            winmm.waveInAddBuffer(hwi, ctypes.byref(h), ctypes.sizeof(WAVEHDR))

        winmm.waveInStart(hwi)

        pre_chunks = max(4, self.config.vad_pre_buffer_ms // self.CHUNK_MS)
        silence_chunks_needed = max(12, self.config.vad_silence_ms // self.CHUNK_MS)  # >= 600-900 ms
        pre_ring: collections.deque[bytes] = collections.deque(maxlen=pre_chunks)
        speech_buf = bytearray()

        # Adaptive noise floor with start/continue hysteresis (tuned for low-noise laptop mics)
        noise_floor = max(0.0005, self.config.vad_threshold * 0.25)
        in_speech = False
        consecutive_speech = 0
        silent_chunks = 0
        active_speech_chunks = 0
        started_at = time.time()

        try:
            idx = 0
            while not self._stop_evt.is_set():
                if single_utterance and max_seconds > 0 and (time.time() - started_at) > max_seconds:
                    if speech_buf:
                        on_utterance(bytes(speech_buf))
                    break

                h = hdrs[idx]
                if not (h.dwFlags & WHDR_DONE):
                    time.sleep(0.008)
                    continue

                nbytes = int(h.dwBytesRecorded)
                chunk = raw_bufs[idx].raw[:nbytes] if nbytes > 0 else b""
                h.dwFlags &= ~WHDR_DONE
                winmm.waveInAddBuffer(hwi, ctypes.byref(h), ctypes.sizeof(WAVEHDR))
                idx = (idx + 1) % num_bufs

                if self._muted or not chunk:
                    continue

                rms = pcm16_rms(chunk)
                start_thresh = max(self.config.vad_threshold, noise_floor * 3.0)
                cont_thresh = max(self.config.vad_threshold * 0.45, noise_floor * 1.6)

                if not in_speech:
                    # Adapt noise floor slowly during silence
                    if rms < start_thresh:
                        noise_floor = noise_floor * 0.95 + rms * 0.05
                        noise_floor = max(0.0003, min(0.025, noise_floor))
                        consecutive_speech = 0
                        pre_ring.append(chunk)
                    else:
                        consecutive_speech += 1
                        pre_ring.append(chunk)
                        # Trigger speech after 2 chunks (100 ms) or 1 strong chunk (>2x thresh)
                        if consecutive_speech >= 2 or rms >= start_thresh * 2.0:
                            in_speech = True
                            silent_chunks = 0
                            active_speech_chunks = consecutive_speech
                            speech_buf.clear()
                            for prev in pre_ring:
                                speech_buf.extend(prev)
                            if self.on_speech_start:
                                try:
                                    self.on_speech_start()
                                except Exception:
                                    pass
                    if self.on_level:
                        try:
                            self.on_level(rms, in_speech)
                        except Exception:
                            pass
                else:
                    speech_buf.extend(chunk)
                    is_voiced = rms >= cont_thresh
                    if is_voiced:
                        silent_chunks = 0
                        active_speech_chunks += 1
                    else:
                        silent_chunks += 1

                    if self.on_level:
                        try:
                            self.on_level(rms, is_voiced)
                        except Exception:
                            pass

                    # End sentence after `vad_silence_ms` of quiet OR 15 s max utterance
                    if silent_chunks >= silence_chunks_needed or len(speech_buf) > self.SAMPLE_RATE * 2 * 15:
                        utterance = bytes(speech_buf)
                        speech_buf.clear()
                        in_speech = False
                        consecutive_speech = 0
                        silent_chunks = 0
                        voiced = active_speech_chunks
                        active_speech_chunks = 0
                        # Trim excess trailing silence (keep ~250 ms tail so final consonant isn't clipped)
                        tail_keep = self.CHUNK_BYTES * 5
                        if len(utterance) > tail_keep + self.CHUNK_BYTES * (silence_chunks_needed - 5):
                            trim_bytes = self.CHUNK_BYTES * max(0, silence_chunks_needed - 5)
                            utterance = utterance[:-trim_bytes] if trim_bytes < len(utterance) else utterance
                        # Require >= 150 ms of voiced speech so short commands like "open work" always transcribe
                        if voiced >= 3 and len(utterance) >= self.SAMPLE_RATE * 2 // 4:
                            on_utterance(utterance)
                            if single_utterance:
                                break
        finally:
            try:
                winmm.waveInStop(hwi)
                winmm.waveInReset(hwi)
                for h in hdrs:
                    winmm.waveInUnprepareHeader(hwi, ctypes.byref(h), ctypes.sizeof(WAVEHDR))
                winmm.waveInClose(hwi)
            except Exception:
                pass

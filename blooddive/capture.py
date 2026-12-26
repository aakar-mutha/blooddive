"""Pure-ctypes GDI screen capture (PNG encoder with stdlib zlib) + Windows native WinRT OCR."""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import struct
import subprocess
import tempfile
import zlib
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .types import Rect

user32 = ctypes.windll.user32
gdi32 = ctypes.windll.gdi32

user32.GetDC.argtypes = [wintypes.HWND]
user32.GetDC.restype = wintypes.HDC
user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
user32.ReleaseDC.restype = ctypes.c_int
gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
gdi32.CreateCompatibleDC.restype = wintypes.HDC
gdi32.CreateCompatibleBitmap.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
gdi32.CreateCompatibleBitmap.restype = wintypes.HBITMAP
gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
gdi32.SelectObject.restype = wintypes.HGDIOBJ
gdi32.BitBlt.argtypes = [
    wintypes.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    wintypes.HDC, ctypes.c_int, ctypes.c_int, wintypes.DWORD,
]
gdi32.BitBlt.restype = wintypes.BOOL
gdi32.SetStretchBltMode.argtypes = [wintypes.HDC, ctypes.c_int]
gdi32.SetStretchBltMode.restype = ctypes.c_int
gdi32.SetBrushOrgEx.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
gdi32.SetBrushOrgEx.restype = wintypes.BOOL
gdi32.StretchBlt.argtypes = [
    wintypes.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    wintypes.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    wintypes.DWORD,
]
gdi32.StretchBlt.restype = wintypes.BOOL
gdi32.GetDIBits.argtypes = [
    wintypes.HDC, wintypes.HBITMAP, wintypes.UINT, wintypes.UINT,
    ctypes.c_void_p, ctypes.c_void_p, wintypes.UINT,
]
gdi32.GetDIBits.restype = ctypes.c_int
gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
gdi32.DeleteObject.restype = wintypes.BOOL
gdi32.DeleteDC.argtypes = [wintypes.HDC]
gdi32.DeleteDC.restype = wintypes.BOOL

SRCCOPY = 0x00CC0020
CAPTUREBLT = 0x40000000
HALFTONE = 4
BI_RGB = 0
DIB_RGB_COLORS = 0


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class BITMAPINFO(ctypes.Structure):
    _fields_ = [
        ("bmiHeader", BITMAPINFOHEADER),
        ("bmiColors", wintypes.DWORD * 3),
    ]


def _encode_png_rgb(width: int, height: int, rgb_bytes: bytes) -> bytes:
    """Minimal RFC 2083 PNG encoder using Python stdlib zlib (zero Pillow dependency)."""
    stride = width * 3
    raw = bytearray()
    for y in range(height):
        raw.append(0)  # Filter type 0 (None)
        start = y * stride
        raw.extend(rgb_bytes[start : start + stride])

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    compressed = zlib.compress(bytes(raw), level=3)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", compressed)
        + chunk(b"IEND", b"")
    )


@dataclass
class CaptureResult:
    png_bytes: bytes
    rect: Rect
    sha256: str


@dataclass
class RgbCaptureResult:
    rgb_bytes: bytes
    width: int
    height: int
    source_rect: Rect
    sha256: str


def compute_vision_dims(src_w: int, src_h: int, max_tokens: int = 160) -> tuple[int, int]:
    """Compute vision-encoder (width, height) preserving aspect ratio.

    Both dimensions are snapped to multiples of 32 (>= 64), and the grid
    token count `(w // 32) * (h // 32)` is guaranteed to be `<= max_tokens`.
    """
    sw = max(1, int(src_w))
    sh = max(1, int(src_h))
    budget = max(4, int(max_tokens))

    # Avoid unnecessary upscaling when the source region already fits within budget.
    nat_bw = max(2, int(round(sw / 32.0)))
    nat_bh = max(2, int(round(sh / 32.0)))
    if nat_bw * nat_bh <= budget:
        return (nat_bw * 32, nat_bh * 32)

    aspect = sw / sh
    max_side = budget // 2
    bw_ideal = math.sqrt(budget * aspect)
    bh_ideal = math.sqrt(budget / aspect)

    candidates: set[tuple[int, int]] = set()
    bw_center = max(2, min(max_side, int(round(bw_ideal))))
    for bw in range(max(2, bw_center - 4), min(max_side, bw_center + 4) + 1):
        max_bh_for_bw = budget // bw
        if max_bh_for_bw < 2:
            continue
        bh_raw = bw / aspect
        for bh in (
            max(2, min(max_bh_for_bw, int(math.floor(bh_raw)))),
            max(2, min(max_bh_for_bw, int(round(bh_raw)))),
            max(2, min(max_bh_for_bw, int(math.ceil(bh_raw)))),
        ):
            if 2 <= bh <= max_bh_for_bw:
                candidates.add((bw, bh))

    bh_center = max(2, min(max_side, int(round(bh_ideal))))
    for bh in range(max(2, bh_center - 4), min(max_side, bh_center + 4) + 1):
        max_bw_for_bh = budget // bh
        if max_bw_for_bh < 2:
            continue
        bw_raw = bh * aspect
        for bw in (
            max(2, min(max_bw_for_bh, int(math.floor(bw_raw)))),
            max(2, min(max_bw_for_bh, int(round(bw_raw)))),
            max(2, min(max_bw_for_bh, int(math.ceil(bw_raw)))),
        ):
            if 2 <= bw <= max_bw_for_bh:
                candidates.add((bw, bh))

    if not candidates:
        candidates.add((2, 2))

    def _loss(pair: tuple[int, int]) -> tuple[float, int]:
        bw, bh = pair
        aspect_err = abs(math.log((bw / bh) / aspect))
        util_pen = 1.0 - (bw * bh) / float(budget)
        return (aspect_err * 3.0 + util_pen, -(bw * bh))

    best_bw, best_bh = min(candidates, key=_loss)
    return (best_bw * 32, best_bh * 32)


def rgb_frame_mad(a: bytes, b: bytes, stride: int = 16) -> float:
    """Fast sampled mean absolute RGB difference (0.0..255.0) between two equal-sized RGB buffers."""
    if not a or not b or len(a) != len(b):
        return 255.0
    step = max(1, int(stride))
    sa = a[::step]
    sb = b[::step]
    if not sa:
        return 255.0
    total = 0
    for x, y in zip(sa, sb):
        total += x - y if x >= y else y - x
    return total / len(sa)


def capture_rect_rgb_fixed(
    rect: Optional[Rect] = None,
    dst_w: int = 96,
    dst_h: int = 64,
) -> RgbCaptureResult:
    """Capture a screen rectangle and downscale to exact (dst_w, dst_h) packed RGB24 via Win32 GDI StretchBlt."""
    if rect is None or not rect.is_valid:
        w = user32.GetSystemMetrics(0)
        h = user32.GetSystemMetrics(1)
        rect = Rect(0, 0, w, h)

    x, y, src_w, src_h = rect.x, rect.y, rect.width, rect.height
    dst_w = max(1, int(dst_w))
    dst_h = max(1, int(dst_h))

    hdc_screen = user32.GetDC(0)
    hdc_mem = gdi32.CreateCompatibleDC(hdc_screen)
    hbmp = gdi32.CreateCompatibleBitmap(hdc_screen, dst_w, dst_h)
    old_obj = gdi32.SelectObject(hdc_mem, hbmp)

    try:
        gdi32.SetStretchBltMode(hdc_mem, HALFTONE)
        gdi32.SetBrushOrgEx(hdc_mem, 0, 0, None)
        gdi32.StretchBlt(
            hdc_mem, 0, 0, dst_w, dst_h,
            hdc_screen, x, y, src_w, src_h,
            SRCCOPY | CAPTUREBLT,
        )

        bmi = BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = dst_w
        bmi.bmiHeader.biHeight = -dst_h  # top-down DIB
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = BI_RGB

        buf_size = dst_w * dst_h * 4
        bgra = ctypes.create_string_buffer(buf_size)
        gdi32.GetDIBits(hdc_mem, hbmp, 0, dst_h, bgra, ctypes.byref(bmi), DIB_RGB_COLORS)

        raw = bgra.raw
        rgb = bytearray(dst_w * dst_h * 3)
        rgb[0::3] = raw[2::4]
        rgb[1::3] = raw[1::4]
        rgb[2::3] = raw[0::4]
        rgb_bytes = bytes(rgb)
        digest = hashlib.sha256(rgb_bytes).hexdigest()[:16]
        return RgbCaptureResult(
            rgb_bytes=rgb_bytes,
            width=dst_w,
            height=dst_h,
            source_rect=rect,
            sha256=digest,
        )
    finally:
        gdi32.SelectObject(hdc_mem, old_obj)
        gdi32.DeleteObject(hbmp)
        gdi32.DeleteDC(hdc_mem)
        user32.ReleaseDC(0, hdc_screen)


def capture_rect_rgb_scaled(rect: Optional[Rect] = None, max_tokens: int = 160) -> RgbCaptureResult:
    """Capture a screen rectangle and downscale to packed RGB24 via pure Win32 GDI StretchBlt (HALFTONE)."""
    if rect is None or not rect.is_valid:
        w = user32.GetSystemMetrics(0)
        h = user32.GetSystemMetrics(1)
        rect = Rect(0, 0, w, h)

    dst_w, dst_h = compute_vision_dims(rect.width, rect.height, max_tokens=max_tokens)
    return capture_rect_rgb_fixed(rect, dst_w, dst_h)


def capture_rect_png(rect: Optional[Rect] = None) -> CaptureResult:
    """Capture a screen rectangle (or primary display if None) to PNG bytes via GDI BitBlt."""
    if rect is None or not rect.is_valid:
        w = user32.GetSystemMetrics(0)
        h = user32.GetSystemMetrics(1)
        rect = Rect(0, 0, w, h)

    x, y, width, height = rect.x, rect.y, rect.width, rect.height
    hdc_screen = user32.GetDC(0)
    hdc_mem = gdi32.CreateCompatibleDC(hdc_screen)
    hbmp = gdi32.CreateCompatibleBitmap(hdc_screen, width, height)
    old_obj = gdi32.SelectObject(hdc_mem, hbmp)

    try:
        gdi32.BitBlt(hdc_mem, 0, 0, width, height, hdc_screen, x, y, SRCCOPY | CAPTUREBLT)

        bmi = BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = width
        bmi.bmiHeader.biHeight = -height  # top-down DIB
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = BI_RGB

        buf_size = width * height * 4
        bgra = ctypes.create_string_buffer(buf_size)
        gdi32.GetDIBits(hdc_mem, hbmp, 0, height, bgra, ctypes.byref(bmi), DIB_RGB_COLORS)

        raw = bgra.raw
        # Convert BGRA -> RGB efficiently using slice assignment
        rgb = bytearray(width * height * 3)
        rgb[0::3] = raw[2::4]
        rgb[1::3] = raw[1::4]
        rgb[2::3] = raw[0::4]
        png = _encode_png_rgb(width, height, bytes(rgb))
        digest = hashlib.sha256(png).hexdigest()[:16]
        return CaptureResult(png_bytes=png, rect=rect, sha256=digest)
    finally:
        gdi32.SelectObject(hdc_mem, old_obj)
        gdi32.DeleteObject(hbmp)
        gdi32.DeleteDC(hdc_mem)
        user32.ReleaseDC(0, hdc_screen)


@dataclass
class OcrLine:
    text: str
    rect: Rect


# PowerShell WinRT Windows.Media.Ocr helper (100% on-device Windows OCR)
_WINRT_OCR_SCRIPT = r"""
param([string]$ImgPath)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
[void][Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime]
[void][Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
[void][Windows.Media.Ocr.OcrEngine, Windows.Media.Ocr, ContentType=WindowsRuntime]

$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]
function Await($op, $resultType) {
    $t = $asTaskGeneric.MakeGenericMethod($resultType).Invoke($null, @($op))
    $t.Wait() | Out-Null
    return $t.Result
}

$file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($ImgPath)) ([Windows.Storage.StorageFile])
$stream = Await ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
$decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
$bmp = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
if (-not $engine) {
    $lang = [Windows.Globalization.Language]::new('en-US')
    $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($lang)
}
$result = Await ($engine.RecognizeAsync($bmp)) ([Windows.Media.Ocr.OcrResult])
$lines = @()
foreach ($line in $result.Lines) {
    $minX = 1e9; $minY = 1e9; $maxX = 0; $maxY = 0
    foreach ($w in $line.Words) {
        $r = $w.BoundingRect
        if ($r.X -lt $minX) { $minX = $r.X }
        if ($r.Y -lt $minY) { $minY = $r.Y }
        if (($r.X + $r.Width) -gt $maxX) { $maxX = $r.X + $r.Width }
        if (($r.Y + $r.Height) -gt $maxY) { $maxY = $r.Y + $r.Height }
    }
    if ($maxX -gt $minX -and $maxY -gt $minY) {
        $lines += @{
            text = $line.Text
            x = [int]$minX
            y = [int]$minY
            w = [int]($maxX - $minX)
            h = [int]($maxY - $minY)
        }
    }
}
$lines | ConvertTo-Json -Compress
"""


class OcrCache:
    """SHA-256 keyed cache for Windows on-device OCR results."""

    def __init__(self, max_entries: int = 16) -> None:
        self._cache: dict[str, list[OcrLine]] = {}
        self._max_entries = max_entries

    def recognize(self, capture: CaptureResult, timeout_s: float = 6.0) -> list[OcrLine]:
        if capture.sha256 in self._cache:
            return self._cache[capture.sha256]

        tmp = Path(tempfile.gettempdir()) / f"blooddive_ocr_{capture.sha256}.png"
        try:
            tmp.write_bytes(capture.png_bytes)
            proc = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-NonInteractive",
                    "-Command",
                    _WINRT_OCR_SCRIPT,
                    "-ImgPath",
                    str(tmp),
                ],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            if proc.returncode != 0 or not proc.stdout.strip():
                return []
            raw = json.loads(proc.stdout.strip())
            if isinstance(raw, dict):
                raw = [raw]
            lines: list[OcrLine] = []
            ox, oy = capture.rect.x, capture.rect.y
            for item in raw:
                lines.append(
                    OcrLine(
                        text=str(item.get("text", "")),
                        rect=Rect(
                            x=ox + int(item.get("x", 0)),
                            y=oy + int(item.get("y", 0)),
                            width=int(item.get("w", 0)),
                            height=int(item.get("h", 0)),
                        ),
                    )
                )
            if len(self._cache) >= self._max_entries:
                self._cache.pop(next(iter(self._cache)))
            self._cache[capture.sha256] = lines
            return lines
        except Exception:
            return []
        finally:
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass


OCR_CACHE = OcrCache()

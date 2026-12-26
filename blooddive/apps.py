"""Windows application discovery index: Start Menu shortcuts, built-in Windows apps, Store/AppX aliases, and PATH."""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class AppEntry:
    name: str
    launch: str                      # Executable path, URI protocol, or AppUserModelID
    kind: str = "exe"                # "exe" | "shortcut" | "uri" | "uwp"
    aliases: tuple[str, ...] = ()


# Built-in Windows apps, UWP URI schemes, and everyday aliases
BUILTIN_APPS: list[AppEntry] = [
    AppEntry("Calculator", "calc.exe", "exe", ("calc", "calculator")),
    AppEntry("Notepad", "notepad.exe", "exe", ("notepad", "notes", "text editor")),
    AppEntry("Paint", "mspaint.exe", "exe", ("paint", "mspaint", "draw")),
    AppEntry("File Explorer", "explorer.exe", "exe", ("explorer", "file explorer", "files", "finder")),
    AppEntry("Microsoft Edge", "msedge.exe", "exe", ("edge", "microsoft edge", "browser", "safari")),
    AppEntry("Google Chrome", "chrome.exe", "exe", ("chrome", "google chrome")),
    AppEntry("Firefox", "firefox.exe", "exe", ("firefox", "mozilla firefox")),
    AppEntry("Settings", "ms-settings:", "uri", ("settings", "system settings", "preferences", "system preferences")),
    AppEntry("Clock", "ms-clock:", "uri", ("clock", "timer", "alarm", "stopwatch")),
    AppEntry("Calendar", "outlookcal:", "uri", ("calendar", "outlook calendar")),
    AppEntry("Mail", "mailto:", "uri", ("mail", "email", "outlook")),
    AppEntry("Maps", "bingmaps:", "uri", ("maps", "bing maps")),
    AppEntry("Camera", "microsoft.windows.camera:", "uri", ("camera", "webcam")),
    AppEntry("Photos", "ms-photos:", "uri", ("photos", "gallery", "pictures")),
    AppEntry("Microsoft Store", "ms-windows-store:", "uri", ("store", "microsoft store", "app store")),
    AppEntry("Snipping Tool", "ms-screenclip:", "uri", ("snipping tool", "screenshot", "snip")),
    AppEntry("Task Manager", "taskmgr.exe", "exe", ("task manager", "activity monitor")),
    AppEntry("Control Panel", "control.exe", "exe", ("control panel",)),
    AppEntry("Windows Terminal", "wt.exe", "exe", ("terminal", "windows terminal", "wt")),
    AppEntry("PowerShell", "powershell.exe", "exe", ("powershell", "pwsh")),
    AppEntry("Command Prompt", "cmd.exe", "exe", ("cmd", "command prompt")),
    AppEntry("Visual Studio Code", "code", "exe", ("vs code", "vscode", "code", "visual studio code")),
    AppEntry("WordPad", "write.exe", "exe", ("wordpad",)),
    AppEntry("Sound Recorder", "ms-callrecording:", "uri", ("voice recorder", "sound recorder")),
    AppEntry("Xbox", "xbox:", "uri", ("xbox",)),
    AppEntry("Weather", "bingweather:", "uri", ("weather",)),
    AppEntry("Spotify", "spotify:", "uri", ("spotify", "music")),
    AppEntry("Discord", "discord:", "uri", ("discord",)),
    AppEntry("Slack", "slack:", "uri", ("slack",)),
    AppEntry("WhatsApp", "whatsapp:", "uri", ("whatsapp",)),
    AppEntry("Microsoft Teams", "msteams:", "uri", ("teams", "microsoft teams")),
]


class AppIndex:
    """Fast local index of installed Windows apps (built-ins + Start Menu `.lnk` shortcuts)."""

    def __init__(self) -> None:
        self._entries: list[AppEntry] = []
        self._by_key: dict[str, AppEntry] = {}
        self._loaded = False

    def load(self) -> None:
        if self._loaded:
            return
        self._entries = list(BUILTIN_APPS)
        for entry in BUILTIN_APPS:
            self._register(entry)
        self._scan_start_menu()
        self._loaded = True

    def _register(self, entry: AppEntry) -> None:
        self._by_key.setdefault(entry.name.lower(), entry)
        for alias in entry.aliases:
            self._by_key.setdefault(alias.lower(), entry)

    def _scan_start_menu(self) -> None:
        roots = [
            Path(os.environ.get("ProgramData", r"C:\ProgramData"))
            / "Microsoft" / "Windows" / "Start Menu" / "Programs",
            Path(os.environ.get("APPDATA", ""))
            / "Microsoft" / "Windows" / "Start Menu" / "Programs",
        ]
        for root in roots:
            if not root.exists():
                continue
            try:
                for lnk in root.rglob("*.lnk"):
                    stem = lnk.stem.strip()
                    low = stem.lower()
                    if not stem or "uninstall" in low or "readme" in low or "help" in low:
                        continue
                    entry = AppEntry(name=stem, launch=str(lnk), kind="shortcut", aliases=(low,))
                    self._entries.append(entry)
                    self._by_key.setdefault(low, entry)
            except Exception:
                continue

    def resolve(self, query: str) -> Optional[AppEntry]:
        self.load()
        q = query.strip().lower()
        for prefix in ("the ", "app ", "application ", "program "):
            if q.startswith(prefix):
                q = q[len(prefix):].strip()
        if not q:
            return None
        # 1. Exact alias or name match
        if q in self._by_key:
            return self._by_key[q]
        # 2. Prefix / substring match (prefer shortest exact-word match)
        best: Optional[tuple[int, AppEntry]] = None
        for key, entry in self._by_key.items():
            if key == q:
                return entry
            if key.startswith(q) or q in key.split():
                score = len(key) - len(q)
                if best is None or score < best[0]:
                    best = (score, entry)
        return best[1] if best else None

    def launch(self, entry: AppEntry) -> bool:
        try:
            if entry.kind in ("uri", "shortcut"):
                os.startfile(entry.launch)  # type: ignore[attr-defined]
                return True
            subprocess.Popen(
                [entry.launch],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP,
            )
            return True
        except Exception:
            try:
                os.startfile(entry.launch)  # type: ignore[attr-defined]
                return True
            except Exception:
                return False

    def list_apps(self) -> list[AppEntry]:
        self.load()
        return list(self._entries)


APP_INDEX = AppIndex()

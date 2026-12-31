"""Core data models, configuration, per-app permission policy, and local JSONL audit logging."""

from __future__ import annotations

import json
import os
import time
import urllib.parse
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Literal, Optional


# ---------------------------------------------------------------------------
# Workspace & Default Paths
# ---------------------------------------------------------------------------

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent
NPU_ROOT = PROJECT_ROOT.parent

DEFAULT_BLOOD_NPU_DIR = NPU_ROOT / "blood-npu"
DEFAULT_MODELS_DIR = NPU_ROOT / "models"
DEFAULT_QWEN35_EXE = DEFAULT_BLOOD_NPU_DIR / "qwen35" / "qwen35.exe"
DEFAULT_QWEN35_MODEL = DEFAULT_MODELS_DIR / "Uni-Merge-Qwen3.5-0.8B"
DEFAULT_GEMMA4_EXE = DEFAULT_BLOOD_NPU_DIR / "gemma4" / "gemma4.exe"
DEFAULT_DORY2_EXE = DEFAULT_BLOOD_NPU_DIR / "dory2" / "dory2.exe"
DEFAULT_DORY2_MODEL = DEFAULT_MODELS_DIR / "Dory2.0-4B" / "Dory2.0-4B-Q8_0.gguf"
DEFAULT_PARAKEET_EXE = DEFAULT_BLOOD_NPU_DIR / "parakeet" / "parakeet.exe"
DEFAULT_PARAKEET_MODEL = (
    Path(os.environ.get("USERPROFILE", str(Path.home())))
    / ".t3"
    / "userdata"
    / "speech"
    / "models"
    / "parakeet-unified-en-0.6b-Q8_0.gguf"
)
DEFAULT_BLOOD_INFER_EXE = DEFAULT_BLOOD_NPU_DIR / "blood_infer" / "blood_infer.exe"
DEFAULT_GEMMA4_MODEL_ID = "google/gemma-4-E2B-it-qat-mobile-transformers"
DEFAULT_GEMMA4_LOCAL_DIR = DEFAULT_MODELS_DIR / "gemma-4-E2B-it-qat-mobile-transformers"
DEFAULT_DSP_DIR = DEFAULT_BLOOD_NPU_DIR / "dsp_hmx" / "build"
DEFAULT_DATA_DIR = PROJECT_ROOT / ".blooddive"


# ---------------------------------------------------------------------------
# UI & Action Types
# ---------------------------------------------------------------------------

class Route(str, Enum):
    CLICK = "click"
    PRESS = "press"
    TYPE = "type"
    SCROLL = "scroll"
    OPEN = "open"
    ANSWER = "answer"
    DECLINE = "decline"
    ASK = "ask"


class ActionKind(str, Enum):
    CLICK = "click"
    DOUBLE_CLICK = "double_click"
    RIGHT_CLICK = "right_click"
    CLICK_POINT = "click_point"
    PRESS = "press"
    TYPE = "type"
    SCROLL = "scroll"
    OPEN_APP = "open_app"
    OPEN_URL = "open_url"
    CLOSE_WINDOW = "close_window"
    QUIT_APP = "quit_app"
    WINDOW_SNAP = "window_snap"
    POINT = "point"
    HIGHLIGHT = "highlight"
    ANSWER = "answer"
    ASK = "ask"
    DECLINE = "decline"
    STOP = "stop"
    WAIT = "wait"                   # Give a loading page or app a moment, then re-observe
    DONE = "done"                   # Multi-step goal verified complete on screen


class AppPolicy(str, Enum):
    ASK_PER_APP = "ask_per_app"       # Default: ask before first action in each app
    JUST_SHOW_ME = "just_show_me"     # Tutor/Skydive annotation mode: highlight only, never click/type
    ALLOW_ALL = "allow_all"           # Allow routine actions in all non-blocked apps (still confirms irreversible)


class ApprovalChoice(str, Enum):
    ALLOW_ONCE = "allow_once"
    ALWAYS_ALLOW = "always_allow"
    JUST_SHOW_ME = "just_show_me"
    DENY = "deny"


@dataclass
class Rect:
    x: int
    y: int
    width: int
    height: int

    @property
    def cx(self) -> int:
        return self.x + self.width // 2

    @property
    def cy(self) -> int:
        return self.y + self.height // 2

    @property
    def right(self) -> int:
        return self.x + self.width

    @property
    def bottom(self) -> int:
        return self.y + self.height

    @property
    def is_valid(self) -> bool:
        return self.width > 0 and self.height > 0

    def contains(self, px: int, py: int) -> bool:
        return self.x <= px <= self.right and self.y <= py <= self.bottom


@dataclass
class UIElement:
    id: str                         # Short stable ID within snapshot: "e1", "e2", ...
    role: str                       # Normalized role: "Button", "Edit", "Hyperlink", "MenuItem", "TabItem", ...
    label: str                      # Visible accessible name
    rect: Rect
    value: str = ""                 # Current text value / toggle state if applicable
    automation_id: str = ""
    class_name: str = ""
    is_enabled: bool = True
    is_offscreen: bool = False
    has_focus: bool = False
    is_password: bool = False
    depth: int = 0
    control_type_id: int = 0
    parent_label: str = ""
    # Raw COM pointer or native handle (never serialized)
    _runtime_id: tuple[int, ...] = field(default_factory=tuple, repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "role": self.role,
            "label": self.label,
            "rect": asdict(self.rect),
            "value": self.value,
            "automation_id": self.automation_id,
            "is_enabled": self.is_enabled,
            "has_focus": self.has_focus,
            "is_password": self.is_password,
            "parent_label": self.parent_label,
        }


@dataclass
class ScreenSnapshot:
    hwnd: int
    window_title: str
    app_name: str                   # Process name without .exe, e.g. "msedge", "notepad"
    process_id: int
    window_rect: Rect
    elements: list[UIElement] = field(default_factory=list)
    focused: Optional[UIElement] = None
    dialog_text: str = ""
    captured_at: float = field(default_factory=time.time)
    walk_ms: float = 0.0
    from_cache: bool = False
    is_uac_or_secure: bool = False

    def element_by_id(self, elem_id: str) -> Optional[UIElement]:
        for el in self.elements:
            if el.id == elem_id:
                return el
        return None

    def to_text(self, max_items: int = 80) -> str:
        lines = [
            f"App: {self.app_name} | Window: {self.window_title!r} | PID: {self.process_id} | Elements: {len(self.elements)} ({self.walk_ms:.1f} ms)"
        ]
        for el in self.elements[:max_items]:
            val = f" val={el.value[:30]!r}" if el.value else ""
            foc = " *focused*" if el.has_focus else ""
            pwd = " [SECRET]" if el.is_password else ""
            lines.append(
                f"  [{el.id}] {el.role} {el.label!r}{val}{foc}{pwd} @({el.rect.cx},{el.rect.cy} {el.rect.width}x{el.rect.height})"
            )
        if len(self.elements) > max_items:
            lines.append(f"  ... ({len(self.elements) - max_items} more elements)")
        return "\n".join(lines)


@dataclass
class ProposedAction:
    kind: ActionKind
    description: str
    stage: str = "instant"          # "instant", "router", "element", "ocr", "vision", "planner"
    confidence: float = 1.0
    needs_confirmation: bool = False
    confirmation_reason: str = ""
    element: Optional[UIElement] = None
    x: Optional[int] = None
    y: Optional[int] = None
    keys: list[str] = field(default_factory=list)   # e.g. ["ctrl", "t"]
    text: str = ""                  # Text to type, answer text, or ask/decline message
    direction: str = ""             # "up" | "down" | "left" | "right"
    amount: int = 3                 # Scroll notches or snap side
    target_app: str = ""            # App name / path or URL
    latency_ms: float = 0.0
    remainder: str = ""             # Remaining sub-task for compound requests
    thought: str = ""               # Brief model reasoning before acting
    done: bool = True               # False when the goal still needs further steps after this action
    tool_name: str = ""             # Native tool the model called, echoed in its `<|tool_response>`

    def target_point(self) -> Optional[tuple[int, int]]:
        if self.x is not None and self.y is not None:
            return (self.x, self.y)
        if self.element is not None and self.element.rect.is_valid:
            return (self.element.rect.cx, self.element.rect.cy)
        return None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "kind": self.kind.value,
            "description": self.description,
            "stage": self.stage,
            "confidence": round(self.confidence, 4),
            "needs_confirmation": self.needs_confirmation,
            "confirmation_reason": self.confirmation_reason,
            "latency_ms": round(self.latency_ms, 2),
        }
        if self.element is not None:
            d["element"] = self.element.to_dict()
        if self.x is not None and self.y is not None:
            d["point"] = {"x": self.x, "y": self.y}
        if self.keys:
            d["keys"] = self.keys
        if self.text:
            d["text"] = self.text
        if self.direction:
            d["direction"] = self.direction
            d["amount"] = self.amount
        if self.target_app:
            d["target_app"] = self.target_app
        if self.remainder:
            d["remainder"] = self.remainder
        if self.thought:
            d["thought"] = self.thought
        if not self.done:
            d["done"] = False
        if self.tool_name:
            d["tool_name"] = self.tool_name
        return d


@dataclass
class StepRecord:
    """One executed step of a multi-step goal, fed back to the model on the next step."""

    step: int
    action_kind: str
    description: str
    thought: str = ""
    result: str = ""
    app_name: str = ""
    window_title: str = ""
    screen_sig: str = ""            # `screen_signature` of the screen the action was decided on
    tool_name: str = ""             # `ProposedAction.tool_name`


# ---------------------------------------------------------------------------
# Configuration & Loopback Enforcement
# ---------------------------------------------------------------------------

def is_loopback_url(url: str) -> bool:
    """Enforce Skyfall's local-only guarantee: reject any non-loopback inference URL."""
    if not url:
        return True
    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1")


@dataclass
class Config:
    # Model backend: "qwen35" (warm blood-npu qwen35.exe on Hexagon HMX NPU),
    #                "dory2"  (warm blood-npu dory2.exe Dory2.0-4B on CPU+GPU+Hexagon NPU),
    #                "blood_http" (local blood_infer.exe HTTP server),
    #                "gemma4" (warm blood-npu gemma4.exe on Hexagon HMX NPU; "gemma4_hf" until it is built),
    #                "gemma4_hf" (HuggingFace transformers google/gemma-4-E2B-it-qat-mobile-transformers)
    model_backend: Literal["qwen35", "dory2", "blood_http", "gemma4", "gemma4_hf"] = "qwen35"
    npu_backend: Literal["tri", "cpu"] = "tri"
    qwen35_exe: str = str(DEFAULT_QWEN35_EXE)
    qwen35_model: str = str(DEFAULT_QWEN35_MODEL)
    dory2_exe: str = str(DEFAULT_DORY2_EXE)
    dory2_model: str = str(DEFAULT_DORY2_MODEL)
    dory2_loops: int = 1
    blood_http_url: str = "http://127.0.0.1:8080"
    blood_http_model: str = "uni-merge-qwen3.5-0.8b"
    gemma4_model: str = DEFAULT_GEMMA4_MODEL_ID
    gemma4_local_dir: str = str(DEFAULT_GEMMA4_LOCAL_DIR)
    gemma4_exe: str = str(DEFAULT_GEMMA4_EXE)
    gemma4_vision_tokens: int = 140         # Per-image soft token budget (`--vision-tokens`); 0 = engine default
    dsp_dir: str = str(DEFAULT_DSP_DIR)

    # Voice backend (blood-npu Parakeet fused HMX + 4x HVX NPU)
    parakeet_exe: str = str(DEFAULT_PARAKEET_EXE)
    parakeet_model: str = str(DEFAULT_PARAKEET_MODEL)
    parakeet_backend: Literal["npu", "tri", "cpu"] = "npu"
    voice_enabled: bool = True
    wake_phrase: str = "hey blooddive"
    vad_silence_ms: int = 900
    vad_pre_buffer_ms: int = 600
    vad_threshold: float = 0.004

    # Safety & Permissions
    policy: AppPolicy = AppPolicy.ASK_PER_APP
    always_allowed_apps: list[str] = field(default_factory=list)
    blocked_apps: list[str] = field(
        default_factory=lambda: [
            "keepass", "keepassxc", "1password", "bitwarden", "dashlane",
            "credentialuibroker", "consent", "logonui", "lockapp",
        ]
    )
    confirm_routine_actions: bool = False
    confirm_app_switches: bool = False
    enable_multi_step: bool = True          # Observe -> reason -> act -> verify until the goal is done
    max_steps_per_task: int = 15
    enable_decision_readout: bool = True    # Use single-pass logit scoring over unambiguous option codes
    force_decision_readout: bool = False    # Force decision readout even on native-tool backends (gemma4)
    decision_escalation_backend: Literal["none", "dory2", "gemma4"] = "none"
    decision_escalation_loops: int = 4      # Loop depth when escalating low-confidence steps to Dory2.0-4B
    decision_confidence_threshold: float = 0.50  # Escalate when primary top-1 prob < threshold
    decision_margin_threshold: float = 0.70      # Escalate when top1-top2 logit margin < threshold (catches 54/46 binary coin flips!)
    decision_abstain_threshold: float = 0.45     # Refuse blind clicks when prob < threshold (no escalator)
    decision_confirm_threshold: float = 0.70     # Ask confirmation when prob is moderate
    route_threshold: float = 0.70
    element_threshold: float = 0.75
    consistency_check: bool = True
    enable_ocr_fallback: bool = True
    enable_vision_in_llm: bool = True
    enable_vision_fallback: bool = True
    enable_persistent_stream: bool = True   # Persistent KV/DeltaNet state + delta frame/event ingestion on change
    enable_background_stream: bool = False  # Optional continuous background pixel poller (off by default; delta-on-change used instead)
    stream_hz: float = 1.0                  # Poll rate when optional background poller is enabled
    stream_diff_threshold: float = 8.0      # Mean abs RGB diff (0..255) to treat a frame as changed delta
    stream_min_ingest_s: float = 0.75       # Minimum interval between window-change delta ingests
    stream_frame_tokens: int = 96           # Compact keyframe token budget (~384x256) so ~50+ keyframes fit in 8K ctx
    qwen35_ctx: int = 8192                  # 8K Q8 KV cache (~50 MB) for persistent multi-frame history
    log_actions: bool = True
    data_dir: str = str(DEFAULT_DATA_DIR)

    # UI & Overlay
    cursor_style: Literal["tag", "ring", "glow"] = "tag"
    accent_color: str = "#E11D48"   # Crimson bloodDive accent
    glide_cursor: bool = True
    hotkey_summon: str = "ctrl+space"
    hotkey_voice: str = "alt+shift+space"

    def validate(self) -> None:
        if not is_loopback_url(self.blood_http_url):
            raise ValueError(
                f"Refusing non-loopback inference endpoint {self.blood_http_url!r}: "
                "bloodDive is strictly local-first."
            )

    @property
    def config_path(self) -> Path:
        return Path(self.data_dir) / "config.json"

    @property
    def audit_log_path(self) -> Path:
        return Path(self.data_dir) / "actions.jsonl"

    def save(self) -> None:
        self.validate()
        p = self.config_path
        p.parent.mkdir(parents=True, exist_ok=True)
        raw = asdict(self)
        raw["policy"] = self.policy.value
        p.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, data_dir: Optional[str] = None) -> "Config":
        cfg = cls(data_dir=data_dir or str(DEFAULT_DATA_DIR))
        p = cfg.config_path
        if p.exists():
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                for k, v in raw.items():
                    if not hasattr(cfg, k):
                        continue
                    if k == "policy":
                        setattr(cfg, k, AppPolicy(v))
                    else:
                        setattr(cfg, k, v)
            except Exception:
                pass
        cfg.validate()
        return cfg

    def is_app_blocked(self, app_name: str) -> bool:
        low = (app_name or "").lower().removesuffix(".exe")
        return any(b.lower() == low for b in self.blocked_apps)

    def is_app_always_allowed(self, app_name: str) -> bool:
        low = (app_name or "").lower().removesuffix(".exe")
        return any(a.lower() == low for a in self.always_allowed_apps)

    def allow_app_always(self, app_name: str) -> None:
        low = (app_name or "").lower().removesuffix(".exe")
        if low and not self.is_app_always_allowed(low) and not self.is_app_blocked(low):
            self.always_allowed_apps.append(low)
            self.save()


class AuditLogger:
    """Append-only local JSONL action log stored under `.blooddive/actions.jsonl`."""

    def __init__(self, config: Config):
        self.config = config

    def record(
        self,
        event: str,
        task: str = "",
        app_name: str = "",
        window_title: str = "",
        action: Optional[ProposedAction] = None,
        status: str = "ok",
        extra: Optional[dict[str, Any]] = None,
    ) -> None:
        if not self.config.log_actions:
            return
        entry: dict[str, Any] = {
            "ts": time.time(),
            "event": event,
            "task": task,
            "app": app_name,
            "window": window_title,
            "status": status,
        }
        if action is not None:
            entry["action"] = action.to_dict()
        if extra:
            entry["extra"] = extra
        p = self.config.audit_log_path
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

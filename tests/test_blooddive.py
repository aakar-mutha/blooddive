"""Unit and live-integration test suite for bloodDive."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from blooddive.capture import (
    RgbCaptureResult,
    capture_rect_png,
    capture_rect_rgb_fixed,
    capture_rect_rgb_scaled,
    compute_vision_dims,
    rgb_frame_mad,
)
from blooddive.cascade import DecisionCascade, _has_multi_step_cues, _is_screen_question, screen_signature
from blooddive.grammar import (
    check_session_control,
    is_ignorable_voice_fragment,
    normalize_request,
    parse_instant,
    resolve_self_correction,
)
from blooddive.mcp_server import BloodDiveMCPServer
from blooddive.safety import deterministic_shuffle, evaluate_safety
from blooddive.screen import UIAWalker, _enrich_unlabeled_buttons, parse_tree_fixture
from blooddive.types import (
    ActionKind,
    AppPolicy,
    Config,
    ProposedAction,
    Rect,
    ScreenSnapshot,
    StepRecord,
    UIElement,
)


FIXTURE_MAIL = """
Button "Compose" (40, 80, 120, 36)
Button "Archive" (180, 80, 90, 36)
Button "Forward" (290, 80, 90, 36)
Button "Delete" (400, 80, 90, 36)
Edit "Search mail" (520, 80, 260, 36) [focused]
Edit "Password" (520, 140, 260, 36) [secret]
CheckBox "Dark mode" (820, 80, 110, 36) [on]
Text "Subject: Q4 Hardware Ship Plan" (200, 150, 360, 28)
"""


class FakeModel:
    """Deterministic fake backend for fast offline cascade & consistency testing."""

    name = "fake-local"
    supports_vision = False

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[str, str]] = []

    def generate(self, system_prompt: str, user_prompt: str, max_tokens: int = 48) -> str:
        self.calls.append((system_prompt, user_prompt))
        return self._responses.pop(0) if self._responses else "ask"

    def ground_vision(self, png_bytes: bytes, target: str, width: int, height: int):
        return None


# ---------------------------------------------------------------------------
# 1. Grammar & Instant Layer
# ---------------------------------------------------------------------------

def test_self_correction_and_polite_prefix():
    assert resolve_self_correction("open edge, actually open notepad") == "open notepad"
    assert resolve_self_correction("scroll up, wait no, scroll down") == "scroll down"
    assert normalize_request("Hey bloodDive, please open calculator") == "open calculator"
    assert check_session_control("please stop") == "stop"
    assert check_session_control("yes") == "confirm"


def test_instant_grammar_commands():
    a = parse_instant("scroll down")
    assert a and a.kind == ActionKind.SCROLL and a.direction == "down"

    a = parse_instant("new tab")
    assert a and a.kind == ActionKind.PRESS and a.keys == ["ctrl", "t"]

    a = parse_instant('find "quarterly report"')
    assert a and a.kind == ActionKind.PRESS and a.keys == ["ctrl", "f"] and a.text == "quarterly report"

    a = parse_instant("snap left")
    assert a and a.kind == ActionKind.WINDOW_SNAP and a.keys == ["win", "left"]

    a = parse_instant("open github.com")
    assert a and a.kind == ActionKind.OPEN_URL and a.target_app == "https://github.com"

    # Parakeet trailing punctuation, spoken "dot", and common site names
    a = parse_instant("Go to google.com.")
    assert a and a.kind == ActionKind.OPEN_URL and a.target_app == "https://google.com"

    a = parse_instant("go to google dot com")
    assert a and a.kind == ActionKind.OPEN_URL and a.target_app == "https://google.com"

    a = parse_instant("go to youtube.")
    assert a and a.kind == ActionKind.OPEN_URL and a.target_app == "https://www.youtube.com"

    # "type into ..." must NOT blindly type the literal words "into ..."
    assert parse_instant("Can you type into the search box?") is None

    a = parse_instant("open calculator and type 2+2")
    assert a and a.kind == ActionKind.OPEN_APP and a.target_app == "Calculator" and a.remainder == "type 2+2"

    a = parse_instant("open edge, actually open notepad")
    assert a and a.kind == ActionKind.OPEN_APP and a.target_app == "Notepad"


# ---------------------------------------------------------------------------
# 2. Safety & Local-Only Guardrails
# ---------------------------------------------------------------------------

def test_loopback_only_enforcement():
    cfg = Config(blood_http_url="http://127.0.0.1:8080")
    cfg.validate()
    bad = Config(blood_http_url="https://api.openai.com/v1")
    with pytest.raises(ValueError, match="non-loopback"):
        bad.validate()


def test_irreversible_and_secret_field_safety():
    cfg = Config(policy=AppPolicy.ALLOW_ALL)
    snap = parse_tree_fixture(FIXTURE_MAIL, app_name="outlook", window_title="Inbox")

    # Irreversible delete button ALWAYS requires confirmation even under ALLOW_ALL
    delete_el = snap.element_by_id("e4")
    act_del = ProposedAction(kind=ActionKind.CLICK, description="Click Delete", element=delete_el, x=445, y=98)
    dec = evaluate_safety(act_del, snap, "delete this email", cfg, set())
    assert not dec.blocked and dec.needs_confirmation
    assert "delete" in dec.confirmation_reason.lower()

    # Password field is strictly BLOCKED
    pwd_el = snap.element_by_id("e6")
    act_pwd = ProposedAction(kind=ActionKind.TYPE, description="Type password", element=pwd_el, text="hunter2")
    dec_pwd = evaluate_safety(act_pwd, snap, "type hunter2", cfg, set())
    assert dec_pwd.blocked

    # UAC / Secure Desktop is strictly BLOCKED
    snap_uac = ScreenSnapshot(hwnd=2, window_title="User Account Control", app_name="consent", process_id=2, window_rect=Rect(0, 0, 800, 600), is_uac_or_secure=True)
    dec_uac = evaluate_safety(ProposedAction(kind=ActionKind.CLICK, description="Click Yes", x=100, y=100), snap_uac, "click yes", cfg, set())
    assert dec_uac.blocked

    # MCP agent blocked in terminal
    snap_term = ScreenSnapshot(hwnd=3, window_title="PowerShell", app_name="windowsterminal", process_id=3, window_rect=Rect(0, 0, 800, 600))
    dec_mcp = evaluate_safety(ProposedAction(kind=ActionKind.TYPE, description="Type ls", text="ls"), snap_term, "type ls", cfg, set(), is_mcp_agent=True)
    assert dec_mcp.blocked


def test_deterministic_shuffle_is_reproducible():
    snap = parse_tree_fixture(FIXTURE_MAIL)
    s1 = [e.id for e in deterministic_shuffle(snap.elements)]
    s2 = [e.id for e in deterministic_shuffle(snap.elements)]
    assert s1 == s2
    assert set(s1) == {e.id for e in snap.elements}
    assert s1 != [e.id for e in snap.elements]


# ---------------------------------------------------------------------------
# 3. Decision Cascade (Offline + Consistency Check)
# ---------------------------------------------------------------------------

def test_cascade_model_first_json_actions_and_safety():
    cfg = Config()
    snap = parse_tree_fixture(FIXTURE_MAIL, app_name="outlook")

    # 1. Model selects click by id
    m1 = FakeModel(['{"action":"click","id":"e2"}'])
    a1 = DecisionCascade(cfg, model=m1).decide("archive this email", snap, allow_ocr=False)
    assert a1.kind == ActionKind.CLICK and a1.stage == "model" and a1.element and a1.element.label == "Archive"

    # 2. Model selects Delete -> safety gate MUST flag needs_confirmation=True
    m2 = FakeModel(['{"action":"click","id":"e4"}'])
    a2 = DecisionCascade(cfg, model=m2).decide("delete this email", snap, allow_ocr=False)
    assert a2.kind == ActionKind.CLICK and a2.needs_confirmation is True

    # 3. "take me to google" resolves cleanly to OPEN_URL
    m3 = FakeModel(['{"action":"open_url","url":"https://google.com"}'])
    a3 = DecisionCascade(cfg, model=m3).decide("take me to google", snap, allow_ocr=False)
    assert a3.kind == ActionKind.OPEN_URL and "google.com" in a3.target_app

    # 4. "Search for Skydive." on Google.com MUST target ComboBox 'Search', NEVER Button 'Search by image'!
    snap_google = ScreenSnapshot(
        hwnd=50, window_title="Google - Brave", app_name="brave", process_id=50,
        window_rect=Rect(0, 0, 1920, 1200),
        elements=[
            UIElement(id="e12", role="Edit", label="Address and search bar", rect=Rect(458, 29, 936, 28)),
            UIElement(id="e36", role="ComboBox", label="Search", rect=Rect(680, 460, 480, 44)),
            UIElement(id="e37", role="Button", label="Search by voice", rect=Rect(1165, 474, 34, 24)),
            UIElement(id="e38", role="Button", label="Search by image", rect=Rect(1203, 474, 41, 24)),
        ],
    )
    a4 = DecisionCascade(cfg, model=None).decide("Search for Skydive.", snap_google, allow_ocr=False)
    assert a4.kind == ActionKind.TYPE and a4.text == "Skydive" and a4.keys == ["enter"]
    assert a4.element and a4.element.id == "e36" and a4.stage == "instant"

    # 5. "In a new tab go to google.com" opens a new tab (ctrl+t) and navigates!
    a_nt = DecisionCascade(cfg, model=None).decide("In a new tab go to google.com", snap_google, allow_ocr=False)
    assert a_nt.kind == ActionKind.OPEN_URL and a_nt.target_app == "https://google.com" and a_nt.keys == ["ctrl", "t"]

    # 6. Model tries to type into Password field e6 -> safety MUST BLOCK it
    m5 = FakeModel(['{"action":"type","text":"hunter2","id":"e6"}'])
    a5 = DecisionCascade(cfg, model=m5).decide("enter my password", snap, allow_ocr=False)
    assert a5.kind == ActionKind.DECLINE


def test_cascade_open_app_falls_back_to_onscreen_control():
    cfg = Config()
    els = [UIElement(id="e25", role="Button", label="Work", rect=Rect(1144, 708, 162, 90))]
    snap = ScreenSnapshot(hwnd=99, window_title="Brave", app_name="brave", process_id=99, window_rect=Rect(0, 0, 1024, 768), elements=els)
    # Even on an indirect phrasing that reaches the model, if the model emits open_app("Work"),
    # resolver sees "Work" is a visible button on screen and clicks it!
    fake = FakeModel(['{"action":"open_app","app":"Work"}'])
    a = DecisionCascade(cfg, model=fake).decide("switch into my job workspace", snap, allow_ocr=False)
    assert a.kind == ActionKind.CLICK and a.element and a.element.id == "e25"


# ---------------------------------------------------------------------------
# 4. Live Windows UIA, GDI Capture, & MCP Tool Safety
# ---------------------------------------------------------------------------

def test_live_windows_uia_and_png_capture():
    walker = UIAWalker()
    try:
        snap = walker.snapshot(use_cache=False, max_time_ms=1000.0)
        assert snap.hwnd > 0
        assert snap.walk_ms < 5000.0
        cap = capture_rect_png(Rect(0, 0, 160, 120))
        assert cap.png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
        assert len(cap.png_bytes) > 100
    finally:
        walker.close()


def test_mcp_server_readonly_and_look():
    cfg = Config()
    srv = BloodDiveMCPServer(cfg, allow_actions=False, allow_screenshot=False)
    res_look = srv.call_tool("look", {"max_items": 10})
    assert not res_look.get("isError")
    assert "App:" in res_look["content"][0]["text"]

    # Mutating tool refused in read-only mode
    res_click = srv.call_tool("click", {"element_id": "e1"})
    assert res_click.get("isError") is True

    # Screenshot refused unless --allow-screenshot
    res_shot = srv.call_tool("screenshot", {})
    assert res_shot.get("isError") is True


def test_brave_profile_picker_card_enrichment_and_open_work():
    """Regression test for Brave's 'Who's using Brave?' profile picker screenshot."""
    els = [
        UIElement(id="e22", role="Button", label="", rect=Rect(966, 708, 162, 90)),
        UIElement(id="e23", role="Edit", label="Rename your profile", value="tp", rect=Rect(992, 680, 110, 16)),
        UIElement(id="e25", role="Button", label="", rect=Rect(1144, 708, 162, 90)),
        UIElement(id="e26", role="Edit", label="Rename your profile", value="Work", rect=Rect(1170, 680, 110, 16)),
        UIElement(id="e27", role="Button", label="More actions for Work", rect=Rect(1278, 668, 24, 24)),
        UIElement(id="e28", role="Button", label="Guest mode", rect=Rect(504, 906, 120, 36)),
    ]
    _enrich_unlabeled_buttons(els)
    assert els[0].label == "tp"
    assert els[2].label == "Work"

    snap = ScreenSnapshot(hwnd=99, window_title="Brave", app_name="brave", process_id=99, window_rect=Rect(447, 201, 1026, 790), elements=els)
    fake = FakeModel([
        '{"action":"click","id":"e25"}',
        '{"action":"open_app","app":"Work"}',
        '{"action":"click","id":"e28"}',
    ])
    cas = DecisionCascade(Config(), model=fake)

    a1 = cas.decide("Open work.", snap, allow_ocr=False)
    assert a1.kind == ActionKind.CLICK and a1.element and a1.element.id == "e25"
    a2 = cas.decide("Open the profile work.", snap, allow_ocr=False)
    assert a2.kind == ActionKind.CLICK and a2.element and a2.element.id == "e25"
    a3 = cas.decide("Guest mode", snap, allow_ocr=False)
    assert a3.kind == ActionKind.CLICK and a3.element and a3.element.id == "e28"


def test_voice_filler_filtering():
    assert is_ignorable_voice_fragment("Yes.")
    assert is_ignorable_voice_fragment("Okay, now open.")
    assert is_ignorable_voice_fragment("Yo and")
    assert not is_ignorable_voice_fragment("Open brave.")
    assert not is_ignorable_voice_fragment("Open work.")


def test_sqlite_memory_facts_aliases_and_model_tool_calls(tmp_path):
    from blooddive.memory import MemoryStore

    db = tmp_path / "memory.db"
    mem = MemoryStore(db_path=db)
    cfg = Config(data_dir=str(tmp_path))

    els = [UIElement(id="e25", role="Button", label="Work", rect=Rect(1144, 708, 162, 90))]
    snap_brave = ScreenSnapshot(hwnd=99, window_title="Brave", app_name="brave", process_id=99, window_rect=Rect(0, 0, 1024, 768), elements=els)
    fake = FakeModel([
        '{"action":"remember","fact":"my default profile is Work"}',
        '{"action":"recall","query":"profile"}',
        '{"action":"alias","spoken":"brief","replacement":"brave"}',
        '{"action":"open_app","app":"Brave"}',
        '{"action":"recall","query":"recent"}',
    ])
    cas = DecisionCascade(cfg, model=fake, memory=mem)

    # Save and recall a fact via model JSON actions
    a_rem = cas.decide("remember my default profile is Work", snap_brave, allow_ocr=False)
    assert a_rem.kind == ActionKind.ANSWER and "Work" in a_rem.text
    a_rec = cas.decide("what do you remember about profile?", snap_brave, allow_ocr=False)
    assert a_rec.kind == ActionKind.ANSWER and "Work" in a_rec.text

    # Save a voice alias ("brief" -> "brave") and confirm automatic application before action
    a_al = cas.decide("when i say brief i mean brave", snap_brave, allow_ocr=False)
    assert a_al.kind == ActionKind.ANSWER and "brave" in a_al.text.lower()

    a_open = cas.decide("open brief", snap_brave, allow_ocr=False)
    assert a_open.kind == ActionKind.OPEN_APP and "brave" in a_open.target_app.lower()

    # Record interaction and verify history recall + habit count
    mem.record_interaction("Open work", app_name="brave", window_title="Brave", action=ProposedAction(kind=ActionKind.CLICK, description="Click Work", element=els[0]), status="ok")
    assert mem.get_habit_counts("brave").get("work") == 1
    a_hist = cas.decide("what did we just do?", snap_brave, allow_ocr=False)
    assert a_hist.kind == ActionKind.ANSWER and "Open work" in a_hist.text


def test_multithread_com_uia_walker_and_pcm_normalization():
    import struct, threading
    from blooddive.voice import normalize_pcm16, pcm16_rms

    # Verify thread-local COM works across consecutive worker threads
    walker = UIAWalker()
    results = []
    for _ in range(3):
        t = threading.Thread(target=lambda: results.append(walker.snapshot(use_cache=False)))
        t.start()
        t.join()
    assert len(results) == 3
    assert all(r.hwnd > 0 for r in results)

    # Quiet speech should get gently boosted without clipping
    quiet = struct.pack("<100h", *([1200, -1200] * 50))
    boosted = normalize_pcm16(quiet)
    assert pcm16_rms(boosted) > pcm16_rms(quiet) * 3.0
    # Pure noise floor (<300 peak) must NOT be amplified
    noise = struct.pack("<100h", *([50, -50] * 50))
    assert normalize_pcm16(noise) == noise


# ---------------------------------------------------------------------------
# 5. Multimodal Vision Support (Capture, Qwen3.5 IPC, Cascade Stage 2)
# ---------------------------------------------------------------------------

def test_compute_vision_dims_and_live_rgb_capture():
    # Standard desktop aspect ratios within 160-token cap
    for src_w, src_h in [
        (1920, 1080),
        (1440, 900),
        (1024, 768),
        (1080, 1920),
        (1000, 1000),
        (2560, 1440),
        (3840, 2160),
    ]:
        w, h = compute_vision_dims(src_w, src_h, max_tokens=160)
        assert w >= 64 and h >= 64
        assert w % 32 == 0 and h % 32 == 0
        assert (w // 32) * (h // 32) <= 160
        src_ar = src_w / src_h
        dst_ar = w / h
        assert 0.85 <= (dst_ar / src_ar) <= 1.15

    # Exact ideal check on 1920x1080 (16:9 -> 512x288 = 144 tokens)
    assert compute_vision_dims(1920, 1080, max_tokens=160) == (512, 288)
    # Exact ideal check on 1440x900 (16:10 -> 512x320 = 160 tokens)
    assert compute_vision_dims(1440, 900, max_tokens=160) == (512, 320)

    # Edge cases: tiny, zero/negative, extreme aspect ratios, tiny budget
    assert compute_vision_dims(10, 10, max_tokens=160) == (64, 64)
    assert compute_vision_dims(0, -20, max_tokens=160) == (64, 64)
    assert compute_vision_dims(256, 192, max_tokens=160) == (256, 192)
    assert compute_vision_dims(1920, 1080, max_tokens=4) == (64, 64)
    assert compute_vision_dims(1920, 1080, max_tokens=1) == (64, 64)

    uw, uh = compute_vision_dims(5000, 50, max_tokens=160)
    assert uw % 32 == 0 and uh % 32 == 0 and uw >= 64 and uh >= 64 and (uw // 32) * (uh // 32) <= 160
    utw, uth = compute_vision_dims(50, 5000, max_tokens=160)
    assert utw % 32 == 0 and uth % 32 == 0 and utw >= 64 and uth >= 64 and (utw // 32) * (uth // 32) <= 160

    # Live GDI HALFTONE StretchBlt capture sanity check
    cap = capture_rect_rgb_scaled(Rect(0, 0, 320, 180), max_tokens=160)
    assert cap.width % 32 == 0 and cap.height % 32 == 0
    assert cap.width >= 64 and cap.height >= 64
    assert len(cap.rgb_bytes) == cap.width * cap.height * 3
    assert len(cap.sha256) == 16


def test_qwen35_backend_vision_ipc_and_model_status(tmp_path, monkeypatch):
    from blooddive.models import BloodDory2Backend, BloodQwen35Backend, list_model_status

    cfg = Config(enable_vision_in_llm=True, enable_vision_fallback=True, enable_persistent_stream=False)
    statuses = {s["id"]: s for s in list_model_status(cfg)}
    assert statuses["qwen35"]["vision"] is True
    assert "text + vision" in statuses["qwen35"]["name"]
    assert statuses["dory2"]["vision"] is False

    # Dory2 inherits from BloodQwen35Backend but must keep supports_vision=False
    dory = BloodDory2Backend(cfg)
    assert dory.supports_vision is False

    # Qwen3.5 supports_vision reflects config flags
    cfg_novis = Config(enable_vision_in_llm=False, enable_vision_fallback=False)
    q_novis = BloodQwen35Backend(cfg_novis)
    assert q_novis.supports_vision is False

    q = BloodQwen35Backend(cfg)
    q._tmp_dir = tmp_path
    assert q.supports_vision is True

    # Mock process startup + IPC command dispatch to verify `/image W H rgb|prompt`
    sent_cmds: list[str] = []
    seen_files: list[tuple[bool, int, str]] = []

    def fake_start_locked():
        return None

    def fake_send_cmd_locked(line: str, timeout_s: float = 20.0) -> str:
        sent_cmds.append(line)
        if line == "/reset":
            return ""
        if line.startswith("/image "):
            parts = line.split(" ", 3)
            assert len(parts) == 4
            w_s, h_s, paths = parts[1], parts[2], parts[3]
            assert "|" in paths
            rgb_p, prompt_p = paths.split("|", 1)
            rgb_path = Path(rgb_p)
            prompt_path = Path(prompt_p)
            seen_files.append((rgb_path.exists(), len(rgb_path.read_bytes()), prompt_path.read_text(encoding="utf-8")))
            assert int(w_s) == 64 and int(h_s) == 64
            return '{"action":"click_point","x":500,"y":250}'
        if line.startswith("/file "):
            return '{"action":"answer","text":"ok"}'
        return ""

    monkeypatch.setattr(q, "_start_locked", fake_start_locked)
    monkeypatch.setattr(q, "_send_cmd_locked", fake_send_cmd_locked)

    rgb = bytes([12, 34, 56]) * (64 * 64)
    out = q.generate("SYS", "USER", max_tokens=48, image=(rgb, 64, 64))
    assert out == '{"action":"click_point","x":500,"y":250}'
    assert sent_cmds[0] == "/reset"
    assert sent_cmds[1].startswith("/image 64 64 ") and "|" in sent_cmds[1]
    assert len(seen_files) == 1
    assert seen_files[0][0] is True
    assert seen_files[0][1] == 64 * 64 * 3
    assert "SYS" in seen_files[0][2] and "USER" in seen_files[0][2]
    # Both temp files must be cleaned up after generate()
    assert list(tmp_path.iterdir()) == []

    # Text-only call still uses /file
    sent_cmds.clear()
    out_txt = q.generate("SYS", "USER", max_tokens=48, image=None)
    assert out_txt == '{"action":"answer","text":"ok"}'
    assert sent_cmds[1].startswith("/file ")
    assert list(tmp_path.iterdir()) == []

    # ground_vision uses image_rgb and parses normalized 0..1000 coords
    monkeypatch.setattr(q, "generate", lambda s, u, max_tokens=20, image=None: "250, 750")
    pt = q.ground_vision(b"", "red icon", 1000, 800, image_rgb=(rgb, 64, 64))
    assert pt == (250, 600)


def test_qwen35_start_locked_passes_vision_flag(tmp_path, monkeypatch):
    import subprocess
    from blooddive.models import BloodQwen35Backend

    fake_exe = tmp_path / "qwen35.exe"
    fake_exe.write_bytes(b"")
    fake_model = tmp_path / "model"
    fake_model.mkdir()

    captured_cmds: list[list[str]] = []

    class DummyPipe:
        def __init__(self, data: bytes = b"") -> None:
            self._data = data
            self._pos = 0

        def read(self, n: int = -1) -> bytes:
            if self._pos >= len(self._data):
                return b""
            end = len(self._data) if n < 0 else self._pos + n
            chunk = self._data[self._pos : end]
            self._pos = end
            return chunk

        def read1(self, n: int = 4096) -> bytes:
            return self.read(n)

        def write(self, _b: bytes) -> int:
            return len(_b)

        def flush(self) -> None:
            pass

    class DummyProc:
        def __init__(self, cmd, **_kwargs) -> None:
            captured_cmds.append(list(cmd))
            self.stdin = DummyPipe()
            self.stdout = DummyPipe(b"")
            self.stderr = DummyPipe(b"ready\n> ")

        def poll(self):
            return None

        def wait(self, timeout=None):
            return 0

        def terminate(self):
            pass

    monkeypatch.setattr(subprocess, "Popen", DummyProc)

    cfg_vis = Config(qwen35_exe=str(fake_exe), qwen35_model=str(fake_model), enable_vision_in_llm=True)
    b1 = BloodQwen35Backend(cfg_vis)
    b1.warmup()
    b1.close()
    assert "--vision" in captured_cmds[-1]
    assert "--ctx" in captured_cmds[-1]
    assert str(cfg_vis.qwen35_ctx) in captured_cmds[-1]
    assert "--kv-quant" in captured_cmds[-1]
    assert "q8" in captured_cmds[-1]

    cfg_no = Config(
        qwen35_exe=str(fake_exe),
        qwen35_model=str(fake_model),
        enable_vision_in_llm=False,
        enable_vision_fallback=False,
    )
    b2 = BloodQwen35Backend(cfg_no)
    b2.warmup()
    b2.close()
    assert "--vision" not in captured_cmds[-1]


def test_cascade_multimodal_stage2_click_point_and_visual_qa(monkeypatch):
    import blooddive.cascade as cascade_mod

    class FakeVisionModel:
        name = "fake-vision"
        supports_vision = True

        def __init__(self, responses: list[str], ground_pt=None) -> None:
            self._responses = list(responses)
            self._ground_pt = ground_pt
            self.calls: list[tuple[str, str, object]] = []
            self.ground_calls: list[tuple[str, object]] = []

        def generate(self, system_prompt: str, user_prompt: str, max_tokens: int = 48, image=None) -> str:
            self.calls.append((system_prompt, user_prompt, image))
            return self._responses.pop(0) if self._responses else '{"action":"ask","text":""}'

        def ground_vision(self, png_bytes: bytes, target: str, width: int, height: int, image_rgb=None):
            self.ground_calls.append((target, image_rgb))
            return self._ground_pt

    capture_calls = 0
    fake_rgb = bytes([200, 10, 10]) * (64 * 64)

    def fake_capture_rgb(rect=None, max_tokens: int = 160):
        nonlocal capture_calls
        capture_calls += 1
        return RgbCaptureResult(
            rgb_bytes=fake_rgb,
            width=64,
            height=64,
            source_rect=rect or Rect(0, 0, 1000, 800),
            sha256="deadbeef12345678",
        )

    monkeypatch.setattr(cascade_mod, "capture_rect_rgb_scaled", fake_capture_rgb)

    cfg = Config(enable_vision_in_llm=True, enable_vision_fallback=True, enable_persistent_stream=False)
    # 1. Real window (hwnd > 1): attaches screenshot, includes click_point in prompt, maps 0..1000 into window_rect
    snap_live = ScreenSnapshot(
        hwnd=42,
        window_title="Canvas App",
        app_name="paint",
        process_id=42,
        window_rect=Rect(100, 200, 1000, 500),
        elements=[],
    )
    vm1 = FakeVisionModel(['{"action":"click_point","x":500,"y":200,"label":"red circle"}'])
    act = DecisionCascade(cfg, model=vm1).decide("click the red circle", snap_live, allow_ocr=False)
    assert capture_calls == 1
    assert len(vm1.calls) == 1
    assert vm1.calls[0][2] == (fake_rgb, 64, 64)
    assert '"action":"click_point"' in vm1.calls[0][0]
    assert act.kind == ActionKind.CLICK_POINT
    assert act.stage == "vision"
    assert act.needs_confirmation is True
    assert act.x == 100 + 500
    assert act.y == 200 + 100

    # 2. Fixture snapshot (hwnd == 1): MUST skip GDI capture and pass image=None
    snap_fixture = parse_tree_fixture(FIXTURE_MAIL, app_name="outlook")
    assert snap_fixture.hwnd == 1
    vm2 = FakeVisionModel(['{"action":"click","id":"e2"}'])
    a_fix = DecisionCascade(cfg, model=vm2).decide("archive this email", snap_fixture, allow_ocr=False)
    assert capture_calls == 1  # unchanged!
    assert vm2.calls[0][2] is None
    assert a_fix.kind == ActionKind.CLICK and a_fix.element and a_fix.element.label == "Archive"

    # 3. Visual question answering: routes directly to _answer_question_directly with screenshot (never clicks!)
    vm3 = FakeVisionModel([
        "The background is bright crimson red.",
    ])
    a_qa = DecisionCascade(cfg, model=vm3).decide("what color is the background?", snap_live, allow_ocr=False)
    assert a_qa.kind == ActionKind.ANSWER
    assert a_qa.stage == "vision"
    assert "crimson" in a_qa.text.lower()
    assert len(vm3.calls) == 1
    assert vm3.calls[0][2] == (fake_rgb, 64, 64)

    # 3b. "What's on my screen?" (even with a disabled 'Go back' button present) answers instead of clicking!
    snap_with_disabled = ScreenSnapshot(
        hwnd=42,
        window_title="npu / Blooddive screenshot LLM input",
        app_name="T3 Code (Beta)",
        process_id=42,
        window_rect=Rect(0, 0, 1280, 720),
        elements=[
            UIElement(id="e6", role="Button", label="Go back", rect=Rect(130, 7, 35, 34), is_enabled=False),
        ],
    )
    vm3b = FakeVisionModel(["T3 Code is open showing the npu project."])
    a_screen = DecisionCascade(cfg, model=vm3b).decide("What's on my screen?", snap_with_disabled, allow_ocr=False)
    assert a_screen.kind == ActionKind.ANSWER
    assert a_screen.stage == "vision"
    assert "t3 code" in a_screen.text.lower()
    assert len(vm3b.calls) == 1
    assert vm3b.calls[0][2] == (fake_rgb, 64, 64)

    # 3c. Disabled controls must never be clicked even if the model outputs their ID
    vm3c = FakeVisionModel(['{"action":"click","id":"e6"}'])
    a_dis = DecisionCascade(cfg, model=vm3c).decide("click the mystery control", snap_with_disabled, allow_ocr=False)
    assert a_dis.kind == ActionKind.ASK

    # 4. _ground_non_uia passes image_rgb to ground_vision
    vm4 = FakeVisionModel(['{"action":"click","label":"star icon"}'], ground_pt=(300, 150))
    monkeypatch.setattr(
        cascade_mod,
        "capture_rect_png",
        lambda rect=None: type("C", (), {"png_bytes": b"\x89PNG", "rect": rect, "sha256": "abc"})(),
    )
    a_gnd = DecisionCascade(cfg, model=vm4).decide("click the star icon", snap_live, allow_ocr=False)
    assert a_gnd.kind == ActionKind.CLICK_POINT and a_gnd.stage == "vision"
    assert a_gnd.x == 100 + 300 and a_gnd.y == 200 + 150
    assert vm4.ground_calls and vm4.ground_calls[0][1] == (fake_rgb, 64, 64)

    # 5. CLI --no-vision disables enable_vision_in_llm and enable_vision_fallback
    import argparse
    from blooddive.cli import _build_config

    cfg_cli = _build_config(argparse.Namespace(no_vision=True))
    assert cfg_cli.enable_vision_in_llm is False
    assert cfg_cli.enable_vision_fallback is False

    cfg_nostream = _build_config(argparse.Namespace(no_stream=True))
    assert cfg_nostream.enable_persistent_stream is False
    assert cfg_nostream.enable_background_stream is False

    cfg_bg = _build_config(argparse.Namespace(bg_stream=True))
    assert cfg_bg.enable_background_stream is True


# ---------------------------------------------------------------------------
# 6. Persistent KV Cache & Delta Screen Streaming
# ---------------------------------------------------------------------------

def test_rgb_frame_mad_and_capture_rect_rgb_fixed():
    # Identical buffers -> 0.0 MAD
    buf_a = bytes([10, 20, 30]) * (96 * 64)
    buf_b = bytes([10, 20, 30]) * (96 * 64)
    assert rgb_frame_mad(buf_a, buf_b) == 0.0

    # Uniform +12 shift -> exactly 12.0 MAD
    buf_c = bytes([22, 32, 42]) * (96 * 64)
    assert abs(rgb_frame_mad(buf_a, buf_c) - 12.0) < 1e-6

    # Mismatched / empty buffers -> 255.0
    assert rgb_frame_mad(b"", buf_a) == 255.0
    assert rgb_frame_mad(buf_a, b"") == 255.0
    assert rgb_frame_mad(buf_a[:100], buf_a) == 255.0

    # Live fixed 96x64 thumbnail capture
    thumb = capture_rect_rgb_fixed(Rect(0, 0, 320, 180), 96, 64)
    assert thumb.width == 96 and thumb.height == 64
    assert len(thumb.rgb_bytes) == 96 * 64 * 3
    assert len(thumb.sha256) == 16


def test_qwen35_persistent_kv_ingest_auto_reset_and_stderr_tracking(tmp_path, monkeypatch):
    from blooddive.models import (
        HEXAGON_NPU_LOCK,
        BloodDory2Backend,
        BloodHttpBackend,
        BloodQwen35Backend,
        Gemma4E2BBackend,
    )

    # Defaults: persistent KV delta streaming ON, continuous background polling OFF
    cfg = Config(enable_vision_in_llm=True, enable_vision_fallback=True, qwen35_ctx=8192)
    assert cfg.enable_persistent_stream is True
    assert cfg.enable_background_stream is False

    q = BloodQwen35Backend(cfg)
    q._tmp_dir = tmp_path
    assert q.supports_streaming_ingest is True
    assert q.persistent_context is True
    assert BloodDory2Backend(cfg).supports_streaming_ingest is False
    assert BloodHttpBackend(cfg).supports_streaming_ingest is False
    assert Gemma4E2BBackend(cfg).supports_streaming_ingest is False

    # Fake warm process
    class _AliveProc:
        def poll(self):
            return None

    q._proc = _AliveProc()  # type: ignore[assignment]

    sent_cmds: list[str] = []
    ingest_replies: list[str] = [
        "OK pos=120 ctx=8192",
        "OK pos=145 ctx=8192",
        "FULL pos=8190 ctx=8192",
        "OK pos=110 ctx=8192",
        "OK pos=125 ctx=8192",
    ]

    def fake_send_cmd_locked(line: str, timeout_s: float = 20.0) -> str:
        sent_cmds.append(line)
        if line == "/reset":
            return ""
        if line == "/status":
            return f"OK pos={q.ctx_pos} ctx={q.ctx_limit}"
        if line.startswith("/ingest ") or line.startswith("/ingest_text "):
            return ingest_replies.pop(0)
        if line.startswith("/file ") or line.startswith("/image "):
            q._stderr_buf = bytearray(b"[prefill 42 ms, 18 tok/s; 310 of 8192]\n> ")
            return "You were editing cascade.py."
        return ""

    monkeypatch.setattr(q, "_start_locked", lambda: None)
    monkeypatch.setattr(q, "_send_cmd_locked", fake_send_cmd_locked)

    rgb = bytes([40, 80, 120]) * (64 * 64)

    # 1. Nonblocking ingest yields immediately when HEXAGON_NPU_LOCK is busy
    assert HEXAGON_NPU_LOCK.acquire(blocking=False)
    try:
        assert q.ingest_frame(rgb, 64, 64, "[Screen 12:00:00 | App: code | Window: main.py]", hwnd=77, window_title="main.py", nonblocking=True) is None
    finally:
        HEXAGON_NPU_LOCK.release()

    # 2. Normal /ingest updates ctx_pos, ctx_limit, sha256, and recent/same frame checks
    res1 = q.ingest_frame(rgb, 64, 64, "[Screen 12:00:01 | App: code | Window: main.py]", hwnd=77, window_title="main.py", sha256="abc123", nonblocking=True)
    assert res1 == (120, 8192)
    assert q.ingested_frames == 1
    assert q.has_recent_frame(77, "main.py", max_age_s=5.0) is True
    assert q.has_recent_frame(77, "other.py", max_age_s=5.0) is False
    assert q.has_same_frame(77, "main.py", sha256="abc123") is True
    assert q.has_same_frame(77, "main.py", sha256="different", rgb_bytes=rgb) is True
    assert list(tmp_path.iterdir()) == []

    # 3. /ingest_text records action delta
    res_evt = q.ingest_event("[Action] save -> Press ctrl+s (ok)", nonblocking=True)
    assert res_evt == (145, 8192)
    assert sent_cmds[-1].startswith("/ingest_text ")
    assert list(tmp_path.iterdir()) == []

    # 4. generate() in persistent_context=True does NOT send /reset and parses exact stderr pos/ctx
    sent_cmds.clear()
    out = q.generate("SYS", "What was I editing?", max_tokens=48, image=None)
    assert out == "You were editing cascade.py."
    assert "/reset" not in sent_cmds
    assert sent_cmds[0].startswith("/file ")
    assert q.ctx_pos == 310 and q.ctx_limit == 8192

    # 5. /status queries current pos/ctx
    assert q.status() == (310, 8192)

    # 6. FULL reply triggers /reset + single clean retry
    sent_cmds.clear()
    res_full = q.ingest_frame(rgb, 64, 64, "[Screen 12:00:05 | App: brave | Window: Docs]", hwnd=88, window_title="Docs", nonblocking=True)
    assert res_full == (110, 8192)
    assert sent_cmds[0].startswith("/ingest ")
    assert sent_cmds[1] == "/reset"
    assert sent_cmds[2].startswith("/ingest ")

    # 7. Proactive >78% threshold auto-resets BEFORE /ingest_text
    sent_cmds.clear()
    q.ctx_pos = int(8192 * 0.80)
    res_over = q.ingest_event("[Action] scroll -> Scroll down (ok)", nonblocking=True)
    assert res_over == (125, 8192)
    assert sent_cmds[0] == "/reset"
    assert sent_cmds[1].startswith("/ingest_text ")

    # 8. Proactive >85% threshold auto-resets BEFORE generate()
    sent_cmds.clear()
    q.ctx_pos = int(8192 * 0.86)
    q.generate("SYS", "Next turn", max_tokens=32, image=None)
    assert sent_cmds[0] == "/reset"

    # 9. reset_context clears tracking cleanly
    q.reset_context()
    assert q.ctx_pos == 0 and q.last_ingested_hwnd == 0 and q.last_ingested_sha256 == ""


def test_screen_stream_watcher_tick_change_gating(monkeypatch):
    import blooddive.screen_stream as stream_mod
    from blooddive.screen_stream import ScreenStreamWatcher

    state = {
        "fg": (101, "Editor - main.py", "code", 101, Rect(0, 0, 1280, 720)),
        "thumb": bytes([20, 20, 20]) * (96 * 64),
        "busy": False,
    }

    monkeypatch.setattr(stream_mod, "get_foreground_info", lambda **_kw: state["fg"])
    monkeypatch.setattr(
        stream_mod,
        "capture_rect_rgb_fixed",
        lambda rect, w, h: RgbCaptureResult(rgb_bytes=state["thumb"], width=w, height=h, source_rect=rect, sha256="t1"),
    )
    monkeypatch.setattr(
        stream_mod,
        "capture_rect_rgb_scaled",
        lambda rect, max_tokens=96: RgbCaptureResult(rgb_bytes=bytes([5, 5, 5]) * (64 * 64), width=64, height=64, source_rect=rect, sha256="k1"),
    )

    ingests: list[tuple[int, str, str]] = []
    statuses: list[str] = []

    class FakeStreamBackend:
        supports_streaming_ingest = True

        def ingest_frame(self, rgb_bytes, w, h, meta, hwnd=0, window_title="", sha256="", nonblocking=True):
            assert nonblocking is True
            if state["busy"]:
                return None
            ingests.append((hwnd, window_title, meta))
            return (100 * len(ingests), 8192)

    cfg = Config(stream_diff_threshold=8.0, stream_min_ingest_s=0.75)
    watcher = ScreenStreamWatcher(cfg, FakeStreamBackend(), on_status=statuses.append)

    # Blocked / secure app skipped completely
    state["fg"] = (100, "1Password", "1password", 100, Rect(0, 0, 800, 600))
    assert watcher._tick(now=1000.0) is False
    assert watcher.stats()["skipped_blocked"] == 1
    assert len(ingests) == 0

    state["fg"] = (100, "UAC", "consent", 100, Rect(0, 0, 800, 600))
    assert watcher._tick(now=1000.1) is False
    assert watcher.stats()["skipped_blocked"] == 2

    # First valid frame ingests immediately
    state["fg"] = (101, "Editor - main.py", "code", 101, Rect(0, 0, 1280, 720))
    assert watcher._tick(now=1001.0) is True
    assert len(ingests) == 1
    assert "code" in ingests[-1][2] and "Editor - main.py" in ingests[-1][2]
    assert statuses and "1f · 100/8192" in statuses[-1]

    # Static frame (MAD = 0 < threshold) is skipped
    assert watcher._tick(now=1002.0) is False
    assert watcher.stats()["skipped_static"] == 1

    # Pixel diff above threshold after min_ingest_s triggers ingest
    state["thumb"] = bytes([90, 90, 90]) * (96 * 64)
    assert watcher._tick(now=1002.0) is True
    assert len(ingests) == 2

    # Window change after debounce triggers ingest even with identical thumb pixels
    state["fg"] = (202, "GitHub - Brave", "brave", 202, Rect(0, 0, 1280, 720))
    assert watcher._tick(now=1002.4) is True
    assert len(ingests) == 3

    # Yields cleanly when NPU lock is busy
    state["busy"] = True
    state["fg"] = (303, "Terminal", "windowsterminal", 303, Rect(0, 0, 1280, 720))
    assert watcher._tick(now=1003.5) is False
    assert watcher.stats()["skipped_busy"] == 1

    # Respects pause / resume
    state["busy"] = False
    watcher.pause()
    assert watcher._tick(now=1004.5) is False
    watcher.resume()
    assert watcher._tick(now=1004.6) is True
    assert len(ingests) == 4


def test_cascade_temporal_history_questions_and_delta_reuse(monkeypatch):
    import blooddive.cascade as cascade_mod

    class FakePersistentVisionModel:
        name = "fake-persistent-vision"
        supports_vision = True
        supports_streaming_ingest = True

        def __init__(self, responses: list[str]) -> None:
            self._responses = list(responses)
            self.calls: list[tuple[str, str, object]] = []
            self.recent = False
            self.last_key: tuple[int, str, str] = (0, "", "")

        def has_recent_frame(self, hwnd: int, window_title: str, max_age_s: float = 1.5) -> bool:
            return self.recent

        def has_same_frame(self, hwnd: int, window_title: str, sha256: str = "", rgb_bytes=None) -> bool:
            return self.last_key == (hwnd, window_title, sha256)

        def mark_frame_seen(self, hwnd: int, window_title: str, sha256: str = "", rgb_bytes=b"") -> None:
            self.last_key = (hwnd, window_title, sha256)

        def generate(self, system_prompt: str, user_prompt: str, max_tokens: int = 48, image=None) -> str:
            self.calls.append((system_prompt, user_prompt, image))
            return self._responses.pop(0) if self._responses else "ok"

        def ground_vision(self, png_bytes: bytes, target: str, width: int, height: int, image_rgb=None):
            return None

    capture_calls = 0
    current_sha = ["frame_hash_1"]
    fake_rgb = bytes([10, 120, 200]) * (64 * 64)

    def fake_capture_rgb(rect=None, max_tokens: int = 160):
        nonlocal capture_calls
        capture_calls += 1
        return RgbCaptureResult(
            rgb_bytes=fake_rgb,
            width=64,
            height=64,
            source_rect=rect or Rect(0, 0, 1280, 720),
            sha256=current_sha[0],
        )

    monkeypatch.setattr(cascade_mod, "capture_rect_rgb_scaled", fake_capture_rgb)

    cfg = Config(enable_vision_in_llm=True, enable_persistent_stream=True)
    snap = ScreenSnapshot(
        hwnd=55,
        window_title="cascade.py - VS Code",
        app_name="code",
        process_id=55,
        window_rect=Rect(0, 0, 1280, 720),
        elements=[],
    )

    # 1. When recent streamed frame is already in KV cache -> ZERO extra capture, image=None, stage="vision"
    vm = FakePersistentVisionModel([
        "You were editing cascade.py in VS Code.",
        "A build error appeared in the terminal pane.",
        "The screen switched from Brave to VS Code.",
        "You were on the GitHub pull request page.",
    ])
    vm.recent = True
    cas = DecisionCascade(cfg, model=vm)

    for q_text in (
        "what was I just doing?",
        "what happened?",
        "what changed?",
        "where was I?",
    ):
        ans = cas.decide(q_text, snap, allow_ocr=False)
        assert ans.kind == ActionKind.ANSWER
        assert ans.stage == "vision"
        assert vm.calls[-1][2] is None
        assert "live streamed screen history" in vm.calls[-1][0].lower()
    assert capture_calls == 0

    # 2. On-turn delta streaming (recent=False):
    #    Turn A captures & sends image and marks frame seen.
    #    Turn B on identical frame detects same sha256 -> skips ViT re-encode (image=None, stage="vision")!
    #    Turn C after screen hash changes -> sends fresh delta image!
    vm2 = FakePersistentVisionModel([
        "You have cascade.py open.",
        "Line 42 defines DecisionCascade.",
        "Now the terminal shows 18 passed.",
    ])
    cas2 = DecisionCascade(cfg, model=vm2)

    a1 = cas2.decide("what file is open?", snap, allow_ocr=False)
    assert a1.kind == ActionKind.ANSWER and a1.stage == "vision"
    assert capture_calls == 1
    assert vm2.calls[0][2] == (fake_rgb, 64, 64)

    a2 = cas2.decide("what is on line 42?", snap, allow_ocr=False)
    assert a2.kind == ActionKind.ANSWER and a2.stage == "vision"
    assert capture_calls == 2
    assert vm2.calls[1][2] is None
    assert "live streamed screen history" in vm2.calls[1][0].lower()

    current_sha[0] = "frame_hash_2"
    a3 = cas2.decide("what changed?", snap, allow_ocr=False)
    assert a3.kind == ActionKind.ANSWER and a3.stage == "vision"
    assert capture_calls == 3
    assert vm2.calls[2][2] == (fake_rgb, 64, 64)


# ---------------------------------------------------------------------------
# 7. Native gemma4.exe Backend
# ---------------------------------------------------------------------------

def test_gemma4_native_backend_launch_ingest_and_selection(tmp_path, monkeypatch):
    import io
    import subprocess
    from blooddive.models import (
        BloodGemma4Backend,
        Gemma4E2BBackend,
        create_backend,
        list_model_status,
    )

    fake_exe = tmp_path / "gemma4.exe"
    fake_exe.write_bytes(b"")
    model_dir = tmp_path / "gemma"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    (model_dir / "model.safetensors").write_bytes(b"")

    def make_cfg(**kw):
        base = dict(
            model_backend="gemma4",
            gemma4_exe=str(fake_exe),
            gemma4_local_dir=str(model_dir),
            dsp_dir=str(tmp_path),
            enable_vision_in_llm=True,
            enable_vision_fallback=True,
        )
        base.update(kw)
        return Config(**base)

    # create_backend: native engine when built, transformers otherwise and for `gemma4_hf`
    assert isinstance(create_backend(make_cfg()), BloodGemma4Backend)
    assert isinstance(create_backend(make_cfg(gemma4_exe=str(tmp_path / "missing.exe"))), Gemma4E2BBackend)
    assert isinstance(create_backend(make_cfg(model_backend="gemma4_hf")), Gemma4E2BBackend)

    engines = {s["id"]: s["engine"] for s in list_model_status(make_cfg())}
    assert engines["gemma4"].startswith("gemma4.exe (")
    engines = {s["id"]: s["engine"] for s in list_model_status(make_cfg(gemma4_exe=str(tmp_path / "missing.exe")))}
    assert engines["gemma4"] == "transformers (venv)"

    # Launch command
    captured_cmds: list[list[str]] = []

    class DummyProc:
        def __init__(self, cmd, **_kwargs) -> None:
            captured_cmds.append(list(cmd))
            self.stdin = io.BytesIO()
            self.stdout = io.BytesIO()
            self.stderr = io.BytesIO(b"ready\n> ")

        def poll(self):
            return None

        def wait(self, timeout=None):
            return 0

        def terminate(self):
            pass

    monkeypatch.setattr(subprocess, "Popen", DummyProc)
    b = create_backend(make_cfg())
    assert b.name == "blood-gemma4-e2b (tri, vision)"
    b.warmup()
    b.close()
    cmd = captured_cmds[-1]
    assert cmd[0] == str(fake_exe)
    for flag, value in (
        ("--model", str(model_dir)),
        ("--backend", "tri"),
        ("--ctx", "8192"),
        ("--kv-quant", "q8"),
        ("--max-tokens", "112"),
        ("--temp", "0"),
        ("--dsp-dir", str(tmp_path)),
        ("--vision-tokens", "140"),
    ):
        assert cmd[cmd.index(flag) + 1] == value
    assert "--no-think" in cmd and "--chat" in cmd and "--vision" in cmd
    assert "--mtp" not in cmd

    text_only = make_cfg(enable_vision_in_llm=False, enable_vision_fallback=False)
    b_text = BloodGemma4Backend(text_only)
    b_text.warmup()
    b_text.close()
    assert "--vision" not in captured_cmds[-1]
    assert "--vision-tokens" not in captured_cmds[-1]
    assert b_text.supports_streaming_ingest is False

    # 0 keeps the engine's own default budget
    b_default = BloodGemma4Backend(make_cfg(gemma4_vision_tokens=0))
    b_default.warmup()
    b_default.close()
    assert "--vision" in captured_cmds[-1] and "--vision-tokens" not in captured_cmds[-1]

    # Persistent KV delta streaming is inherited
    q = BloodGemma4Backend(make_cfg())
    q._tmp_dir = tmp_path / "prompts"
    q._tmp_dir.mkdir()
    assert q.supports_vision and q.supports_streaming_ingest and q.persistent_context

    sent_cmds: list[str] = []

    def fake_send(line: str, timeout_s: float = 20.0) -> str:
        sent_cmds.append(line)
        if line.startswith("/ingest "):
            return "OK pos=130 ctx=8192"
        if line.startswith("/ingest_text "):
            return "OK pos=150 ctx=8192"
        if line.startswith("/image "):
            q._stderr_buf = bytearray(b"[12 new tokens after 150 in memory; 400 of 8192]\n> ")
            return "500,250"
        return ""

    q._proc = DummyProc([])
    monkeypatch.setattr(q, "_start_locked", lambda: None)
    monkeypatch.setattr(q, "_send_cmd_locked", fake_send)

    rgb = bytes([1, 2, 3]) * (64 * 64)
    assert q.ingest_frame(rgb, 64, 64, "[Screen]", hwnd=5, window_title="W") == (130, 8192)
    assert q.ingest_event("[Action] click (ok)") == (150, 8192)
    assert q.ground_vision(b"", "send button", 1000, 800, image_rgb=(rgb, 64, 64)) == (500, 200)
    assert [c.split(" ", 1)[0] for c in sent_cmds] == ["/ingest", "/ingest_text", "/image"]
    assert q.ctx_pos == 400
    assert list(q._tmp_dir.iterdir()) == []


# ---------------------------------------------------------------------------
# 8. Question Routing & Multi-Step Execution
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("task", "expected"),
    [
        # Parakeet appends "?" to polite requests: these are actions, not questions
        ("Can you please optimize this according to the repositories?", False),
        ("Can you please optimize this according to the repositories that I am?", False),
        ("Could you click Submit?", False),
        ("Okay, can you optimize this?", False),
        ("Will you optimize this?", False),
        ("Please optimize this?", False),
        ("What's on my screen?", True),
        ("Why are you installing the app?", True),
        ("Can you see the red button?", True),
        ("Hey bloodDive, can you see the red button?", True),
        ("Could you please describe this page?", True),
        ("Any errors here?", True),
    ],
)
def test_screen_question_routing(task, expected):
    assert _is_screen_question(task) is expected


def test_polite_request_reaches_action_planner_not_visual_qa():
    snap = parse_tree_fixture(FIXTURE_MAIL, app_name="outlook")
    fake = FakeModel(['{"thought":"Archive tidies the inbox","action":"click","id":"e2","done":true}'])
    a = DecisionCascade(Config(), model=fake).decide("Can you please optimize this inbox?", snap, allow_ocr=False)
    assert a.kind == ActionKind.CLICK and a.element.label == "Archive"
    assert a.thought == "Archive tidies the inbox" and a.done is True


def _record(step: int, action: ProposedAction, snap: ScreenSnapshot, result: str = "ok") -> StepRecord:
    return StepRecord(
        step=step,
        action_kind=action.kind.value,
        description=action.description,
        thought=action.thought,
        result=result,
        app_name=snap.app_name,
        window_title=snap.window_title,
        screen_sig=screen_signature(snap),
    )


def test_multi_step_cascade_runs_until_done():
    goal = "bring up notepad then hit Compose"
    before = parse_tree_fixture('Button "Start" (0, 0, 50, 50)', app_name="explorer", window_title="Desktop")
    after = parse_tree_fixture(FIXTURE_MAIL, app_name="notepad", window_title="Notepad")
    fake = FakeModel([
        '{"thought":"Notepad is not open","action":"open_app","app":"notepad","done":false}',
        '{"thought":"Compose is visible","action":"click","id":"e1","done":false}',
        '{"thought":"The draft is open","action":"done","text":"Opened Notepad and started a draft."}',
    ])
    cas = DecisionCascade(Config(), model=fake)

    a1 = cas.decide(goal, before, allow_ocr=False)
    assert a1.kind == ActionKind.OPEN_APP and a1.done is False and a1.thought == "Notepad is not open"
    assert a1.to_dict()["done"] is False and a1.to_dict()["thought"] == a1.thought
    assert "Steps so far" not in fake.calls[0][1]
    assert '"action":"done"' in fake.calls[0][0]

    history = [_record(1, a1, before, "Opened Notepad")]
    a2 = cas.decide(goal, after, allow_ocr=False, history=history, step_num=2, max_steps=6)
    assert a2.kind == ActionKind.CLICK and a2.element.label == "Compose" and a2.done is False
    prompt = fake.calls[1][1]
    assert goal in prompt and "Step 2/6" in prompt
    assert "1. Open Notepad" in prompt and "Opened Notepad" in prompt

    history.append(_record(2, a2, after))
    a3 = cas.decide(goal, after, allow_ocr=False, history=history, step_num=3, max_steps=6)
    assert a3.kind == ActionKind.DONE and a3.done is True
    assert a3.text == "Opened Notepad and started a draft."
    assert a3.needs_confirmation is False
    # The per-app approval gate must not hold up a completion card
    dec = evaluate_safety(a3, after, goal, Config(), set())
    assert not (dec.blocked or dec.needs_confirmation or dec.needs_app_approval)
    assert len(fake.calls) == 3


def test_multi_step_done_defaults_and_instant_layer():
    snap = parse_tree_fixture(FIXTURE_MAIL, app_name="outlook")
    click = '{"action":"click","id":"e2"}'

    def decide(task, reply=click, cfg=None, **kw):
        return DecisionCascade(cfg or Config(), model=FakeModel([reply])).decide(task, snap, allow_ocr=False, **kw)

    # No verdict from the model: one-shot requests finish, multi-step goals and later steps re-observe
    assert decide("tidy up this email").done is True
    assert decide("tidy up this email and start a new one").done is False
    assert decide("tidy up this email", step_num=2).done is False
    # An explicit verdict wins, including the string form small models emit
    assert decide("tidy up this and that", '{"action":"click","id":"e2","done":true}').done is True
    assert decide("tidy up this email", '{"action":"click","id":"e2","done":"false"}').done is False
    # Disabled: never loops
    assert decide("tidy up this and that", '{"action":"click","id":"e2","done":false}', Config(enable_multi_step=False)).done is True

    assert _has_multi_step_cues("use the profile work and go to google.com")
    assert _has_multi_step_cues("switch into my work profile into slack")
    assert not _has_multi_step_cues('put "salt and pepper" in the box')

    # Instant commands stay single-step at step 1; a compound remainder marks more work
    offline = DecisionCascade(Config(), model=None)
    assert offline.decide("scroll down", snap).done is True
    compound = offline.decide("open calculator and type 2+2", snap)
    assert compound.remainder == "type 2+2" and compound.done is False

    # Later steps bypass instant rules so the model can report completion
    later = decide("scroll down", '{"action":"done","text":"Scrolled."}', step_num=2)
    assert later.kind == ActionKind.DONE

    # Searching from a browser with no search box must not drop the rest of the request
    browser = ScreenSnapshot(hwnd=1, window_title="B", app_name="brave", process_id=1, window_rect=Rect(0, 0, 10, 10))
    search = offline.decide("search for skydive then scroll down", browser)
    assert search.kind == ActionKind.OPEN_URL and search.remainder == "scroll down"


def test_multi_step_stuck_guard():
    goal = "archive everything and stop when empty"
    snap = parse_tree_fixture(FIXTURE_MAIL, app_name="outlook")
    fake = FakeModel(['{"action":"click","id":"e2","done":false}'] * 4)
    cas = DecisionCascade(Config(), model=fake)
    history: list[StepRecord] = []
    for step in (1, 2):
        a = cas.decide(goal, snap, allow_ocr=False, history=history, step_num=step)
        assert a.kind == ActionKind.CLICK
        history.append(_record(step, a, snap))

    stuck = cas.decide(goal, snap, allow_ocr=False, history=history, step_num=3)
    assert stuck.kind == ActionKind.ASK and stuck.stage == "planner" and stuck.done is True
    assert stuck.description == "Stopped: screen did not change"
    assert len(fake.calls) == 2  # the guard runs before the model

    # Same repeated action, but the screen moved on: keep going
    changed = parse_tree_fixture(FIXTURE_MAIL + '\nButton "Undo" (0, 0, 50, 20)', app_name="outlook")
    assert cas.decide(goal, changed, allow_ocr=False, history=history, step_num=3).kind == ActionKind.CLICK


class _FakeRoot:
    """Collects Tk `after` timers so tests can fire them by hand."""

    def __init__(self) -> None:
        self.timers: list[tuple[int, object]] = []

    def after(self, delay_ms, fn) -> None:
        self.timers.append((delay_ms, fn))


def _make_headless_app(monkeypatch, cfg: Config, responses: list[str]):
    """A BloodDiveApp with its real loop logic but no Tk, desktop input, or worker threads."""
    import queue
    import threading
    from types import SimpleNamespace

    import blooddive.ui as ui_mod
    from blooddive.executor import ExecutionResult

    class InlineThread:
        def __init__(self, target, args=(), kwargs=None, **_kw) -> None:
            self._run = lambda: target(*args, **(kwargs or {}))

        def start(self) -> None:
            self._run()

    monkeypatch.setattr(ui_mod, "threading", SimpleNamespace(Thread=InlineThread))
    monkeypatch.setattr(ui_mod, "get_foreground_info", lambda **_kw: (0, "", "", 0, Rect(0, 0, 0, 0)))
    monkeypatch.setattr(ui_mod, "is_escape_pressed", lambda: False)

    snap = parse_tree_fixture(FIXTURE_MAIL, app_name="outlook")
    app = ui_mod.BloodDiveApp.__new__(ui_mod.BloodDiveApp)
    app.config = cfg
    app.root = _FakeRoot()
    app.backend = None
    app.screen_stream = None
    app.session_allowed_apps = set()
    app._delta_lock = threading.Lock()
    app._delta_pause_count = 0
    app._own_hwnds = set()
    app._target_hwnd, app._target_app, app._target_title = 0, "", ""
    app._ui_queue = queue.Queue()
    app._pending = None
    app._cancel_evt = threading.Event()
    app._session = 0
    app._end_session()
    noop = SimpleNamespace(record=lambda *a, **k: None, record_interaction=lambda **k: None)
    app.audit = app.memory = noop
    app.overlay = SimpleNamespace(clear=lambda: None, show_target=lambda **k: None)
    app.walker = SimpleNamespace(snapshot=lambda **_kw: snap, invalidate_cache=lambda: None)
    app.model = FakeModel(responses)
    app.cascade = DecisionCascade(cfg, model=app.model)
    app.executed = []

    def execute(action, snap=None):
        app.executed.append(action.description)
        return ExecutionResult(True, f"Done: {action.description}")

    app.executor = SimpleNamespace(execute=execute)
    app.cards = []
    app._show_card = lambda title, body, meta="", buttons=None: app.cards.append((title, body, meta))
    app._hide_card = lambda: None
    app._set_orb = lambda _c: None
    return app, ui_mod


STEP_ARCHIVE = '{"thought":"Archive it","action":"click","id":"e2","done":false}'
STEP_FORWARD = '{"thought":"Now forward","action":"click","id":"e3","done":false}'
STEP_DONE = '{"action":"done","text":"All finished."}'


def test_ui_multi_step_loop_approval_and_completion(monkeypatch):
    app, _ = _make_headless_app(monkeypatch, Config(), [STEP_ARCHIVE, STEP_FORWARD, STEP_DONE])
    app._start_task("tidy up my mail and tell the team")
    app._poll_ui_queue()

    # Step 1 waits at the per-app approval card; nothing has run
    assert app._pending is not None and app.executed == []
    title, body, meta = app.cards[-1]
    assert title.startswith("Review:") and "Archive it" in body and meta.startswith("Step 1/15")

    # Approving runs step 1 and schedules step 2 by itself
    app.root.timers.clear()
    app._approve(always=False)
    app._poll_ui_queue()
    assert app.executed == ["Click Button 'Archive'"]
    assert app._step_num == 2 and app._step_history[0].thought == "Archive it"
    delay, resume = app.root.timers[0]
    assert delay == 550

    # Step 2 is already approved for this app, so it runs straight through
    app.root.timers.clear()
    resume()
    app._poll_ui_queue()
    app._poll_ui_queue()
    assert app.executed[-1] == "Click Button 'Forward'"
    assert any(m.startswith("Step 2/15") for _t, _b, m in app.cards)
    assert "1. Click Button 'Archive'" in app.model.calls[1][1]

    resume = next(fn for ms, fn in app.root.timers if ms == 550)
    resume()
    app._poll_ui_queue()
    assert app.cards[-1][:2] == ("Done", "All finished.")
    assert app._goal == "" and app._step_history == []
    assert len(app.executed) == 2


def test_ui_multi_step_stop_and_step_limit(monkeypatch):
    cfg = Config(policy=AppPolicy.ALLOW_ALL, max_steps_per_task=2)

    # Esc between steps, while another app has focus, drops the scheduled step
    app, ui_mod = _make_headless_app(monkeypatch, cfg, [STEP_ARCHIVE, STEP_FORWARD])
    app._start_task("tidy up my mail and tell the team")
    app._poll_ui_queue()
    resume = next(fn for ms, fn in app.root.timers if ms == 550)
    monkeypatch.setattr(ui_mod, "is_escape_pressed", lambda: True)
    app._poll_ui_queue()
    assert app._cancel_evt.is_set() and app._goal == "" and app._step_history == []
    resume()
    assert len(app.model.calls) == 1 and len(app.executed) == 1

    # A timer from a stopped goal must not resume into a newer one
    monkeypatch.setattr(ui_mod, "is_escape_pressed", lambda: False)
    app._start_task("scroll down")
    resume()
    assert app._goal == "scroll down" and len(app.model.calls) == 1

    # The step limit ends the loop and says the goal was not confirmed
    app, _ = _make_headless_app(monkeypatch, cfg, [STEP_ARCHIVE, STEP_FORWARD, STEP_DONE])
    app._start_task("tidy up my mail and tell the team")
    app._poll_ui_queue()
    next(fn for ms, fn in app.root.timers if ms == 550)()
    app._poll_ui_queue()
    assert app.cards[-1][0] == "Step limit reached"
    assert app._goal == "" and len(app.executed) == 2


def test_cli_act_multi_step_loop(monkeypatch, capsys, tmp_path):
    from types import SimpleNamespace

    import blooddive.cli as cli_mod
    from blooddive.executor import ExecutionResult

    cfg_dir = str(tmp_path)
    monkeypatch.setattr(cli_mod.Config, "load", classmethod(lambda cls: cls(data_dir=cfg_dir)))
    snap = parse_tree_fixture(FIXTURE_MAIL, app_name="outlook")
    monkeypatch.setattr(cli_mod, "UIAWalker", lambda: SimpleNamespace(snapshot=lambda **_kw: snap, close=lambda: None))
    monkeypatch.setattr(cli_mod, "_settle", lambda _ms: True)
    executed: list[str] = []

    def execute(action, snap=None):
        executed.append(action.description)
        return ExecutionResult(True, "ok")

    monkeypatch.setattr(cli_mod, "WindowsExecutor", lambda _cfg: SimpleNamespace(execute=execute))

    def run(*argv: str) -> str:
        executed.clear()
        model = FakeModel([STEP_ARCHIVE, STEP_FORWARD, STEP_DONE])
        model.close = lambda: None
        monkeypatch.setattr(cli_mod, "create_backend", lambda _cfg: model)
        assert cli_mod.main(["act", *argv]) == 0
        return capsys.readouterr().out

    goal = "tidy up my mail and tell the team"
    out = run(goal, "--execute")
    assert "[Step 1/15] thought: Archive it -> " in out and "[Step 3/15]" in out and "All finished." in out
    assert len(executed) == 2

    out = run(goal, "--execute", "--max-steps", "2")
    assert len(executed) == 2 and "Stopped after 2 steps" in out

    run(goal, "--execute", "--single-step")
    assert len(executed) == 1

    # Preview never executes
    run(goal)
    assert executed == []

    # Compound remainders now run too, each through the instant layer
    run("scroll down then scroll up", "--execute")
    assert executed == ["Scroll down", "Scroll up"]

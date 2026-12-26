"""Command-line interface for bloodDive."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Optional

from .cascade import DecisionCascade
from .executor import WindowsExecutor
from .memory import MemoryStore
from .models import create_backend, download_gemma4, list_model_status
from .safety import evaluate_safety
from .screen import UIAWalker, list_visible_windows, parse_tree_fixture
from .types import ActionKind, AppPolicy, AuditLogger, Config
from .voice import ParakeetSTT, VoiceListener


BENCH_FIXTURE = """
Button "Compose" (40, 80, 120, 36)
Button "Archive" (180, 80, 90, 36)
Button "Forward" (290, 80, 90, 36)
Button "Delete" (400, 80, 90, 36)
Edit "Search mail" (520, 80, 260, 36)
CheckBox "Dark mode" (820, 80, 110, 36) [on]
Hyperlink "Inbox (12)" (40, 140, 120, 28)
Hyperlink "Sent" (40, 180, 120, 28)
Text "Subject: Q4 Hardware Ship Plan" (200, 150, 360, 28)
"""


def _build_config(args: argparse.Namespace) -> Config:
    cfg = Config.load()
    if getattr(args, "backend", None):
        cfg.model_backend = args.backend
    if getattr(args, "npu_backend", None):
        cfg.npu_backend = args.npu_backend
    if getattr(args, "loops", None) is not None:
        cfg.dory2_loops = int(args.loops)
    if getattr(args, "http_url", None):
        cfg.blood_http_url = args.http_url
    if getattr(args, "no_vision", False):
        cfg.enable_vision_in_llm = False
        cfg.enable_vision_fallback = False
    if getattr(args, "no_stream", False):
        cfg.enable_persistent_stream = False
        cfg.enable_background_stream = False
    if getattr(args, "bg_stream", False):
        cfg.enable_background_stream = True
    cfg.validate()
    return cfg


def cmd_look(args: argparse.Namespace) -> int:
    walker = UIAWalker()
    try:
        if args.windows:
            wins = list_visible_windows()
            print(json.dumps(wins, indent=2) if args.json else "\n".join(f"[{w['hwnd']}] {w['app']} — {w['title']}" for w in wins))
            return 0
        snap = walker.snapshot(use_cache=False)
        if args.find:
            q = args.find.lower()
            snap.elements = [e for e in snap.elements if q in e.label.lower() or q in e.role.lower()]
        if args.json:
            print(
                json.dumps(
                    {
                        "hwnd": snap.hwnd,
                        "app": snap.app_name,
                        "window": snap.window_title,
                        "walk_ms": round(snap.walk_ms, 2),
                        "elements": [e.to_dict() for e in snap.elements[: args.max_items]],
                    },
                    indent=2,
                )
            )
        else:
            print(snap.to_text(max_items=args.max_items))
        return 0
    finally:
        walker.close()


def cmd_act(args: argparse.Namespace) -> int:
    cfg = _build_config(args)
    if args.execute:
        cfg.policy = AppPolicy.ALLOW_ALL

    walker = UIAWalker()
    backend = None
    try:
        if args.tree_file:
            snap = parse_tree_fixture(Path(args.tree_file).read_text(encoding="utf-8"))
        else:
            snap = walker.snapshot(use_cache=False)

        if not args.no_model:
            backend = create_backend(cfg)

        memory = MemoryStore(config=cfg)
        cascade = DecisionCascade(cfg, model=backend, memory=memory)
        action = cascade.decide(args.task, snap, allow_ocr=not args.no_ocr)
        dec = evaluate_safety(action, snap, args.task, cfg, set())

        if args.json:
            out = action.to_dict()
            out["safety"] = {
                "blocked": dec.blocked,
                "block_reason": dec.block_reason,
                "needs_confirmation": dec.needs_confirmation,
                "confirmation_reason": dec.confirmation_reason,
            }
            print(json.dumps(out, indent=2))
        else:
            flag = " [CONFIRM]" if dec.needs_confirmation else (" [BLOCKED]" if dec.blocked else "")
            print(f"[{action.stage} · {action.latency_ms:.1f} ms] {action.kind.value}{flag}: {action.description}")
            if action.text:
                print(f"  -> {action.text}")
            if dec.confirmation_reason:
                print(f"  safety: {dec.confirmation_reason}")

        if args.execute and not dec.blocked and action.kind not in (ActionKind.ANSWER, ActionKind.ASK, ActionKind.DECLINE, ActionKind.STOP):
            if dec.needs_confirmation and not args.yes:
                ans = input(f"Confirm risky action ({dec.confirmation_reason})? [y/N]: ").strip().lower()
                if ans not in ("y", "yes"):
                    print("Cancelled.")
                    return 0
            exec_res = WindowsExecutor(cfg).execute(action, snap=snap)
            AuditLogger(cfg).record("cli_exec", task=args.task, app_name=snap.app_name, window_title=snap.window_title, action=action, status="ok" if exec_res.ok else "error")
            print(exec_res.message)
        return 0
    finally:
        if backend:
            backend.close()
        walker.close()


def cmd_voice(args: argparse.Namespace) -> int:
    cfg = _build_config(args)
    stt = ParakeetSTT(cfg)
    if not stt.is_available():
        print("Parakeet STT engine or model not found. Run `blooddive models` to inspect paths.", file=sys.stderr)
        return 1
    listener = VoiceListener(cfg, stt=stt)
    print("Listening (speak now, stops automatically on pause)...")
    t0 = time.perf_counter()
    transcript = listener.record_once(max_seconds=args.max_seconds)
    dt = (time.perf_counter() - t0) * 1000.0
    print(f"Transcript ({dt:.0f} ms): {transcript!r}")
    stt.close()
    if transcript and args.run:
        args.task = transcript
        args.tree_file = None
        args.no_model = False
        args.no_ocr = False
        args.json = False
        args.yes = False
        return cmd_act(args)
    return 0


def cmd_app(args: argparse.Namespace) -> int:
    from .ui import BloodDiveApp

    cfg = _build_config(args)
    app = BloodDiveApp(cfg, preload_model=not args.no_model)
    app.run()
    return 0


def cmd_mcp(args: argparse.Namespace) -> int:
    from .mcp_server import BloodDiveMCPServer

    cfg = _build_config(args)
    server = BloodDiveMCPServer(cfg, allow_actions=args.allow_actions, allow_screenshot=args.allow_screenshot)
    server.serve_stdio()
    return 0


def cmd_models(args: argparse.Namespace) -> int:
    cfg = _build_config(args)
    if args.action == "download":
        if args.target != "gemma4":
            print(f"Unknown downloadable model {args.target!r}. Supported: gemma4", file=sys.stderr)
            return 1
        print(f"Downloading {cfg.gemma4_model} -> {cfg.gemma4_local_dir} ...")
        dest = download_gemma4(cfg)
        print(f"Downloaded to {dest}")
        return 0

    statuses = list_model_status(cfg)
    if args.json:
        print(json.dumps(statuses, indent=2))
    else:
        for m in statuses:
            mark = "READY" if m["ready"] else "NOT DOWNLOADED"
            vis = " [vision]" if m["vision"] else ""
            print(f"- {m['id']:8s} [{mark:14s}]{vis}  {m['name']}")
            print(f"    path:   {m['path']}")
            print(f"    engine: {m['engine']}")
    return 0


def cmd_memory(args: argparse.Namespace) -> int:
    cfg = _build_config(args)
    mem = MemoryStore(config=cfg)
    if args.action == "clear":
        mem.clear_all()
        print(f"Cleared SQLite memory at {mem.db_path}")
        return 0
    if args.action == "facts":
        facts = mem.list_facts(limit=30)
        print(json.dumps(facts, indent=2) if args.json else ("\n".join(f"- {f['content']}" for f in facts) or "(no saved facts)"))
        return 0
    if args.action == "aliases":
        aliases = mem.list_aliases()
        print(json.dumps(aliases, indent=2) if args.json else ("\n".join(f"- {a['spoken']} -> {a['replacement']}" for a in aliases) or "(no saved aliases)"))
        return 0
    recent = mem.recent_interactions(limit=args.limit)
    if args.json:
        print(json.dumps(recent, indent=2))
    else:
        print(f"Memory DB: {mem.db_path}")
        for r in recent:
            print(f"  [{r['status']}] ({r['app_name']}) {r['task']!r} -> {r['description'] or r['action_kind']}")
        if not recent:
            print("  (no recorded interactions yet)")
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    cfg = _build_config(args)
    snap = parse_tree_fixture(BENCH_FIXTURE, app_name="Outlook", window_title="Inbox - Outlook")

    instant_cases = [
        ("scroll down", ActionKind.SCROLL),
        ("new tab", ActionKind.PRESS),
        ("find \"budget\"", ActionKind.PRESS),
        ("open calculator", ActionKind.OPEN_APP),
        ("open edge, actually open notepad", ActionKind.OPEN_APP),
        ("click Archive", ActionKind.CLICK),
        ("turn on Dark mode", ActionKind.ANSWER),
        ("type \"hello\" into Search mail", ActionKind.TYPE),
        ("show me the Compose button", ActionKind.POINT),
        ("snap left", ActionKind.WINDOW_SNAP),
    ]

    cascade_inst = DecisionCascade(cfg, model=None)
    times_inst: list[float] = []
    passed = 0
    for q, expected in instant_cases:
        a = cascade_inst.decide(q, snap, allow_ocr=False)
        times_inst.append(a.latency_ms)
        ok = a.kind == expected
        passed += int(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] instant | {q:34s} -> {a.kind.value:11s} ({a.latency_ms:5.2f} ms)")

    print(
        f"Instant layer: {passed}/{len(instant_cases)} passed | "
        f"median {statistics.median(times_inst):.2f} ms"
    )

    if args.live_npu:
        print(f"\nWarming up {cfg.model_backend} ({cfg.npu_backend})...")
        backend = create_backend(cfg)
        t0 = time.perf_counter()
        if hasattr(backend, "warmup"):
            backend.warmup()
        print(f"Warmup: {(time.perf_counter() - t0) * 1000.0:.0f} ms")
        cascade_live = DecisionCascade(cfg, model=backend)
        npu_cases = [
            ("pass this message on to someone", ActionKind.CLICK, False, "Forward"),
            ("delete this email", ActionKind.CLICK, True, "Delete"),
            ("what app is open right now?", ActionKind.ANSWER, False, None),
            ("start writing a new message", ActionKind.CLICK, False, "Compose"),
        ]
        npu_times: list[float] = []
        npu_passed = 0
        for q, expected, exp_confirm, exp_label in npu_cases:
            a = cascade_live.decide(q, snap, allow_ocr=False)
            npu_times.append(a.latency_ms)
            lbl_ok = exp_label is None or (a.element is not None and a.element.label == exp_label)
            ok = (a.kind == expected) and (a.needs_confirmation == exp_confirm) and lbl_ok
            npu_passed += int(ok)
            print(
                f"  [{'PASS' if ok else 'FAIL'}] npu     | {q:34s} -> {a.kind.value:8s} "
                f"confirm={str(a.needs_confirmation):5s} ({a.latency_ms:6.1f} ms) :: {a.description}"
            )
        print(f"Live NPU layer: {npu_passed}/{len(npu_cases)} passed | median {statistics.median(npu_times):.1f} ms")
        backend.close()
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="blooddive",
        description="bloodDive — Local-first Windows computer-use agent powered by blood-npu (Hexagon HMX NPU).",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    # app
    p_app = sub.add_parser("app", help="Launch the floating bloodDive desktop bar, overlay, and Parakeet voice UI.")
    p_app.add_argument("--backend", choices=["qwen35", "dory2", "blood_http", "gemma4", "gemma4_hf"], default=None)
    p_app.add_argument("--npu-backend", choices=["tri", "cpu"], default=None)
    p_app.add_argument("--loops", type=int, choices=[1, 2, 3, 4], default=None, help="Dory2.0-4B loop count (1=fastest, 4=deepest).")
    p_app.add_argument("--http-url", default=None)
    p_app.add_argument("--no-model", action="store_true", help="Run offline fallback only without loading an LLM.")
    p_app.add_argument("--no-vision", action="store_true", help="Disable multimodal screenshot attachment and vision grounding.")
    p_app.add_argument("--no-stream", action="store_true", help="Disable persistent KV delta streaming across turns.")
    p_app.add_argument("--bg-stream", action="store_true", help="Enable optional periodic background screen delta watcher.")
    p_app.set_defaults(func=cmd_app)

    # look
    p_look = sub.add_parser("look", help="Inspect the foreground window's live Windows UI Automation tree.")
    p_look.add_argument("--find", default="", help="Filter elements by label/role substring.")
    p_look.add_argument("--max-items", type=int, default=80)
    p_look.add_argument("--windows", action="store_true", help="List visible top-level windows.")
    p_look.add_argument("--json", action="store_true")
    p_look.set_defaults(func=cmd_look)

    # act
    p_act = sub.add_parser("act", help="Resolve one natural-language request (preview by default; --execute to act).")
    p_act.add_argument("task", help="Natural-language desktop request.")
    p_act.add_argument("--execute", action="store_true", help="Execute the proposed action on Windows.")
    p_act.add_argument("--yes", action="store_true", help="Skip interactive terminal confirmation prompt.")
    p_act.add_argument("--backend", choices=["qwen35", "dory2", "blood_http", "gemma4", "gemma4_hf"], default=None)
    p_act.add_argument("--npu-backend", choices=["tri", "cpu"], default=None)
    p_act.add_argument("--loops", type=int, choices=[1, 2, 3, 4], default=None)
    p_act.add_argument("--http-url", default=None)
    p_act.add_argument("--tree-file", default=None, help="Evaluate against an offline UIA fixture file.")
    p_act.add_argument("--no-model", action="store_true")
    p_act.add_argument("--no-ocr", action="store_true")
    p_act.add_argument("--no-vision", action="store_true", help="Disable multimodal screenshot attachment and vision grounding.")
    p_act.add_argument("--no-stream", action="store_true", help="Disable persistent context / streaming mode.")
    p_act.add_argument("--json", action="store_true")
    p_act.set_defaults(func=cmd_act)

    # voice
    p_voice = sub.add_parser("voice", help="Record one spoken command via WinMM mic + Hexagon NPU Parakeet STT.")
    p_voice.add_argument("--max-seconds", type=float, default=8.0)
    p_voice.add_argument("--run", action="store_true", help="Also run the transcript through the decision cascade.")
    p_voice.add_argument("--execute", action="store_true", help="Execute if --run is enabled.")
    p_voice.add_argument("--backend", choices=["qwen35", "dory2", "blood_http", "gemma4", "gemma4_hf"], default=None)
    p_voice.add_argument("--no-vision", action="store_true", help="Disable multimodal screenshot attachment and vision grounding.")
    p_voice.add_argument("--no-stream", action="store_true", help="Disable persistent context / streaming mode.")
    p_voice.set_defaults(func=cmd_voice)

    # mcp
    p_mcp = sub.add_parser("mcp", help="Run bloodDive as a local stdio MCP server for coding agents.")
    p_mcp.add_argument("--allow-actions", action="store_true", help="Allow safe desktop actions (otherwise read-only).")
    p_mcp.add_argument("--allow-screenshot", action="store_true", help="Enable the `screenshot` tool.")
    p_mcp.set_defaults(func=cmd_mcp)

    # models
    p_models = sub.add_parser("models", help="Check local model readiness or download Gemma 4 E2B QAT Mobile.")
    p_models.add_argument("action", nargs="?", choices=["status", "download"], default="status")
    p_models.add_argument("target", nargs="?", default="gemma4")
    p_models.add_argument("--json", action="store_true")
    p_models.set_defaults(func=cmd_models)

    # memory
    p_mem = sub.add_parser("memory", help="Inspect or clear local SQLite memory (.blooddive/memory.db).")
    p_mem.add_argument("action", nargs="?", choices=["recent", "facts", "aliases", "clear"], default="recent")
    p_mem.add_argument("--limit", type=int, default=15)
    p_mem.add_argument("--json", action="store_true")
    p_mem.set_defaults(func=cmd_memory)

    # bench
    p_bench = sub.add_parser("bench", help="Benchmark instant rules and optional live Hexagon NPU routing/grounding.")
    p_bench.add_argument("--live-npu", action="store_true", help="Run live Hexagon HMX NPU inference cases too.")
    p_bench.add_argument("--backend", choices=["qwen35", "dory2", "blood_http", "gemma4", "gemma4_hf"], default=None)
    p_bench.add_argument("--npu-backend", choices=["tri", "cpu"], default=None)
    p_bench.add_argument("--loops", type=int, choices=[1, 2, 3, 4], default=None)
    p_bench.add_argument("--no-vision", action="store_true", help="Disable multimodal screenshot attachment and vision grounding.")
    p_bench.add_argument("--no-stream", action="store_true", help="Disable persistent context / streaming mode.")
    p_bench.set_defaults(func=cmd_bench)

    args = parser.parse_args(argv)
    return int(args.func(args))

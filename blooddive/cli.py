"""Command-line interface for bloodDive."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Optional

from .cascade import DecisionCascade, screen_signature
from .executor import WindowsExecutor, is_escape_pressed, settle_delay_ms
from .memory import MemoryStore
from .models import create_backend, create_escalation_backend, download_gemma4, list_model_status
from .safety import READ_ONLY_ACTIONS, SafetyDecision, evaluate_safety
from .screen import UIAWalker, list_visible_windows, parse_tree_fixture
from .types import ActionKind, AppPolicy, AuditLogger, Config, ProposedAction, StepRecord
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


def _positive_int(raw: str) -> int:
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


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
    if getattr(args, "single_step", False) or getattr(args, "no_multi_step", False):
        cfg.enable_multi_step = False
    if getattr(args, "max_steps", None) is not None:
        cfg.max_steps_per_task = args.max_steps
    if getattr(args, "no_decision_readout", False):
        cfg.enable_decision_readout = False
    if getattr(args, "decision_readout", False):
        cfg.enable_decision_readout = True
        cfg.force_decision_readout = True
    if getattr(args, "escalate", None) is not None:
        cfg.decision_escalation_backend = args.escalate
    if getattr(args, "escalate_loops", None) is not None:
        cfg.decision_escalation_loops = int(args.escalate_loops)
    if getattr(args, "decision_threshold", None) is not None:
        cfg.decision_confidence_threshold = float(args.decision_threshold)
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


def _print_action(action: ProposedAction, dec: SafetyDecision, as_json: bool, step: int = 0, max_steps: int = 0) -> None:
    """Print one proposal; `step > 0` adds the multi-step `[Step n/max]` prefix."""
    if as_json:
        out = action.to_dict()
        if step:
            out["step"] = step
        out["safety"] = {
            "blocked": dec.blocked,
            "block_reason": dec.block_reason,
            "needs_confirmation": dec.needs_confirmation,
            "confirmation_reason": dec.confirmation_reason,
        }
        print(json.dumps(out, indent=2))
        return

    flag = " [CONFIRM]" if dec.needs_confirmation else (" [BLOCKED]" if dec.blocked else "")
    thought = f"thought: {action.thought} -> " if action.thought else ""
    prefix = f"[Step {step}/{max_steps}] {thought}" if step else ""
    print(f"{prefix}[{action.stage} · {action.latency_ms:.1f} ms] {action.kind.value}{flag}: {action.description}")
    if thought and not step:
        print(f"  thought: {action.thought}")
    if action.text:
        print(f"  -> {action.text}")
    if dec.confirmation_reason:
        print(f"  safety: {dec.confirmation_reason}")


def _settle(delay_ms: int) -> bool:
    """Wait for the UI to settle; returns False as soon as the user presses Esc."""
    deadline = time.monotonic() + delay_ms / 1000.0
    while time.monotonic() < deadline:
        if is_escape_pressed():
            return False
        time.sleep(0.03)
    return True


def cmd_act(args: argparse.Namespace) -> int:
    cfg = _build_config(args)
    if args.execute:
        cfg.policy = AppPolicy.ALLOW_ALL
    # A fixture never changes, so there is nothing to re-observe after the first action
    multi = bool(args.execute and cfg.enable_multi_step and not args.tree_file)
    max_steps = cfg.max_steps_per_task if multi else 1

    walker = UIAWalker()
    backend = None
    escalator = None
    try:
        if not args.no_model:
            backend = create_backend(cfg)
            escalator = create_escalation_backend(cfg)

        memory = MemoryStore(config=cfg)
        cascade = DecisionCascade(cfg, model=backend, memory=memory, escalator=escalator)
        executor = WindowsExecutor(cfg)
        audit = AuditLogger(cfg)

        goal = args.task
        goal_step = 1  # Restarts at 1 for a compound remainder so it can use the instant layer
        history: list[StepRecord] = []
        for step in range(1, max_steps + 1):
            if args.tree_file:
                snap = parse_tree_fixture(Path(args.tree_file).read_text(encoding="utf-8"))
            else:
                snap = walker.snapshot(use_cache=False)

            action = cascade.decide(
                goal,
                snap,
                allow_ocr=not args.no_ocr,
                history=history,
                step_num=goal_step,
                max_steps=goal_step + max_steps - step,
            )
            dec = evaluate_safety(action, snap, goal, cfg, set())
            _print_action(action, dec, args.json, step=step if multi else 0, max_steps=max_steps)

            if not args.execute or dec.blocked or action.kind in READ_ONLY_ACTIONS:
                return 0
            if dec.needs_confirmation and not args.yes:
                ans = input(f"Confirm risky action ({dec.confirmation_reason})? [y/N]: ").strip().lower()
                if ans not in ("y", "yes"):
                    print("Cancelled.")
                    return 0
            exec_res = executor.execute(action, snap=snap)
            audit.record("cli_exec", task=goal, app_name=snap.app_name, window_title=snap.window_title, action=action, status="ok" if exec_res.ok else "error")
            print(exec_res.message)

            if not multi or not exec_res.ok or (action.done and not action.remainder):
                return 0
            if step == max_steps:
                print(f"Stopped after {max_steps} steps without confirming the goal was complete.")
                return 0

            if action.remainder:
                goal, goal_step, history = action.remainder, 1, []
            else:
                history.append(
                    StepRecord(
                        step=goal_step,
                        action_kind=action.kind.value,
                        description=action.description,
                        thought=action.thought,
                        result=exec_res.message,
                        app_name=snap.app_name,
                        window_title=snap.window_title,
                        screen_sig=screen_signature(snap),
                        tool_name=action.tool_name,
                    )
                )
                goal_step += 1
            if not _settle(settle_delay_ms(action.kind, action.element)):
                print("Stopped (Esc).")
                return 0
        return 0
    finally:
        if escalator:
            escalator.close()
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
        escalator = create_escalation_backend(cfg)
        t0 = time.perf_counter()
        if hasattr(backend, "warmup"):
            backend.warmup()
        print(f"Warmup: {(time.perf_counter() - t0) * 1000.0:.0f} ms")
        cascade_live = DecisionCascade(cfg, model=backend, escalator=escalator)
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
        if escalator:
            escalator.close()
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
    p_app.add_argument("--no-multi-step", action="store_true", help="Stop after one model-planned action instead of continuing until the goal is done.")
    p_app.add_argument("--decision-readout", action="store_true", help="Force single-pass logit decision readout (even on gemma4).")
    p_app.add_argument("--no-decision-readout", action="store_true", help="Disable single-pass logit decision readout.")
    p_app.add_argument("--escalate", choices=["none", "dory2", "gemma4"], default=None, help="Secondary decider for low-confidence steps.")
    p_app.add_argument("--escalate-loops", type=int, choices=[1, 2, 3, 4], default=None)
    p_app.add_argument("--decision-threshold", type=float, default=None)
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
    p_act.add_argument("--max-steps", type=_positive_int, default=None, metavar="N", help="Maximum steps with --execute (default: 15).")
    p_act.add_argument("--single-step", action="store_true", help="With --execute, run exactly one action and stop.")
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
    p_act.add_argument("--decision-readout", action="store_true", help="Force single-pass logit decision readout (even on gemma4).")
    p_act.add_argument("--no-decision-readout", action="store_true", help="Disable single-pass logit decision readout (use generative JSON/tools).")
    p_act.add_argument("--escalate", choices=["none", "dory2", "gemma4"], default=None, help="Secondary decider for low-confidence steps.")
    p_act.add_argument("--escalate-loops", type=int, choices=[1, 2, 3, 4], default=None, help="Dory2.0-4B loop depth on escalated steps (default: 4).")
    p_act.add_argument("--decision-threshold", type=float, default=None, help="Escalate when primary top-1 probability < threshold (default: 0.50).")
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
    p_bench.add_argument("--decision-readout", action="store_true", help="Force single-pass logit decision readout.")
    p_bench.add_argument("--no-decision-readout", action="store_true", help="Disable single-pass logit decision readout.")
    p_bench.add_argument("--escalate", choices=["none", "dory2", "gemma4"], default=None, help="Secondary decider for low-confidence steps.")
    p_bench.add_argument("--escalate-loops", type=int, choices=[1, 2, 3, 4], default=None)
    p_bench.add_argument("--decision-threshold", type=float, default=None)
    p_bench.set_defaults(func=cmd_bench)

    args = parser.parse_args(argv)
    return int(args.func(args))

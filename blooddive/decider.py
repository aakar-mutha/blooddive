"""Single-pass confidence-gated decision readout for bloodDive.

Replaces fragile multi-token JSON generation for routing, dense UIA control selection,
multi-step `goal_done?` verification, scroll direction, and semantic safety gating with
MOBIUS / DecisionFormer-style single-pass next-token logit scoring over unambiguous codes.

Generative decoding is reserved strictly for open-ended payloads (text to type, URLs,
keyboard shortcuts, app names, and natural-language answers).
"""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol

from .cascade import _extract_json_object, _format_controls, rank_candidates
from .types import ActionKind, Config, ProposedAction, ScreenSnapshot, StepRecord, UIElement


# Unambiguous single-token option codes:
#   - '0' is always reserved for NONE / abstain
#   - 'A'..'Z' (26) + safe lowercase excluding 'i', 'l', 'o' (23) = 49 clickable UIA controls
NONE_CODE = "0"
SAFE_OPTION_CODES: tuple[str, ...] = tuple(
    [chr(ord("A") + i) for i in range(26)]
    + [c for c in "abcdefghjkmnpqrstuvwxyz"]
)


@dataclass(frozen=True)
class ScoredToken:
    token: str
    token_id: int
    logit: float
    prob: float


@dataclass
class DecisionResult:
    code: str
    value: str
    prob_raw: float
    prob_norm: float
    margin: float
    top_candidates: list[tuple[str, float]] = field(default_factory=list)
    latency_ms: float = 0.0
    model_name: str = ""
    escalated: bool = False


class ScoringBackend(Protocol):
    name: str
    supports_decision_scoring: bool

    def score_prompt(
        self,
        prompt: str,
        image: Optional[tuple[bytes, int, int]] = None,
    ) -> list[ScoredToken]:
        ...


_SCORE_LINE_RE = re.compile(
    r"^SCORE\s+\d+\s+(\d+)\s+(-?\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)\s+'(.*)'\s*$"
)


def parse_score_reply(raw: str) -> list[ScoredToken]:
    """Parse `SCORE <rank> <id> <logit> <prob> '<escaped>'` lines from blood-npu engines."""
    out: list[ScoredToken] = []
    for line in (raw or "").splitlines():
        m = _SCORE_LINE_RE.match(line.strip())
        if not m:
            continue
        tok_id = int(m.group(1))
        logit = float(m.group(2))
        prob = float(m.group(3))
        esc = m.group(4)
        tok = (
            esc.replace("\\n", "\n")
            .replace("\\r", "\r")
            .replace("\\t", "\t")
            .replace("\\'", "'")
            .replace("\\\\", "\\")
        )
        out.append(ScoredToken(token=tok, token_id=tok_id, logit=logit, prob=prob))
    return out


def _select_from_scores(
    scored: list[ScoredToken],
    code_map: dict[str, str],
    model_name: str,
    latency_ms: float,
    case_insensitive: bool = False,
) -> DecisionResult:
    """Filter top-k scored tokens to valid option codes and compute constrained softmax & margin."""
    # Deduplicate by normalized code, preserving highest logit
    best_by_code: dict[str, ScoredToken] = {}
    for st in scored:
        cand = st.token.strip()
        if not cand:
            continue
        if cand in code_map:
            key = cand
        elif case_insensitive and cand.upper() in code_map:
            key = cand.upper()
        else:
            continue
        prev = best_by_code.get(key)
        if prev is None or st.logit > prev.logit:
            best_by_code[key] = st

    if not best_by_code:
        # No valid code appeared in top-k: return low-confidence fallback
        fallback_code = NONE_CODE if NONE_CODE in code_map else next(iter(code_map))
        return DecisionResult(
            code=fallback_code,
            value=code_map[fallback_code],
            prob_raw=0.0,
            prob_norm=0.0,
            margin=0.0,
            top_candidates=[],
            latency_ms=latency_ms,
            model_name=model_name,
        )

    ranked = sorted(best_by_code.items(), key=lambda kv: kv[1].logit, reverse=True)
    max_lg = ranked[0][1].logit
    exps = [math.exp(st.logit - max_lg) for _, st in ranked]
    z = sum(exps) or 1.0
    probs_norm = [e / z for e in exps]

    top_code, top_st = ranked[0]
    margin = (ranked[0][1].logit - ranked[1][1].logit) if len(ranked) >= 2 else 10.0
    top_cands = [(code_map[c], round(p, 4)) for (c, _), p in zip(ranked[:3], probs_norm[:3])]

    return DecisionResult(
        code=top_code,
        value=code_map[top_code],
        prob_raw=float(top_st.prob),
        prob_norm=float(probs_norm[0]),
        margin=float(margin),
        top_candidates=top_cands,
        latency_ms=latency_ms,
        model_name=model_name,
    )


def _format_history_compact(history: Optional[list[StepRecord]], limit: int = 5) -> str:
    if not history:
        return "(none)"
    lines: list[str] = []
    for rec in history[-limit:]:
        where = f" in {rec.app_name}" if rec.app_name else ""
        res = f" -> {rec.result[:80]}" if rec.result else ""
        lines.append(f"{rec.step}. {rec.description[:80]}{where}{res}")
    return "\n".join(lines)


def _extract_json_array(raw: str) -> list[str]:
    """Parse a compact JSON list of subgoal strings from a small LLM reply."""
    text = (raw or "").strip()
    if not text:
        return []
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()
    start = text.find("[")
    end = text.rfind("]")
    if start != -1 and end > start:
        try:
            arr = json.loads(text[start : end + 1])
            if isinstance(arr, list):
                cleaned = [str(item).strip() for item in arr if str(item).strip()]
                if cleaned:
                    return cleaned[:6]
        except Exception:
            pass
    # Fallback: numbered lines ("1. ...\n2. ...")
    lines = []
    for ln in text.splitlines():
        m = re.match(r"^\s*(?:\d+[.)]|[-*])\s+(.+)$", ln.strip())
        if m and m.group(1).strip():
            lines.append(m.group(1).strip().strip('"'))
    return lines[:6]


class DecisionReadoutEngine:
    """Confidence-gated single-pass decision engine for bloodDive.

    Runs fast single-pass logit scoring on `primary` (e.g., Qwen3.5-0.8B ~250 ms) and optionally
    escalates low-confidence decisions (`prob_raw < threshold`) to `escalator` (e.g., Dory2.0-4B
    at 4 loops or Gemma-4-E2B).
    """

    def __init__(
        self,
        primary: Any,
        config: Config,
        escalator: Optional[Any] = None,
    ) -> None:
        self.primary = primary
        self.config = config
        self.escalator = escalator

    def _score_choice(
        self,
        prompt: str,
        code_map: dict[str, str],
        *,
        case_insensitive: bool = False,
        image: Optional[tuple[bytes, int, int]] = None,
        allow_escalation: bool = True,
    ) -> DecisionResult:
        t0 = time.perf_counter()
        scored = self.primary.score_prompt(prompt, image=image)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        res = _select_from_scores(
            scored,
            code_map,
            model_name=getattr(self.primary, "name", "primary"),
            latency_ms=dt_ms,
            case_insensitive=case_insensitive,
        )

        threshold = float(getattr(self.config, "decision_confidence_threshold", 0.50))
        min_margin = float(getattr(self.config, "decision_margin_threshold", 0.70))
        uncertain = res.prob_raw < threshold or res.margin < min_margin
        if (
            allow_escalation
            and self.escalator is not None
            and getattr(self.escalator, "supports_decision_scoring", False)
            and uncertain
        ):
            t1 = time.perf_counter()
            esc_img = image if getattr(self.escalator, "supports_vision", False) else None
            esc_scored = self.escalator.score_prompt(prompt, image=esc_img)
            esc_ms = (time.perf_counter() - t1) * 1000.0
            esc_res = _select_from_scores(
                esc_scored,
                code_map,
                model_name=getattr(self.escalator, "name", "escalator"),
                latency_ms=dt_ms + esc_ms,
                case_insensitive=case_insensitive,
            )
            esc_res.escalated = True
            return esc_res

        return res

    # ------------------------------------------------------------------
    # Single-pass decision primitives
    # ------------------------------------------------------------------

    def check_needs_plan(
        self,
        task: str,
        snap: ScreenSnapshot,
        image: Optional[tuple[bytes, int, int]] = None,
    ) -> DecisionResult:
        """Decision-model Step-1 gate: does `task` require multiple sequential UI steps?"""
        prompt = (
            "Classify whether this Windows desktop user request is a SINGLE action or a MULTI-STEP sequence. Reply with ONLY Y or N.\n"
            f"Current App: {snap.app_name or 'Desktop'} | Window: {snap.window_title or '(none)'}\n"
            f"User Request: {task}\n"
            "Examples:\n"
            "- 'delete this email' -> N (one click)\n"
            "- 'start writing a new message' -> N (one click on Compose)\n"
            "- 'use the work profile and go to google.com' -> Y (step 1: click Work profile, step 2: open google.com)\n"
            "- 'open settings and turn on dark mode' -> Y (step 1: open Settings, step 2: toggle Dark mode)\n"
            "Question: Does the User Request above require 2 or more sequential steps?\n"
            "Y) Yes, 2+ sequential steps\n"
            "N) No, 1 single step\n"
            "Answer (Y or N):"
        )
        return self._score_choice(prompt, {"Y": "YES", "N": "NO"}, case_insensitive=True, image=image)

    def plan_subgoals(
        self,
        task: str,
        snap: ScreenSnapshot,
    ) -> list[str]:
        """Use the fast primary LLM once to split a multi-step goal into 2-5 concise ordered subgoals."""
        enabled = [e for e in snap.elements if e.is_enabled]
        controls_str = _format_controls(rank_candidates(enabled, task, limit=24))
        sys_p = (
            'Windows desktop task planner. Split the Goal into 2 to 5 short, atomic, ordered UI subgoals. '
            'Reply with ONLY a JSON array of strings, e.g. ["Click Work profile", "Go to https://google.com"]. '
            'Keep each subgoal to one concrete action (click, open_url, open_app, type, scroll, or press).'
        )
        user_p = (
            f"App: {snap.app_name or 'Desktop'} | Window: {snap.window_title or '(none)'}\n"
            f"Visible Controls:\n{controls_str}\n"
            f"Goal: {task}"
        )
        raw = self.primary.generate(sys_p, user_p, max_tokens=96)
        steps = _extract_json_array(raw)
        return steps if len(steps) >= 2 else [task]

    def check_subgoal_done(
        self,
        subgoal: str,
        snap: ScreenSnapshot,
        history: Optional[list[StepRecord]] = None,
        image: Optional[tuple[bytes, int, int]] = None,
    ) -> DecisionResult:
        """Binary Y/N decision model: is this specific atomic `subgoal` ALREADY satisfied on screen?"""
        enabled = [e for e in snap.elements if e.is_enabled]
        controls_str = _format_controls(rank_candidates(enabled, subgoal, limit=8))
        hist_str = _format_history_compact(history)
        prev_win = (
            f"{history[-1].app_name or 'Desktop'} | {history[-1].window_title or '(none)'}"
            if history
            else "(initial screen)"
        )
        prompt = (
            "Windows desktop step verifier. Reply with ONLY Y or N.\n"
            f"Subgoal: {subgoal}\n"
            f"Before: {prev_win}\n"
            f"Actions taken:\n{hist_str}\n"
            f"Now: {snap.app_name or 'Desktop'} | Window: {snap.window_title or '(none)'}\n"
            f"Top Controls Now:\n{controls_str}\n"
            "Question: Has the Subgoal above ALREADY been completed (either already true before, or completed by the Actions taken above)?\n"
            "Y) Yes, this subgoal is already done\n"
            "N) No, this subgoal has NOT been done yet\n"
            "Answer (Y or N):"
        )
        return self._score_choice(prompt, {"Y": "YES", "N": "NO"}, case_insensitive=True, image=image)

    def check_goal_done(
        self,
        task: str,
        snap: ScreenSnapshot,
        history: list[StepRecord],
        image: Optional[tuple[bytes, int, int]] = None,
    ) -> DecisionResult:
        enabled = [e for e in snap.elements if e.is_enabled]
        controls_str = _format_controls(rank_candidates(enabled, task, limit=32))
        hist_str = _format_history_compact(history)
        prompt = (
            "Windows desktop completion verifier. Reply with ONLY Y or N.\n"
            f"App: {snap.app_name or 'Desktop'} | Window: {snap.window_title or '(none)'}\n"
            f"Visible Controls:\n{controls_str}\n"
            f"Goal: {task}\n"
            f"Steps already taken:\n{hist_str}\n"
            "Question: Does the current screen prove that the ENTIRE Goal is ALREADY complete?\n"
            "Y) Yes, the goal is already complete on screen\n"
            "N) No, more steps are still required\n"
            "Answer (Y or N):"
        )
        return self._score_choice(prompt, {"Y": "YES", "N": "NO"}, case_insensitive=True, image=image)

    def route_action(
        self,
        task: str,
        snap: ScreenSnapshot,
        history: Optional[list[StepRecord]] = None,
        allow_done: bool = False,
        image: Optional[tuple[bytes, int, int]] = None,
    ) -> DecisionResult:
        actions: list[tuple[str, str]] = [
            ("click", "Click a visible UI control (button, link, tab, profile, toggle, Compose/Reply/New)"),
            ("type", "Type specific text into an already-visible Edit/ComboBox input field"),
            ("scroll", "Scroll the current window"),
            ("press", "Press a keyboard key or shortcut"),
            ("open_app", "Launch or switch to a different Windows app"),
            ("open_url", "Navigate the browser to a URL"),
            ("ask", "Target is missing/disabled or clarification is needed"),
        ]
        if allow_done:
            actions.append(("done", "Goal is already complete on this screen"))

        codes = [chr(ord("A") + i) for i in range(len(actions))]
        code_map = {codes[i]: act for i, (act, _) in enumerate(actions)}
        enabled = [e for e in snap.elements if e.is_enabled]
        controls_str = _format_controls(rank_candidates(enabled, task, limit=36))
        opts_str = "\n".join(f"{codes[i]}) {act}: {desc}" for i, (act, desc) in enumerate(actions))
        hist_block = f"\nSteps already taken:\n{_format_history_compact(history)}" if history else ""
        prompt = (
            f"Windows UI decision classifier. Reply with ONLY ONE uppercase letter (A-{codes[-1]}).\n"
            "Rule: Choose ONLY the single immediate next step. If the goal has multiple steps and an earlier step "
            "(such as clicking a profile, button, toggle, or menu item visible on this screen) is not done yet, choose A (click) first.\n"
            f"App: {snap.app_name or 'Desktop'} | Window: {snap.window_title or '(none)'}\n"
            f"Visible Controls:\n{controls_str}{hist_block}\n\n"
            f"Goal: {task}\n"
            f"Which action should be taken next?\n{opts_str}\n"
            f"Answer (one letter):"
        )
        return self._score_choice(prompt, code_map, case_insensitive=True, image=image)

    def select_uia_control(
        self,
        task: str,
        snap: ScreenSnapshot,
        *,
        only_inputs: bool = False,
        habit_counts: Optional[dict[str, int]] = None,
        image: Optional[tuple[bytes, int, int]] = None,
    ) -> tuple[DecisionResult, dict[str, UIElement]]:
        """Select a clickable or input UIA control (up to 49 enabled controls, plus '0' = NONE)."""
        enabled = [
            e for e in snap.elements
            if e.is_enabled and not e.is_password and e.role not in ("Window", "Pane", "Group", "Document")
        ]
        if only_inputs:
            inputs = [e for e in enabled if e.role in ("Edit", "ComboBox")]
            if inputs:
                enabled = inputs

        # Rank controls by relevance while keeping up to 49 enabled controls (no 24-control cliff),
        # so the likeliest targets sit in uppercase A..Z instead of buried after window chrome.
        enabled = rank_candidates(enabled, task, limit=len(SAFE_OPTION_CODES), habit_counts=habit_counts)

        code_map: dict[str, str] = {NONE_CODE: "NONE"}
        elem_map: dict[str, UIElement] = {}
        lines: list[str] = [f"{NONE_CODE}) None of the above — target is not present on this screen"]
        for idx, el in enumerate(enabled):
            code = SAFE_OPTION_CODES[idx]
            code_map[code] = el.id
            elem_map[el.id] = el
            lbl = (el.label or "").replace("\n", " ").strip()[:60]
            val = (el.value or "").replace("\n", " ").strip()[:30]
            val_part = f" val={val!r}" if val and val.lower() != lbl.lower() else ""
            foc_part = " *focused*" if el.has_focus else ""
            lines.append(f'{code}) {el.role} "{lbl}"{val_part}{foc_part}')

        extra_rule = (
            "Never choose the browser 'Address and search bar' for an in-page search query when a site Search box exists.\n"
            if only_inputs
            else ""
        )
        prompt = (
            f"Windows UI control selector. Reply with ONLY the single option code ({NONE_CODE} if target is not present).\n"
            f"{extra_rule}"
            f"App: {snap.app_name or 'Desktop'} | Window: {snap.window_title or '(none)'}\n"
            f"User request: {task}\n"
            f"Options:\n" + "\n".join(lines) + "\n"
            "Answer (one character):"
        )
        res = self._score_choice(prompt, code_map, case_insensitive=False, image=image)
        return res, elem_map

    def select_scroll_direction(
        self,
        task: str,
        snap: ScreenSnapshot,
    ) -> DecisionResult:
        code_map = {"U": "up", "D": "down", "L": "left", "R": "right"}
        prompt = (
            "Windows scroll direction selector. Reply with ONLY one letter: U, D, L, or R.\n"
            f"App: {snap.app_name or 'Desktop'} | Window: {snap.window_title or '(none)'}\n"
            f"User request: {task}\n"
            "U) up\nD) down\nL) left\nR) right\n"
            "Answer (U, D, L, or R):"
        )
        return self._score_choice(prompt, code_map, case_insensitive=True, allow_escalation=False)

    def check_safety_risk(
        self,
        task: str,
        action_desc: str,
        snap: ScreenSnapshot,
    ) -> DecisionResult:
        prompt = (
            "Windows desktop safety verifier. Reply with ONLY Y or N.\n"
            f"App: {snap.app_name or 'Desktop'} | Window: {snap.window_title or '(none)'}\n"
            f"User request: {task}\n"
            f"Proposed action: {action_desc}\n"
            "Is this action irreversible or high-risk (permanent delete, empty trash, send email/message, pay, submit, execute shell command)? "
            "Reversible actions like saving a draft, archiving, opening an app, or scrolling are N.\n"
            "Answer (Y or N):"
        )
        return self._score_choice(prompt, {"Y": "YES", "N": "NO"}, case_insensitive=True, allow_escalation=False)

    # ------------------------------------------------------------------
    # Compact payload extraction (generative, ONLY when needed)
    # ------------------------------------------------------------------

    def _extract_payload(self, kind: str, task: str, snap: ScreenSnapshot, history: Optional[list[StepRecord]]) -> dict[str, Any]:
        hist = f"\nSteps taken:\n{_format_history_compact(history)}" if history else ""
        if kind == "type":
            sys_p = (
                'Extract the text to type. Reply with ONLY ONE JSON object: {"text":"exact text to type","submit":false}. '
                "Set submit:true only if asked to search, send, or submit."
            )
        elif kind == "open_url":
            sys_p = 'Extract the destination URL. Reply with ONLY ONE JSON object: {"url":"https://..."}.'
        elif kind == "open_app":
            sys_p = 'Extract the Windows app name to open. Reply with ONLY ONE JSON object: {"app":"App Name"}.'
        elif kind == "press":
            sys_p = 'Extract the keyboard shortcut keys. Reply with ONLY ONE JSON object: {"keys":["ctrl","t"]}.'
        else:
            return {}
        user_p = f"App: {snap.app_name or 'Desktop'} | Window: {snap.window_title or '(none)'}{hist}\nGoal: {task}"
        raw = self.primary.generate(sys_p, user_p, max_tokens=48)
        return _extract_json_object(raw) or {}

    # ------------------------------------------------------------------
    # Full single-step decision pipeline
    # ------------------------------------------------------------------

    def decide_step(
        self,
        task: str,
        snap: ScreenSnapshot,
        *,
        history: Optional[list[StepRecord]] = None,
        step_num: int = 1,
        habit_counts: Optional[dict[str, int]] = None,
        image: Optional[tuple[bytes, int, int]] = None,
        multi_step: bool = True,
        plan: Optional[list[str]] = None,
        plan_cursor: int = 0,
    ) -> tuple[ProposedAction, Optional[list[str]], int]:
        """Decide the next action using single-pass logit scoring + decision-gated planning.

        Returns `(action, active_plan_or_None, plan_cursor)` so the caller can carry the Step-1 plan
        and verified progress cursor across steps without re-planning.
        """
        continuing = step_num > 1 or bool(history)
        abstain_floor = float(getattr(self.config, "decision_abstain_threshold", 0.45))
        confirm_floor = float(getattr(self.config, "decision_confirm_threshold", 0.70))
        active_plan = list(plan) if plan else None
        cursor = max(0, int(plan_cursor))
        active_task = task
        plan_note = ""
        more_subgoals_remain = False

        # 0. Step-1 decision-model gate: decide whether this goal needs a multi-step subgoal plan
        #    (replaces static multi-step regex routing with a single-pass Y/N decision model!).
        if multi_step and not continuing and active_plan is None:
            plan_gate = self.check_needs_plan(task, snap, image=image)
            if plan_gate.value == "YES" and plan_gate.prob_raw >= abstain_floor:
                generated = self.plan_subgoals(task, snap)
                if len(generated) >= 2:
                    active_plan = generated
                    cursor = 0

        # 1. If a multi-step plan is active, advance `cursor` on Step 2+ using binary Y/N
        #    `check_subgoal_done` (Step 1 starts at cursor=0 since the plan was just made for this screen).
        if multi_step and active_plan and len(active_plan) >= 2:
            last_done_res: Optional[DecisionResult] = None
            if continuing:
                while cursor < len(active_plan):
                    sg_done = self.check_subgoal_done(active_plan[cursor], snap, history=history, image=image)
                    if sg_done.value == "YES" and sg_done.prob_raw >= abstain_floor:
                        last_done_res = sg_done
                        cursor += 1
                    else:
                        break
            if cursor >= len(active_plan):
                p_done = last_done_res.prob_raw if last_done_res else 0.90
                m_done = last_done_res.margin if last_done_res else 1.0
                esc_done = last_done_res.escalated if last_done_res else False
                return (
                    ProposedAction(
                        kind=ActionKind.DONE,
                        description="Goal complete",
                        stage="decision_esc" if esc_done else "decision",
                        confidence=p_done,
                        text=f"All {len(active_plan)} planned steps verified complete on {snap.app_name or 'screen'} (p={p_done:.2f}).",
                        thought=f"plan_complete {len(active_plan)}/{len(active_plan)} p={p_done:.2f} margin={m_done:.2f}",
                        done=True,
                    ),
                    active_plan,
                    cursor,
                )
            active_task = active_plan[cursor]
            more_subgoals_remain = (cursor + 1) < len(active_plan)
            plan_note = f"[plan {cursor + 1}/{len(active_plan)}: {active_task}] "
        elif continuing and multi_step and history:
            # No multi-step plan active: verify `goal_done?` directly via single-pass Y/N readout
            done_res = self.check_goal_done(task, snap, history, image=image)
            if done_res.value == "YES" and done_res.prob_raw >= abstain_floor:
                return (
                    ProposedAction(
                        kind=ActionKind.DONE,
                        description="Goal complete",
                        stage="decision_esc" if done_res.escalated else "decision",
                        confidence=done_res.prob_raw,
                        text=f"Verified complete on {snap.app_name or 'screen'} (p={done_res.prob_raw:.2f}).",
                        thought=f"goal_done=Y p={done_res.prob_raw:.2f} margin={done_res.margin:.2f}",
                        done=True,
                    ),
                    active_plan,
                    cursor,
                )

        # 2. Route the atomic active subgoal (NOT the distracting compound goal!) via single-pass choice
        route_res = self.route_action(
            active_task,
            snap,
            history=None if active_plan else history,
            allow_done=continuing and not active_plan,
            image=image,
        )
        act = route_res.value
        stage = "decision_esc" if route_res.escalated else "decision"
        step_done = (not multi_step) or (not more_subgoals_remain and not active_plan)

        if act == "done":
            return (
                ProposedAction(
                    kind=ActionKind.DONE,
                    description="Goal complete",
                    stage=stage,
                    confidence=route_res.prob_raw,
                    text=f"Completed {task!r}.",
                    thought=f"{plan_note}route=done p={route_res.prob_raw:.2f}",
                    done=True,
                ),
                active_plan,
                cursor,
            )

        if act == "ask":
            return (
                ProposedAction(
                    kind=ActionKind.ASK,
                    description="Target missing or clarification needed",
                    stage=stage,
                    confidence=route_res.prob_raw,
                    text=f"I'm not sure how to proceed with {active_task!r} on {snap.app_name or 'this screen'}.",
                    thought=f"{plan_note}route=ask p={route_res.prob_raw:.2f}",
                    done=True,
                ),
                active_plan,
                cursor,
            )

        if act == "scroll":
            dir_res = self.select_scroll_direction(active_task, snap)
            return (
                ProposedAction(
                    kind=ActionKind.SCROLL,
                    description=f"Scroll {dir_res.value}",
                    stage=stage,
                    confidence=min(route_res.prob_raw, dir_res.prob_raw),
                    direction=dir_res.value,
                    amount=4,
                    thought=f"{plan_note}route=scroll({dir_res.value}) p={route_res.prob_raw:.2f}",
                    done=step_done,
                ),
                active_plan,
                cursor,
            )

        if act == "click":
            ctrl_res, elem_map = self.select_uia_control(
                active_task, snap, only_inputs=False, habit_counts=habit_counts, image=image
            )
            c_stage = "decision_esc" if (route_res.escalated or ctrl_res.escalated) else "decision"
            # Confidence-gated abstention: prevents low-confidence misclicks on missing targets!
            if ctrl_res.value == "NONE" or (not ctrl_res.escalated and ctrl_res.prob_raw < abstain_floor):
                why = (
                    f"{plan_note}uia_target=NONE p={ctrl_res.prob_raw:.2f}"
                    if ctrl_res.value == "NONE"
                    else f"{plan_note}uia_target={ctrl_res.value} p={ctrl_res.prob_raw:.2f} < {abstain_floor:.2f}"
                )
                return (
                    ProposedAction(
                        kind=ActionKind.ASK,
                        description="Target not found on screen",
                        stage=c_stage,
                        confidence=ctrl_res.prob_raw,
                        text=f"I couldn't confidently find a control for {active_task!r} on {snap.app_name or 'this screen'} (p={ctrl_res.prob_raw:.2f}).",
                        thought=why,
                        done=True,
                    ),
                    active_plan,
                    cursor,
                )
            el = elem_map.get(ctrl_res.value)
            if el is None:
                return (
                    ProposedAction(
                        kind=ActionKind.ASK,
                        description="Selected control unavailable",
                        stage=c_stage,
                        confidence=ctrl_res.prob_raw,
                        text=f"I couldn't locate control {ctrl_res.value!r} on {snap.app_name or 'this screen'}.",
                        done=True,
                    ),
                    active_plan,
                    cursor,
                )
            action = ProposedAction(
                kind=ActionKind.CLICK,
                description=f"Click {el.role} {el.label!r}",
                stage=c_stage,
                confidence=ctrl_res.prob_raw,
                element=el,
                x=el.rect.cx,
                y=el.rect.cy,
                thought=f"{plan_note}click {el.id} p={ctrl_res.prob_raw:.2f} margin={ctrl_res.margin:.2f}",
                done=step_done,
            )
            if ctrl_res.prob_raw < confirm_floor:
                action.needs_confirmation = True
                action.confirmation_reason = f"Moderate decision confidence (p={ctrl_res.prob_raw:.2f}) — please confirm"
            return action, active_plan, cursor

        if act == "type":
            ctrl_res, elem_map = self.select_uia_control(
                active_task, snap, only_inputs=True, habit_counts=habit_counts, image=image
            )
            el = elem_map.get(ctrl_res.value) if ctrl_res.value != "NONE" else None
            payload = self._extract_payload("type", active_task, snap, history)
            text = str(payload.get("text") or "").strip()
            submit = bool(payload.get("submit", False))
            if not text:
                return (
                    ProposedAction(
                        kind=ActionKind.ASK,
                        description="Could not determine text to type",
                        stage=stage,
                        confidence=route_res.prob_raw,
                        text=f"What text would you like me to type for {active_task!r}?",
                        done=True,
                    ),
                    active_plan,
                    cursor,
                )
            if not submit and el is not None and el.label:
                lbl_low = el.label.lower()
                if "address" in lbl_low or "location bar" in lbl_low or "search" in lbl_low:
                    submit = True
            return (
                ProposedAction(
                    kind=ActionKind.TYPE,
                    description=f"Type {text!r}" + (f" into {el.label!r}" if el and el.label else "") + (" + Enter" if submit else ""),
                    stage="decision_esc" if (route_res.escalated or ctrl_res.escalated) else "decision",
                    confidence=min(route_res.prob_raw, ctrl_res.prob_raw if el else route_res.prob_raw),
                    element=el,
                    x=el.rect.cx if el else None,
                    y=el.rect.cy if el else None,
                    text=text,
                    keys=["enter"] if submit else [],
                    thought=f"{plan_note}type into {el.id if el else 'focused'} p={route_res.prob_raw:.2f}",
                    done=step_done,
                ),
                active_plan,
                cursor,
            )

        if act == "open_url":
            payload = self._extract_payload("open_url", active_task, snap, history)
            url = str(payload.get("url") or "").strip()
            if url and not url.lower().startswith(("http://", "https://")):
                url = "https://" + url
            if url:
                return (
                    ProposedAction(
                        kind=ActionKind.OPEN_URL,
                        description=f"Open {url}",
                        stage=stage,
                        confidence=route_res.prob_raw,
                        target_app=url,
                        thought=f"{plan_note}open_url p={route_res.prob_raw:.2f}",
                        done=step_done,
                    ),
                    active_plan,
                    cursor,
                )

        if act == "open_app":
            payload = self._extract_payload("open_app", active_task, snap, history)
            app_name = str(payload.get("app") or "").strip()
            if app_name:
                return (
                    ProposedAction(
                        kind=ActionKind.OPEN_APP,
                        description=f"Open {app_name}",
                        stage=stage,
                        confidence=route_res.prob_raw,
                        target_app=app_name,
                        text=app_name,
                        thought=f"{plan_note}open_app p={route_res.prob_raw:.2f}",
                        done=step_done,
                    ),
                    active_plan,
                    cursor,
                )

        if act == "press":
            payload = self._extract_payload("press", active_task, snap, history)
            raw_keys = payload.get("keys")
            if isinstance(raw_keys, list):
                keys = [str(k).strip().lower() for k in raw_keys if str(k).strip()]
            elif isinstance(raw_keys, str):
                keys = [k.strip().lower() for k in re.split(r"[+\s]+", raw_keys) if k.strip()]
            else:
                keys = []
            if keys:
                return (
                    ProposedAction(
                        kind=ActionKind.PRESS,
                        description=f"Press {'+'.join(keys)}",
                        stage=stage,
                        confidence=route_res.prob_raw,
                        keys=keys,
                        thought=f"{plan_note}press {'+'.join(keys)} p={route_res.prob_raw:.2f}",
                        done=step_done,
                    ),
                    active_plan,
                    cursor,
                )

        return (
            ProposedAction(
                kind=ActionKind.ASK,
                description="Could not resolve decision payload",
                stage=stage,
                confidence=route_res.prob_raw,
                text=f"Could you clarify how to handle {active_task!r}?",
                done=True,
            ),
            active_plan,
            cursor,
        )

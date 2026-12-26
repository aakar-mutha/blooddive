# bloodDive

**A local-first Windows computer-use agent inspired by OpenAI Skydive & [Skyfall](https://github.com/PycKamil/skyfall), powered natively on Snapdragon X Elite by `blood-npu` (Hexagon v73 HMX NPU + Oryon 12-core CPU).**

Tell Windows what to do by voice or text. `bloodDive` reads your live Windows UI Automation tree in-process, plans locally on your NPU, highlights the target directly on screen, and asks before acting.

---

## Architecture

1. **In-Process Windows UI Automation (`blooddive/screen.py`)**
   - Direct COM vtable walker against `UIAutomationCore.dll` (zero external dependencies, ~15–80 ms live walk with short TTL cache, DPI-aware coordinates, UAC / Windows Security detection).
2. **4-Stage Skyfall-Style Decision Cascade (`blooddive/cascade.py`, `grammar.py`, `safety.py`)**
   - **Stage 1 — Instant Rules (< 1 ms, zero model):** Self-correction (`"open edge, actually open notepad"`), polite filler stripping, Windows shortcut keymap (`new tab`, `snap left`, `find "..."`, `scroll down`), Start Menu + UWP AppIndex, compound command splitting, exact UIA control match, and smart toggle-state checking (`"turn on Dark mode"` checks if it's already `on`).
   - **Stage 2 — Local Model Router:** Compact screen summary routed across 8 actions (`click`, `press`, `type`, `scroll`, `open`, `answer`, `decline`, `ask`).
   - **Stage 3 — Element Grounding + Order-Consistency Check + OCR / Vision:** Selects clickable UIA controls with deterministic FNV-1a shuffled-order consistency verification, falling back to on-device **Windows Native OCR (`Windows.Media.Ocr`)** and optional **Gemma 4 E2B QAT multimodal vision grounding**.
   - **Multi-Step Loop:** With a model-planned goal, `bloodDive` observes, reasons (a one-line `thought`), acts, then re-reads the screen until the model reports `done`. It stops at `max_steps_per_task` (15), on `Esc`, or when the same action twice leaves the screen unchanged. Every step passes the safety checks below.
   - **Native Gemma 4 Tool Calls (`blooddive/tools.py`):** With `gemma4.exe`, the model plans through its own `<|tool_call>` syntax instead of JSON (`click`, `click_point`, `type_text`, `press`, `scroll`, `open_url`, `open_app`, `wait`). The tools are declared once per KV state, and each result goes back as a `<|tool_response>` with a fresh screenshot, so the model checks the outcome before it continues or finishes.
   - **Stage 4 — Human-in-the-Loop Safety:**
     - Strictly local-first (rejects non-loopback model URLs).
     - Per-app permission policy (`Ask / App` default, `Show Only` Skydive tutor mode, `Allow All`).
     - Always requires confirmation for irreversible actions (`delete`, `send`, `submit`, `pay`, `Alt+F4`, `Shift+Delete`, terminal execution).
     - Hard-blocks password/secret fields, password managers, and UAC / Windows Security prompts.
     - Immediate stop on `Esc` or physical mouse takeover, with local JSONL audit logging (`.blooddive/actions.jsonl`).
3. **Pluggable Local Model Backends (`blooddive/models.py`)**
   - **`qwen35` (Default — Fastest, Zero Download):** Keeps `blood-npu/qwen35/qwen35.exe` (`Uni-Merge-Qwen3.5-0.8B`, `--vision --backend tri --mtp --no-think --kv-quant q8`) warm on the **Hexagon v73 HMX NPU + Oryon CPU** with native multimodal screenshots and persistent KV/DeltaNet delta streaming (~0.9 s load, ~1.05 GB RAM).
   - **`gemma4` (Smarter Multimodal E2B):** Runs `blood-npu/gemma4/gemma4.exe` (`google/gemma-4-E2B-it-qat-mobile-transformers`, `--vision --backend tri --kv-quant q8`) natively on **Hexagon HMX + Oryon CPU** when built, automatically falling back to local HuggingFace `transformers` (`gemma4_hf`).
   - **`dory2` (Smarter 4B, Zero Download):** Keeps `blood-npu/dory2/dory2.exe` (`Dory2.0-4B Q8_0`, `--backend tri`) warm on **Oryon CPU + Adreno GPU + Hexagon HMX NPU**.
   - **`blood_http`:** Connects to a local loopback `blood_infer.exe serve` endpoint (`http://127.0.0.1:8080`).
4. **Fused HMX + 4× HVX Parakeet NPU Voice Pipeline (`blooddive/voice.py`)**
   - Zero-dependency Win32 `winmm.dll` 16 kHz mono microphone capture with 16 ring buffers, 600 ms pre-speech buffer, 900 ms end-of-sentence adaptive hysteresis VAD, and background STT worker queue feeding directly into warm `blood-npu/parakeet/parakeet.exe --serve --backend npu` (**~50–93 ms / 51–87× real-time** on fused Hexagon HMX + 4× HVX, serialized with `HEXAGON_NPU_LOCK` to avoid VTCM lock contention).
5. **Persistent Local SQLite Memory (`blooddive/memory.py`)**
   - Stores recent interactions, user-taught facts (`"remember ..."`), voice aliases (`"when i say brief i mean brave"`), and per-app click habits in `.blooddive/memory.db` (WAL mode).
5. **Skydive-Style Floating Overlay UI (`blooddive/ui.py`, `overlay.py`)**
   - Non-activating dark-glass floating command pill + action card + full-screen transparent click-through target highlight overlay (`WDA_EXCLUDEFROMCAPTURE` so bloodDive never appears in its own captures), global `Ctrl+Space` summon hotkey, and `Esc` emergency stop.
6. **Local MCP Server (`blooddive/mcp_server.py`)**
   - `blooddive mcp` exposes `look`, `windows`, `click`, `type`, `press`, `scroll`, `open`, `screenshot` over stdio JSON-RPC 2.0 (read-only by default; terminals, password managers, secret fields, and irreversible actions blocked for unattended agents).

---

## Quick Start

```powershell
cd path\to\bloodDive

# 1. Check local model readiness (Qwen3.5-0.8B NPU + Parakeet NPU are ready out of the box!)
.\blooddive.ps1 models

# 2. Launch the floating Skydive/Skyfall desktop bar + overlay + Parakeet voice UI
.\blooddive.ps1 app

# 3. Inspect the foreground window's live Windows UI Automation tree
.\blooddive.ps1 look

# 4. Preview or execute a single natural-language command
.\blooddive.ps1 act "scroll down"
.\blooddive.ps1 act "show me the Search button"
.\blooddive.ps1 act "open notepad and type hello from bloodDive" --execute
.\blooddive.ps1 act "use the profile work and go to google.com" --execute --max-steps 6
.\blooddive.ps1 act "archive this email" --execute --single-step

# 5. Record one spoken command via WinMM mic + Hexagon NPU Parakeet STT
.\blooddive.ps1 voice --run

# 6. Run the cascade + live Hexagon HMX NPU benchmark
.\blooddive.ps1 bench --live-npu

# 7. Optional: download & switch to google/gemma-4-E2B-it-qat-mobile-transformers (multimodal vision)
.\blooddive.ps1 models download gemma4
.\blooddive.ps1 app --backend gemma4

# 8. Optional: connect coding agents via local MCP (read-only by default)
.\blooddive.ps1 mcp
```

---

## Tests

```powershell
pytest tests\test_blooddive.py -v
```

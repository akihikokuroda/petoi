#!/usr/bin/env python3
"""
LLM-controlled Petoi Bittle using a LiteRT-LM OpenAI-compatible server
(SLIM + SENSOR MONITOR, with the monitor's analyst on the Hailo processor)

A trimmed variant of llm_bittle_controller_litert.py for models with a small
context window (e.g. FunctionGemma-270m at ~1024 tokens). It sends a short
system prompt and a reduced set of tools so the per-request payload fits a small
edge model. All robot-side methods are unchanged; only what is shown to the
model (get_system_prompt / get_tools) is slimmed. The full-featured controller
exposes all 25 tools.

On top of the slim base (llm_bittle_controller_litert_slim.py) this adds the
background sensor monitor from llm_bittle_controller_litert.py: a worker polls
the attached shared-socket sensor (light / distance / touch) and a small
analyst model reports the trend + "Goal check: MET / NOT YET" against your
goal; the report is injected before every main-model reply. By default the
ANALYST runs on the HAILO processor (hailo-ollama, default http://localhost:8000,
model HAILO_MODEL default qwen2:1.5b); with --analyst-backend cpu it runs on
the Raspberry Pi CPU instead, on the LiteRT-LM server (default
http://localhost:9379, model = the main LiteRT-LM model). In cpu mode the
ANALYST and the MAIN model share one server, so their inference is serialized
(an analyst poll never generates in the middle of the main model's reply); the
per-poll heartbeat is also suppressed while you're typing. The MAIN model
always stays on LiteRT-LM.

Usage:
    python llm_bittle_controller_slim_monitor.py
    python llm_bittle_controller_slim_monitor.py --monitor             # + background sensor monitor
    python llm_bittle_controller_slim_monitor.py --monitor --sensor distance
    python llm_bittle_controller_slim_monitor.py --monitor --analyst-model qwen3:1.7b
    python llm_bittle_controller_slim_monitor.py --monitor --analyst-backend cpu  # analyst on the Pi CPU (LiteRT-LM)
    python llm_bittle_controller_slim_monitor.py --voice              # speak commands
    python llm_bittle_controller_slim_monitor.py --voice --whisper-model small.en

Voice mode (optional):
    pip install faster-whisper sounddevice
    The Whisper model (base.en by default) downloads once from Hugging Face;
    see voice_input.py for how the listening/endpointing works.

Requires a running `litert-lm serve` (default http://localhost:9379):
    litert-lm import --from-huggingface-repo google/gemma-3n-E2B-it-litert-lm gemma-3n-E2B-it-int4.litertlm gemma4-e2b
    litert-lm serve --host 127.0.0.1 --port 9379

With --monitor and --analyst-backend hailo (default), also requires the
hailo-ollama server on the Hailo machine (default http://localhost:8000, see
llm_bittle_controller_hailo.py):
    curl http://localhost:8000/hailo/v1/list     # confirm the analyst model is loaded

With --monitor --analyst-backend cpu, the analyst instead uses the LiteRT-LM
server already required for the main model (default http://localhost:9379); no
extra server is needed.
"""

import argparse
import asyncio
import contextlib
import json
import logging
import os
import sys
import time
from typing import Optional, Any
from dataclasses import dataclass

try:
    import requests
except ImportError:
    print("❌ requests library not installed. Install with: pip install requests")
    sys.exit(1)

from petoi_bittle_controller import BittleBLEController, SKILLS, MOTOR_INDICES

logger = logging.getLogger("llm_bittle_controller_slim_monitor")


@dataclass
class ToolResult:
    success: bool
    message: str
    data: dict = None

    def to_dict(self):
        result = {"success": self.success, "message": self.message}
        if self.data:
            result.update(self.data)
        return result


# Sensors that share the Bittle's single analog/digital head socket
# (GPIO 34/35 = A2/A3 on NyBoard). They are alternate functions of the same
# clip, so only one can be attached at a time and the firmware will disable
# the others the moment one is activated — see
# docs.petoi.com/extensible-modules. ``light`` and ``distance`` read analog
# values on the same pins; ``touch`` reads them as a digital level.
ATTACHABLE_SENSORS = ("light", "distance", "touch")


class _LogWriter:
    """A stdout stand-in that demotes writes to the logger.

    The BittleBLEController sensor readers print verbosely (``print(...)``);
    the background monitor doesn't want that flooding the console every poll
    (and interleaving with the user's input). Redirecting stdout to this
    keeps the monitor quiet while still preserving the detail at DEBUG.
    """
    def __init__(self, logger: logging.Logger, level: int = logging.DEBUG):
        self._logger = logger
        self._level = level

    def write(self, s: str) -> int:
        if s and s.strip():
            self._logger.log(self._level, s.rstrip("\n"))
        return len(s)

    def flush(self) -> None:
        pass


class BittleMonitor:
    """Background worker that keeps sampling the Bittle's attached sensor and
    asks a model to analyze it against the user's current goal.

    ``sensor`` declares which of the shared-socket sensors is physically
    clipped in ("light", "distance", or "touch") — only that one is polled.
    Polling the others would return nothing and, for distance/touch, its
    ``activate_*`` call would flip the attached module off.

    It runs as a task on the shared event loop (the BLE client is bound to
    that loop, so a plain thread cannot drive it) and offloads the blocking
    analyst call (Hailo NPU via hailo-ollama, or the Pi CPU via LiteRT-LM —
    see the controller's ``analyst_backend``) to a worker thread. ``LLMBittleController.chat()`` reads
    ``report()`` before every model call, so the main LLM always sees a fresh
    condition summary — which is what makes goals like "walk forward until
    it gets bright" work: the main model walks a step, re-reads the report,
    and stops once the analyst says the goal is MET.

    Every sensor read here holds ``controller.sensor_lock`` so a monitor poll
    can never interleave with a sensor read the LLM dispatched; both share
    the robot's single request/response queue.
    """

    HISTORY_LEN = 15

    def __init__(self, controller: "LLMBittleController", poll_interval: float = 3.0,
                 analyst_model: Optional[str] = None, sensor: str = "light"):
        if sensor not in ATTACHABLE_SENSORS:
            raise ValueError(
                f"sensor must be one of {list(ATTACHABLE_SENSORS)}, got {sensor!r}")
        self.controller = controller
        # bittle / analyst_url are read from the controller at use time, not
        # cached here, so the robot link can be (re)established underneath us.
        self.analyst_model = analyst_model or controller.analyst_model_default
        self.poll_interval = poll_interval
        self.sensor_lock = controller.sensor_lock
        # Which shared-socket sensor is actually clipped in — the only one we poll.
        self.sensor = sensor
        # Redirect the sensor readers' console prints here while polling, so the
        # background monitor stays out of the user's terminal.
        self._quiet_out = _LogWriter(logger)

        self.goal: Optional[str] = None
        self.history: list = []              # samples, oldest first, capped
        self.latest: Optional[dict] = None
        self.analysis: Optional[str] = None
        self.analysis_error: Optional[str] = None
        self.last_success: Optional[float] = None
        self.last_failure: Optional[float] = None

        self._stop_event: Optional[asyncio.Event] = None
        self._task: Optional[asyncio.Task] = None
        self._last_fail_print: Optional[float] = None  # rate-limits poll-failure warnings

    def set_goal(self, goal: str) -> None:
        """Record the user's current request so the analyst can check it."""
        self.goal = goal
        self.goal_set_at = time.time()

    async def start(self) -> None:
        if self._task and not self._task.done():
            return
        self._stop_event = asyncio.Event()
        self._task = asyncio.create_task(self._run(), name="bittle-monitor")
        print(
            f"👁 Sensor monitor started (poll {self.poll_interval:.0f}s, "
            f"analyst: {self.analyst_model} on {self.controller.analyst_backend})"
        )

    async def stop(self) -> None:
        if self._stop_event:
            self._stop_event.set()
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
            self._task = None
        print("👁 Sensor monitor stopped")

    async def _run(self) -> None:
        stop = self._stop_event
        while not stop.is_set():
            await self._cycle()
            try:
                await asyncio.wait_for(stop.wait(), timeout=self.poll_interval)
            except asyncio.TimeoutError:
                continue

    async def _cycle(self) -> None:
        """One poll: sample the attached sensor (+ any new gesture/vision),
        then ask the analyst model for a condition report."""
        try:
            bittle = self.controller.bittle
            async with self.sensor_lock:
                # The sensor readers print verbosely; route that to DEBUG so a
                # background poll doesn't spam the console or clobber the user's
                # input. (Held under the lock, so only this actor is printing.)
                with contextlib.redirect_stdout(self._quiet_out):
                    if self.sensor == "light":
                        readings = await bittle.read_light_sensors()
                    elif self.sensor == "distance":
                        readings = await bittle.read_distance_sensors()
                    else:  # "touch"
                        readings = await bittle.read_touch_sensors()
            # A fully-None result means the robot didn't answer at all (BLE link
            # dropped, or the module isn't clipped in) — treat that as a poll
            # failure (warn + skip analysis) rather than recording L=None R=None
            # as if it were a real sample.
            if readings and all(v is None for v in readings.values()):
                raise RuntimeError("robot not responding to the sensor read")
            gesture = bittle.get_last_gesture_reading()
            vision = bittle.get_last_vision_reading()
            sample = {
                "t": time.time(),
                "sensor": self.sensor,
                # Store readings under the sensor key so _compact can find them.
                self.sensor: {k: (v.to_dict() if v else None) for k, v in readings.items()},
                "gesture": gesture.gesture if gesture else None,
                "vision": vision.to_dict() if vision else None,
            }
        except Exception as e:
            self.last_failure = time.time()
            # A silent dead monitor is the worst outcome (the user can't tell
            # the goal has no data behind it) — warn, but rate-limit so a
            # dead robot doesn't spam the console every poll.
            now = time.time()
            if self._last_fail_print is None or now - self._last_fail_print >= 30:
                self._last_fail_print = now
                print(f"⚠️ Monitor: sensor read failed (robot not responding?) — {e}")
            logger.debug("monitor poll failed: %s", e)
            return

        self._record(sample)
        await self._analyze()
        self._heartbeat(sample)

    def _heartbeat(self, sample: dict) -> None:
        """One visible line per poll so the user can see the monitor is
        actually sampling, and what the analyst concluded for the goal.

        Suppressed while the user is typing (controller.awaiting_input): a
        print here would land on the "You: " prompt line and smear the
        interactive input.
        """
        if self.controller.awaiting_input:
            return
        line = self._sample_line(sample)
        if self.analysis:
            for ln in self.analysis.splitlines():
                if "Goal check" in ln:
                    line += "  |  " + ln.strip()
                    break
        print(f"👁 {line}")

    def _record(self, sample: dict) -> None:
        self.latest = sample
        self.history.append(sample)
        if len(self.history) > self.HISTORY_LEN:
            del self.history[:-self.HISTORY_LEN]
        self.last_success = time.time()
        logger.debug(
            "monitor sample: %s gesture=%s vision=%s",
            self._sample_line(sample), sample["gesture"], sample["vision"],
        )

    @staticmethod
    def _compact(sample: dict) -> dict:
        """Pull the headline L/R numbers out of one sample (for its sensor)."""
        sensor = sample.get("sensor", "light")
        readings = sample.get(sensor) or {}
        def pick(side: str):
            v = readings.get(side) or {}
            return v.get("brightness") if "brightness" in v else v.get("value")

        return {"sensor": sensor, "L": pick("L"), "R": pick("R")}

    def _sample_line(self, sample: dict) -> str:
        """One compact, human/model-readable line for a sample."""
        c = self._compact(sample)
        line = f"{c['sensor']}: L={c['L']} R={c['R']}"
        if sample.get("gesture"):
            line += f" | gesture: {sample['gesture']}"
        if sample.get("vision"):
            line += f" | vision: {sample['vision']}"
        return line

    def _analyst_prompt(self) -> str:
        newest = self.history[-1]["t"]
        lines = [
            f"t-{int(newest - s['t'])}s: {self._sample_line(s)}"
            for s in self.history
        ]
        goal = self.goal or "(no active goal)"
        if self.sensor == "light":
            level_label = ("- Light: one word per side (dark / medium / bright), "
                           "judged relative to the earlier samples")
        elif self.sensor == "distance":
            level_label = ("- Distance: one word per side (clear / near / very near), "
                           "judged relative to the earlier samples")
        else:  # touch
            level_label = "- Touch: one word per side (touched / not touched)"
        return (
            "You are a sensor analyst for a small robot dog (Petoi Bittle).\n"
            "Only one sensor is clipped into the robot (its head has a single "
            f"shared sensor socket); here the attached sensor is: {self.sensor}.\n"
            "Below are its recent readings (newest last) and the user's current goal.\n\n"
            f"Sensor readings:\n" + "\n".join(lines) + "\n\n"
            f"Current goal: {goal}\n\n"
            "Write a short report of at most 5 lines with exactly these labels:\n"
            f"{level_label}\n"
            "- Change: how the readings moved over the recent samples\n"
            "- Goal check: if the goal has a measurable stop condition, say 'MET' or 'NOT YET' and why, based only on the readings; otherwise 'not applicable'\n"
            "Use only the data given. Be factual and brief."
        )

    def _call_analyst(self, prompt: str) -> str:
        if self.controller.analyst_backend == "cpu":
            return self._call_analyst_cpu(prompt)
        return self._call_analyst_hailo(prompt)

    def _call_analyst_hailo(self, prompt: str) -> str:
        # The analyst runs on the Hailo processor via hailo-ollama's
        # Ollama-compatible /api/chat: the response lives in message.content
        # (not OpenAI-style choices), matching llm_bittle_controller_hailo.py.
        resp = requests.post(
            self.controller.analyst_url,
            json={
                "model": self.analyst_model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "temperature": 0.2,
                # Keep the model resident on the chip between polls (hailo-ollama's
                # built-in unload default is only 5 min), so a poll doesn't pay the
                # model-load cost before token 1.
                "keep_alive": self.controller.keep_alive,
            },
            timeout=60,
        )
        resp.raise_for_status()
        return resp.json().get("message", {}).get("content") or ""

    def _call_analyst_cpu(self, prompt: str) -> str:
        # The analyst runs on the Raspberry Pi CPU via the LiteRT-LM server's
        # OpenAI-compatible /v1/chat/completions (the same server the main model
        # uses by default). The response is OpenAI-style:
        # choices[0].message.content — unlike the Hailo/Ollama shape above.
        resp = requests.post(
            self.controller.analyst_url,
            json={
                "model": self.analyst_model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "temperature": 0.2,
            },
            timeout=60,
        )
        resp.raise_for_status()
        choices = resp.json().get("choices") or [{}]
        return choices[0].get("message", {}).get("content") or ""

    async def _analyze(self) -> None:
        prompt = self._analyst_prompt()
        loop = asyncio.get_running_loop()
        # When the analyst shares the LiteRT-LM server with the main model
        # (--analyst-backend cpu), take the same inference_lock chat() holds so
        # we never generate concurrently on one server. The Hailo analyst is on
        # a separate server, so it runs free.
        share_lock = (
            self.controller.inference_lock
            if self.controller.analyst_backend == "cpu" else None
        )
        try:
            if share_lock is not None:
                async with share_lock:
                    analysis = await loop.run_in_executor(None, self._call_analyst, prompt)
            else:
                analysis = await loop.run_in_executor(None, self._call_analyst, prompt)
            self.analysis = analysis.strip() or None
            self.analysis_error = None
            logger.debug("monitor analysis: %r", self.analysis)
        except Exception as e:
            self.analysis = None
            self.analysis_error = str(e)
            logger.debug("analyst call failed: %s", e)

    def report(self) -> Optional[str]:
        """Fresh condition report to inject into the main LLM's context.

        Returns None until at least one sample has been taken.
        """
        if self.latest is None:
            if self.last_failure:
                return ("[SENSOR MONITOR] no samples yet — the robot is not "
                        "responding to sensor reads")
            return None
        age = int(time.time() - self.latest["t"])
        parts = [
            (f"[SENSOR MONITOR — background sampling of the attached "
             f"{self.sensor} sensor; newest sample {age}s old]"),
            self._sample_line(self.latest),
        ]
        if self.analysis:
            parts.append("Analyst: " + self.analysis)
        elif self.analysis_error:
            parts.append("(analyst unavailable: " + self.analysis_error
                         + " — use the raw readings)")
        return "\n".join(parts)


class LLMBittleController:
    """Bridge between a LiteRT-LM LLM and the Petoi Bittle robot"""

    # Targets small-context models (e.g. FunctionGemma-270m at ~1024 tokens),
    # where the short system prompt, the reduced tool schemas, the monitor
    # report, and the history all share one small window. If you still see
    # "Input token ids are too long", trim MAX_TOOL_RESULT_CHARS or
    # MAX_HISTORY_MESSAGES further.
    MAX_HISTORY_MESSAGES = 4
    MAX_TOOL_RESULT_CHARS = 200
    # Context budget (tokens) requested per LiteRT-LM request via the `model`
    # field's <id>,,<max-token> override — see _model_param(). The litert-lm
    # engine defaults to 4096; slim's overhead (short prompt + 6 tools +
    # monitor report) fits in that, but 8192 leaves room for a few exchanges.
    # gemma4-e2b's model file allows up to 32003.
    MAX_CONTEXT_TOKENS = 8192
    # Conservative chars-per-token for budgeting (see the full variant).
    CHARS_PER_TOKEN = 3
    # Reserved for the model's own reply (output tokens count against the same
    # budget) plus server-side prompt-template overhead.
    OUTPUT_HEADROOM_TOKENS = 512
    # How many times chat() will force another round when the model returns a
    # final text answer while the monitor still says "Goal check: NOT YET".
    MAX_GOAL_NUDGES = 3

    def __init__(self, bittle_address: Optional[str] = None, debug: Optional[bool] = None,
                 voice: bool = False, whisper_model: str = "base.en",
                 monitor: bool = False, poll_interval: float = 3.0,
                 analyst_model: Optional[str] = None, sensor: str = "light",
                 analyst_backend: str = "hailo", max_tokens: Optional[int] = None):
        if analyst_backend not in ("hailo", "cpu"):
            raise ValueError(
                f"analyst_backend must be 'hailo' or 'cpu', got {analyst_backend!r}")
        self.bittle = BittleBLEController(address=bittle_address, command_delay=0.05)
        # LiteRT-LM `litert-lm serve` defaults to 0.0.0.0:9379
        base_url = os.environ.get("LITERT_LM_URL", "http://localhost:9379").rstrip("/")
        self.litert_lm_url = f"{base_url}/v1/chat/completions"
        self.models_url = f"{base_url}/v1/models"
        # Model name in the LiteRT-LM local registry (see `litert-lm list`).
        # If unset, we pick the first model reported by GET /v1/models.
        self.model = os.environ.get("LITERT_LM_MODEL", "gemma4-e2b")
        # Context budget requested per request — see _model_param().
        if max_tokens is None:
            max_tokens = int(os.environ.get("LITERT_LM_MAX_TOKENS", self.MAX_CONTEXT_TOKENS))
        self.max_tokens = max_tokens
        # Monitor analyst backend — where the monitor's analyst model runs:
        #   "hailo" — the Hailo NPU, via hailo-ollama's Ollama-compatible API
        #             (default).
        #   "cpu"   — the Raspberry Pi CPU, via the LiteRT-LM server's
        #             OpenAI-compatible API (the same server the main model
        #             uses by default).
        self.analyst_backend = analyst_backend
        if analyst_backend == "cpu":
            # Default to the main LiteRT-LM server; point CPU_ANALYST_URL at a
            # separate Pi server if the analyst model lives elsewhere.
            cpu_base = os.environ.get("CPU_ANALYST_URL", base_url).rstrip("/")
            self.analyst_url = f"{cpu_base}/v1/chat/completions"
            self.analyst_model_default = os.environ.get("CPU_ANALYST_MODEL", self.model)
        else:
            # Same defaults as llm_bittle_controller_hailo.py; point
            # HAILO_OLLAMA_URL at the Hailo machine if the server runs elsewhere.
            hailo_base = os.environ.get("HAILO_OLLAMA_URL", "http://localhost:8000").rstrip("/")
            self.analyst_url = f"{hailo_base}/api/chat"
            self.analyst_model_default = os.environ.get("HAILO_MODEL", "qwen2:1.5b")
        # Hailo-only: the server unloads the model from the chip this long
        # after the last request (hailo-ollama's built-in default is only 5
        # min); keep it resident between polls. Pass -1 to never unload.
        self.keep_alive = int(os.environ.get("HAILO_KEEP_ALIVE", "3600"))
        self.conversation_history = []
        # Serializes request/response robot traffic: the monitor's poll and the
        # LLM's tool calls share the robot's single BLE response queue.
        self.sensor_lock = asyncio.Lock()
        # Serializes inference on the LiteRT-LM server. With --analyst-backend
        # cpu the ANALYST and the MAIN model are the same server (the Pi CPU),
        # so we must not let the analyst's per-poll request pile on top of the
        # main model's generation (that starves the main model / can trip up a
        # single-worker server). The Hailo analyst is on a different server, so
        # it never takes this lock. See _analyze() and chat().
        self.inference_lock = asyncio.Lock()
        # Set while interactive_chat() is blocked reading a line from the user.
        # The monitor's per-poll print is suppressed for this window so it can't
        # smear the "You: " prompt (see BittleMonitor._heartbeat).
        self.awaiting_input = False
        self.sensor = sensor  # which shared-socket sensor is clipped in
        self.monitor = (
            BittleMonitor(self, poll_interval=poll_interval,
                          analyst_model=analyst_model, sensor=sensor)
            if monitor else None
        )
        if debug is None:
            debug = os.environ.get("BITTLE_DEBUG", "").strip().lower() in (
                "1", "true", "yes", "on",
            )
        self.debug = debug
        self._configure_logging()
        self.nudge_count = 0  # premature-stop nudges for the current chat() turn
        self.voice = None
        if voice:
            # Lazy import: typed mode must not need the audio/ASR dependencies.
            from voice_input import VoiceFrontEnd
            self.voice = VoiceFrontEnd(model=whisper_model)
            print(f"🎤 Voice input ready (Whisper {whisper_model}, int8/CPU)")

    def _configure_logging(self) -> None:
        """Set the module log level and add a handler when debug is enabled."""
        logger.setLevel(logging.DEBUG if self.debug else logging.INFO)
        if self.debug and not logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(
                logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
            )
            logger.addHandler(handler)

    def _model_param(self, model: str) -> str:
        """Encode the per-request context budget into the LiteRT-LM `model`
        field: "<model-id>[,<backend>[,<max-token>]]" (litert-lm's
        openai_common.parse_model_parameter). Backend slot left empty.
        """
        if self.max_tokens and self.max_tokens > 0:
            return f"{model},,{self.max_tokens}"
        return model

    async def start_monitor(self) -> None:
        """Start the background sensor monitor (if enabled via --monitor)."""
        if self.monitor:
            await self.monitor.start()

    async def stop_monitor(self) -> None:
        """Stop the background sensor monitor."""
        if self.monitor:
            await self.monitor.stop()

    def _resolve_model(self) -> None:
        """Fill in self.model from GET /v1/models when no model was configured."""
        if self.model:
            return
        try:
            response = requests.get(self.models_url, timeout=5)
            response.raise_for_status()
            models = response.json().get("data", [])
            if models:
                self.model = models[0].get("id", "")
                logger.debug("using first model from LiteRT-LM registry: %s", self.model)
        except requests.exceptions.RequestException as e:
            logger.debug("could not query LiteRT-LM models: %s", e)
        if not self.model:
            print(
                "⚠️ No LiteRT-LM model set. Set LITERT_LM_MODEL to a model in your "
                "local registry (see `litert-lm serve` / GET /v1/models)."
            )

    async def connect(self) -> bool:
        """Connect to the Bittle robot and resolve the LiteRT-LM model name"""
        self._resolve_model()
        return await self.bittle.connect()

    async def disconnect(self):
        """Disconnect from the Bittle robot"""
        await self.bittle.disconnect()

    async def deactivate_voice_mode(self) -> bool:
        """Mute the Petoi voice-command module on the board (Xa); no-op if
        no voice module is wired up. See the Hailo variant's docstring."""
        return await self.bittle.deactivate_voice_mode()

    def get_tools(self) -> list:
        """Return tool definitions in the OpenAI tool format LiteRT-LM's
        /v1/chat/completions expects."""
        tools = [
            {
                "name": "bittle_execute_skill",
                "description": "Execute a predefined skill or behavior on the Bittle robot",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "skill_name": {
                            "type": "string",
                            "description": "Name of the skill to execute",
                            "enum": [
                                "sit", "stand", "rest", "idle",
                                "walk_forward", "walk_backward", "walk_left", "walk_right",
                                "trot_forward", "trot_backward",
                                "crawl_forward", "crawl_left",
                                "balance", "stretch", "purr", "bark",
                            ],
                        }
                    },
                    "required": ["skill_name"],
                },
            },
            {
                "name": "bittle_control_motor",
                "description": "Control an individual servo motor on the Bittle",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "motor_name": {
                            "type": "string",
                            "description": "Name or index of the motor",
                            "enum": [
                                "neck",
                                "left_shoulder",
                                "right_shoulder",
                                "right_hip",
                                "left_hip",
                                "left_arm",
                                "right_arm",
                                "right_ankle",
                                "left_ankle",
                            ],
                        },
                        "angle": {
                            "type": "integer",
                            "description": "Target angle in degrees (-90 to +90)",
                            "minimum": -90,
                            "maximum": 90,
                        },
                        "duration": {
                            "type": "number",
                            "description": "Time to reach target in seconds (default: 0.1)",
                            "default": 0.1,
                            "minimum": 0.01,
                        },
                    },
                    "required": ["motor_name", "angle"],
                },
            },
            {
                "name": "bittle_get_status",
                "description": "Query current status of the Bittle robot",
                "parameters": {
                    "type": "object",
                    "properties": {},
                },
            },
            {
                "name": "bittle_beep",
                "description": "Make the Bittle produce a beep sound",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "frequency": {
                            "type": "integer",
                            "description": "Frequency in Hz (default: 1000)",
                            "default": 1000,
                        },
                        "duration": {
                            "type": "number",
                            "description": "Duration in milliseconds (default: 100)",
                            "default": 100,
                        },
                    },
                },
            },
            {
                "name": "bittle_read_distance",
                "description": "Read the IR distance sensor(s). Returns a raw ADC value per side (a closer object gives a lower value); side 'both' reads left and right.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "side": {
                            "type": "string",
                            "description": "Sensor to read: 'L' (left), 'R' (right), or 'both' (default)",
                            "enum": ["L", "R", "both"],
                            "default": "both",
                        }
                    },
                },
            },
            {
                "name": "bittle_read_touch",
                "description": "Read the touch pad(s). Returns 1 (touched) or 0 (not touched) per side; side 'both' reads left and right.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "side": {
                            "type": "string",
                            "description": "Pad to read: 'L' (left), 'R' (right), or 'both' (default)",
                            "enum": ["L", "R", "both"],
                            "default": "both",
                        }
                    },
                },
            },
        ]
        return [{"type": "function", "function": t} for t in tools]

    async def execute_skill(self, skill_name: str) -> ToolResult:
        """Execute a predefined skill"""
        if skill_name not in SKILLS:
            return ToolResult(
                success=False, message=f"Unknown skill: {skill_name}"
            )

        success = await self.bittle.execute_skill(skill_name)
        message = (
            f"Executed skill: {skill_name}"
            if success
            else f"Failed to execute skill: {skill_name} — the command was not sent to the robot"
        )
        return ToolResult(
            success=success,
            message=message,
            data={"skill": skill_name},
        )

    async def control_motor(
        self, motor_name: str, angle: int, duration: float = 0.1
    ) -> ToolResult:
        """Control an individual motor"""
        motor_map = {
            "neck": 0,
            "left_shoulder": 8,
            "right_shoulder": 9,
            "right_hip": 10,
            "left_hip": 11,
            "left_arm": 12,
            "right_arm": 13,
            "right_ankle": 14,
            "left_ankle": 15,
        }

        if motor_name not in motor_map:
            return ToolResult(
                success=False, message=f"Unknown motor: {motor_name}"
            )

        motor_index = motor_map[motor_name]
        success = await self.bittle.execute_motor(motor_index, angle)

        message = (
            f"Moved {motor_name} to {angle}°"
            if success
            else f"Failed to move {motor_name} to {angle}° — the command was not sent to the robot"
        )
        return ToolResult(
            success=success,
            message=message,
            data={"motor": motor_name, "angle": angle},
        )

    async def sequence_motion(self, sequence: list, repeat: int = 1) -> ToolResult:
        """Execute a sequence of motions"""
        try:
            for _ in range(repeat):
                for step in sequence:
                    if "skill" in step:
                        await self.execute_skill(step["skill"])
                        if "duration" in step:
                            await asyncio.sleep(step["duration"])
                    elif "motor" in step and "angle" in step:
                        await self.control_motor(
                            step["motor"],
                            step["angle"],
                            step.get("duration", 0.1),
                        )
                        if "duration" in step:
                            await asyncio.sleep(step["duration"])

            return ToolResult(
                success=True,
                message=f"Sequence completed ({repeat} repetition(s))",
                data={"steps": len(sequence), "repetitions": repeat},
            )
        except Exception as e:
            return ToolResult(success=False, message=f"Sequence failed: {str(e)}")

    async def get_status(self) -> ToolResult:
        """Get robot status"""
        try:
            return ToolResult(
                success=True,
                message="Status retrieved",
                data={
                    "connected": self.bittle.connected,
                    "battery_voltage": "N/A",
                    "current_motion": "idle",
                    "motors_available": len(MOTOR_INDICES),
                },
            )
        except Exception as e:
            return ToolResult(success=False, message=f"Failed to get status: {e}")

    async def beep(self, frequency: int = 1000, duration: float = 100) -> ToolResult:
        """Make the robot beep"""
        try:
            cmd = f"b{int(frequency)}"
            await self.bittle.send_command(cmd)
            return ToolResult(
                success=True,
                message=f"Beep at {frequency}Hz for {duration}ms",
            )
        except Exception as e:
            return ToolResult(success=False, message=f"Beep failed: {e}")

    async def calibrate_motor(self, motor_name: str, offset: int = 0) -> ToolResult:
        """Calibrate a motor to its neutral position"""
        motor_map = {
            "neck": 0,
            "left_shoulder": 8,
            "right_shoulder": 9,
            "right_hip": 10,
            "left_hip": 11,
            "left_arm": 12,
            "right_arm": 13,
            "right_ankle": 14,
            "left_ankle": 15,
        }

        if motor_name not in motor_map:
            return ToolResult(
                success=False, message=f"Unknown motor: {motor_name}"
            )

        try:
            motor_index = motor_map[motor_name]
            success = await self.bittle.execute_motor(motor_index, offset)
            return ToolResult(
                success=success,
                message=f"Motor {motor_name} calibrated with offset {offset}°",
                data={"motor": motor_name, "offset": offset},
            )
        except Exception as e:
            return ToolResult(
                success=False, message=f"Error calibrating motor: {str(e)}"
            )

    async def read_light(self, side: str = "both") -> ToolResult:
        """Read the light sensor(s). side: 'L', 'R', or 'both'."""
        try:
            # await self.bittle.activate_light_mode()
            if side and side.upper() in ("L", "R"):
                reading = await self.bittle.read_light_sensor(
                    command=self.bittle.resolve_light_command(side.upper())
                )
                if reading is None:
                    return ToolResult(
                        success=False, message=f"No response from {side} light sensor"
                    )
                return ToolResult(
                    success=True, message=f"Read {side} light sensor", data=reading.to_dict()
                )
            readings = await self.bittle.read_light_sensors()
            data = {k: (v.to_dict() if v else None) for k, v in readings.items()}
            if all(v is None for v in data.values()):
                return ToolResult(
                    success=False, message="No response from light sensors", data=data
                )
            return ToolResult(success=True, message="Read both light sensors", data=data)
        except Exception as e:
            return ToolResult(success=False, message=f"Failed to read light sensor: {e}")

    async def read_distance(self, side: str = "both") -> ToolResult:
        """Read the IR distance sensor(s). side: 'L', 'R', or 'both'."""
        try:
            # Intentionally NOT activating the distance module: 'XD' enables the
            # dog's automatic distance reaction, which overrides our control. The
            # read below is a plain analog pin read (same mechanism as the light
            # read, which works without the module active). The background
            # monitor relies on the same activate-free reads.
            if side and side.upper() in ("L", "R"):
                reading = await self.bittle.read_distance_sensor(side=side.upper())
                if reading is None:
                    return ToolResult(
                        success=False, message=f"No response from {side} distance sensor"
                    )
                return ToolResult(
                    success=True, message=f"Read {side} distance sensor", data=reading.to_dict()
                )
            readings = await self.bittle.read_distance_sensors()
            data = {k: (v.to_dict() if v else None) for k, v in readings.items()}
            if all(v is None for v in data.values()):
                return ToolResult(
                    success=False, message="No response from distance sensors", data=data
                )
            return ToolResult(
                success=True, message="Read both distance sensors", data=data
            )
        except Exception as e:
            return ToolResult(success=False, message=f"Failed to read distance sensor: {e}")

    async def read_touch(self, side: str = "both") -> ToolResult:
        """Read the touch pad(s). side: 'L', 'R', or 'both'."""
        try:
            # Intentionally NOT activating the touch module: 'XT' enables the
            # dog's automatic touch reaction (e.g. reacting when petted), which
            # overrides our control. The read below is a plain digital pin read.
            if side and side.upper() in ("L", "R"):
                reading = await self.bittle.read_touch_sensor(side=side.upper())
                if reading is None:
                    return ToolResult(
                        success=False, message=f"No response from {side} touch pad"
                    )
                return ToolResult(
                    success=True, message=f"Read {side} touch pad", data=reading.to_dict()
                )
            readings = await self.bittle.read_touch_sensors()
            data = {k: (v.to_dict() if v else None) for k, v in readings.items()}
            if all(v is None for v in data.values()):
                return ToolResult(
                    success=False, message="No response from touch pads", data=data
                )
            return ToolResult(success=True, message="Read both touch pads", data=data)
        except Exception as e:
            return ToolResult(success=False, message=f"Failed to read touch pad: {e}")

    async def read_back_touch(self) -> ToolResult:
        """Read the back touch sensor (which pad was touched)."""
        try:
            await self.bittle.activate_back_touch_mode()
            reading = await self.bittle.read_back_touch_sensor()
            if reading is None:
                return ToolResult(
                    success=False, message="No response from back touch sensor"
                )
            return ToolResult(
                success=True, message=f"Back touch: {reading.location}", data=reading.to_dict()
            )
        except Exception as e:
            return ToolResult(success=False, message=f"Failed to read back touch sensor: {e}")

    async def read_imu(self) -> ToolResult:
        """Read the IMU (accelerometer + gyroscope)."""
        try:
            reading = await self.bittle.read_imu_sensor()
            if reading is None:
                return ToolResult(success=False, message="No IMU data received")
            return ToolResult(success=True, message="Read IMU", data=reading.to_dict())
        except Exception as e:
            return ToolResult(success=False, message=f"Failed to read IMU: {e}")

    async def read_gesture(self, timeout: float = 5.0) -> ToolResult:
        """Wait for and read one hand gesture (up / down / left / right)."""
        try:
            reading = await self.bittle.read_gesture_sensor(timeout=timeout)
            if reading is None:
                return ToolResult(
                    success=False,
                    message="No gesture detected in time — ask the user to wave a hand near the robot",
                )
            return ToolResult(
                success=True, message=f"Gesture detected: {reading.gesture}", data=reading.to_dict()
            )
        except Exception as e:
            return ToolResult(success=False, message=f"Failed to read gesture: {e}")

    async def read_vision(self, timeout: float = 10.0) -> ToolResult:
        """Wait for and read one camera detection from the Vision AI camera."""
        try:
            reading = await self.bittle.read_vision_sensor(timeout=timeout)
            if reading is None:
                return ToolResult(
                    success=False,
                    message="No detection received in time — ask the user to put a face, an animal, or a clear object steadily in front of the camera",
                )
            return ToolResult(
                success=True,
                message=f"Vision target at x={reading.x}, y={reading.y}, size={reading.size} — {reading.position}",
                data=reading.to_dict(),
            )
        except Exception as e:
            return ToolResult(success=False, message=f"Failed to read vision sensor: {e}")

    async def activate_light(self) -> ToolResult:
        """Activate the light sensor mode."""
        try:
            success = await self.bittle.activate_light_mode()
            return ToolResult(
                success=success,
                message="Light sensor mode activated"
                if success
                else "Failed to activate light sensor mode",
            )
        except Exception as e:
            return ToolResult(success=False, message=f"Failed to activate light sensor mode: {e}")

    async def activate_distance(self) -> ToolResult:
        """Activate the IR distance sensor mode."""
        try:
            success = await self.bittle.activate_distance_mode()
            return ToolResult(
                success=success,
                message="IR distance sensor mode activated"
                if success
                else "Failed to activate distance sensor mode",
            )
        except Exception as e:
            return ToolResult(
                success=False, message=f"Failed to activate distance sensor mode: {e}"
            )

    async def activate_touch(self) -> ToolResult:
        """Activate the touch sensor mode."""
        try:
            success = await self.bittle.activate_touch_mode()
            return ToolResult(
                success=success,
                message="Touch sensor mode activated"
                if success
                else "Failed to activate touch sensor mode",
            )
        except Exception as e:
            return ToolResult(success=False, message=f"Failed to activate touch sensor mode: {e}")

    async def activate_back_touch(self) -> ToolResult:
        """Activate the back touch sensor mode."""
        try:
            success = await self.bittle.activate_back_touch_mode()
            return ToolResult(
                success=success,
                message="Back touch sensor mode activated"
                if success
                else "Failed to activate back touch sensor mode",
            )
        except Exception as e:
            return ToolResult(
                success=False, message=f"Failed to activate back touch sensor mode: {e}"
            )

    async def activate_gesture(self, reactions: bool = False) -> ToolResult:
        """Activate the gesture sensor and start the value stream."""
        try:
            success = await self.bittle.activate_gesture_mode(reactions=reactions)
            return ToolResult(
                success=success,
                message="Gesture sensor activated"
                if success
                else "Failed to activate gesture sensor",
            )
        except Exception as e:
            return ToolResult(success=False, message=f"Failed to activate gesture sensor: {e}")

    async def activate_vision(self, reactions: bool = False) -> ToolResult:
        """Activate the Vision AI camera and start the detection stream."""
        try:
            success = await self.bittle.activate_vision_mode(reactions=reactions)
            if success:
                message = "Vision camera activated"
                if reactions:
                    message += " — the dog will track the target with its head"
            else:
                message = "Failed to activate vision camera"
            return ToolResult(success=success, message=message)
        except Exception as e:
            return ToolResult(success=False, message=f"Failed to activate vision camera: {e}")

    async def deactivate_light(self) -> ToolResult:
        """Deactivate the light sensor mode."""
        try:
            success = await self.bittle.deactivate_light_mode()
            return ToolResult(
                success=success,
                message="Light sensor mode deactivated"
                if success
                else "Failed to deactivate light sensor mode",
            )
        except Exception as e:
            return ToolResult(success=False, message=f"Failed to deactivate light sensor mode: {e}")

    async def deactivate_distance(self) -> ToolResult:
        """Deactivate the IR distance sensor mode."""
        try:
            success = await self.bittle.deactivate_distance_mode()
            return ToolResult(
                success=success,
                message="IR distance sensor mode deactivated"
                if success
                else "Failed to deactivate IR distance sensor mode",
            )
        except Exception as e:
            return ToolResult(success=False, message=f"Failed to deactivate IR distance sensor mode: {e}")

    async def deactivate_touch(self) -> ToolResult:
        """Deactivate the touch sensor mode."""
        try:
            success = await self.bittle.deactivate_touch_mode()
            return ToolResult(
                success=success,
                message="Touch sensor mode deactivated"
                if success
                else "Failed to deactivate touch sensor mode",
            )
        except Exception as e:
            return ToolResult(success=False, message=f"Failed to deactivate touch sensor mode: {e}")

    async def deactivate_back_touch(self) -> ToolResult:
        """Deactivate the back touch sensor mode."""
        try:
            success = await self.bittle.deactivate_back_touch_mode()
            return ToolResult(
                success=success,
                message="Back touch sensor mode deactivated"
                if success
                else "Failed to deactivate back touch sensor mode",
            )
        except Exception as e:
            return ToolResult(success=False, message=f"Failed to deactivate back touch sensor mode: {e}")

    async def deactivate_gesture(self) -> ToolResult:
        """Deactivate the gesture sensor and stop the value stream."""
        try:
            success = await self.bittle.deactivate_gesture_mode()
            return ToolResult(
                success=success,
                message="Gesture sensor deactivated"
                if success
                else "Failed to deactivate gesture sensor",
            )
        except Exception as e:
            return ToolResult(success=False, message=f"Failed to deactivate gesture sensor: {e}")

    async def deactivate_vision(self) -> ToolResult:
        """Deactivate the Vision AI camera and stop the detection stream."""
        try:
            success = await self.bittle.deactivate_vision_mode()
            return ToolResult(
                success=success,
                message="Vision camera deactivated"
                if success
                else "Failed to deactivate vision camera",
            )
        except Exception as e:
            return ToolResult(success=False, message=f"Failed to deactivate vision camera: {e}")

    async def process_tool_call(self, tool_name: str, tool_input: dict) -> str:
        """Process a tool call from the LiteRT-LM model"""
        logger.debug("tool call: %s args=%s", tool_name, tool_input)
        start = time.perf_counter()
        # Serialize against the background monitor's poll: the robot's BLE
        # link is ONE connection with a shared response queue.
        async with self.sensor_lock:
            try:
                if tool_name == "bittle_execute_skill":
                    result = await self.execute_skill(tool_input["skill_name"])
                elif tool_name == "bittle_control_motor":
                    result = await self.control_motor(
                        tool_input["motor_name"],
                        tool_input["angle"],
                        tool_input.get("duration", 0.1),
                    )
                elif tool_name == "bittle_sequence_motion":
                    result = await self.sequence_motion(
                        tool_input["sequence"], tool_input.get("repeat", 1)
                    )
                elif tool_name == "bittle_get_status":
                    result = await self.get_status()
                elif tool_name == "bittle_beep":
                    result = await self.beep(
                        tool_input.get("frequency", 1000),
                        tool_input.get("duration", 100),
                    )
                elif tool_name == "bittle_calibrate_motor":
                    result = await self.calibrate_motor(
                        tool_input["motor_name"],
                        tool_input.get("offset", 0),
                    )
                elif tool_name == "bittle_read_light":
                    result = await self.read_light(tool_input.get("side", "both"))
                elif tool_name == "bittle_read_distance":
                    result = await self.read_distance(tool_input.get("side", "both"))
                elif tool_name == "bittle_read_touch":
                    result = await self.read_touch(tool_input.get("side", "both"))
                elif tool_name == "bittle_read_back_touch":
                    result = await self.read_back_touch()
                elif tool_name == "bittle_read_imu":
                    result = await self.read_imu()
                elif tool_name == "bittle_read_gesture":
                    result = await self.read_gesture(tool_input.get("timeout", 5.0))
                elif tool_name == "bittle_read_vision":
                    result = await self.read_vision(tool_input.get("timeout", 10.0))
                elif tool_name == "bittle_activate_light":
                    result = await self.activate_light()
                elif tool_name == "bittle_activate_distance":
                    result = await self.activate_distance()
                elif tool_name == "bittle_activate_touch":
                    result = await self.activate_touch()
                elif tool_name == "bittle_activate_back_touch":
                    result = await self.activate_back_touch()
                elif tool_name == "bittle_activate_gesture":
                    result = await self.activate_gesture(tool_input.get("reactions", False))
                elif tool_name == "bittle_activate_vision":
                    result = await self.activate_vision(tool_input.get("reactions", False))
                elif tool_name == "bittle_deactivate_light":
                    result = await self.deactivate_light()
                elif tool_name == "bittle_deactivate_distance":
                    result = await self.deactivate_distance()
                elif tool_name == "bittle_deactivate_touch":
                    result = await self.deactivate_touch()
                elif tool_name == "bittle_deactivate_back_touch":
                    result = await self.deactivate_back_touch()
                elif tool_name == "bittle_deactivate_gesture":
                    result = await self.deactivate_gesture()
                elif tool_name == "bittle_deactivate_vision":
                    result = await self.deactivate_vision()
                else:
                    result = ToolResult(success=False, message=f"Unknown tool: {tool_name}")
                    logger.debug("unknown tool requested: %s", tool_name)
            except Exception as e:
                # An unexpected BLE/robot failure becomes a failed tool result
                # for the model — not a crash of the whole chat turn.
                logger.exception("tool %s raised: %s", tool_name, e)
                result = ToolResult(success=False, message=f"Tool {tool_name} failed: {e}")

        result_json = json.dumps(result.to_dict())
        logger.debug(
            "tool %s finished in %.1f ms -> success=%s result=%s",
            tool_name,
            (time.perf_counter() - start) * 1000,
            result.success,
            result_json,
        )
        return result_json

    def _monitor_prompt_section(self) -> str:
        """The 'Sensor Monitor' section of the system prompt — deliberately
        compact: slim targets small-context models, so every token counts."""
        if self.monitor:
            attached = self.monitor.sensor
            return (
                "## Sensor monitor (running)\n"
                f"Only ONE sensor is clipped in (shared head socket) — it is: {attached}. "
                "Do not read the other shared-socket sensors.\n"
                "Before each of your replies a fresh \"[SENSOR MONITOR]\" report is inserted, "
                "with a 'Goal check: MET / NOT YET' line for the user's goal.\n"
                "- For goals with a stop condition: act in short steps — one walk tool call, "
                "then check the report; stop and confirm when it says 'Goal check: MET'.\n"
                "- A text reply does NOT move the robot — only a tool call does. If the report "
                "still says 'NOT YET', your next message must be a tool call, not a promise to "
                "keep walking.\n"
                "- Safety: if the attached sensor reads near/touched while walking, stop or "
                "turn instead of continuing straight.\n"
            )
        return ""

    def get_system_prompt(self) -> str:
        """Return the (deliberately short) system prompt for the LLM"""
        return """You control a Petoi Bittle robot. Carry out the user's request using the tools.
Prefer bittle_execute_skill for named actions (sit, stand, walk, trot, dance-like motions);
use bittle_control_motor for precise poses (angles -90 to 90 degrees); use the bittle_read_*
tools to check the surroundings before moving. Keep your reply to the user brief and say
what the robot did.""" + self._monitor_prompt_section()

    def _trim_history(self, overhead_chars: int = 0) -> None:
        """Keep the conversation history bounded so requests stay under the
        model's context budget.

        Two bounds apply: the message-count cap (MAX_HISTORY_MESSAGES) and a
        token budget — the requested context (self.max_tokens) minus headroom
        for the reply, minus ``overhead_chars`` (system prompt + tools +
        monitor report, measured by the caller). History is dropped
        oldest-first until it fits.

        Any leading ``tool`` results whose assistant ``tool_calls`` anchor was
        trimmed off are dropped too — a tool result with no preceding tool call
        is an invalid message that the server would reject.
        """
        msgs = self.conversation_history
        if len(msgs) > self.MAX_HISTORY_MESSAGES:
            msgs[:] = msgs[-self.MAX_HISTORY_MESSAGES:]
        budget_chars = (
            max(self.max_tokens - self.OUTPUT_HEADROOM_TOKENS, 0)
            * self.CHARS_PER_TOKEN
        )
        while msgs:
            hist_chars = sum(len(json.dumps(m)) for m in msgs)
            if overhead_chars + hist_chars <= budget_chars:
                break
            msgs.pop(0)
        while msgs and msgs[0].get("role") == "tool":
            msgs.pop(0)

    async def chat(self, user_message: str) -> str:
        """Send a message and get a response from LiteRT-LM, dispatching any tool calls.

        Uses the LiteRT-LM OpenAI-compatible server's /v1/chat/completions tool
        calling: the tool schemas are sent in the request, the model may answer
        with tool_calls, we dispatch each to the robot, and feed the results
        back until it returns a final text answer.
        """
        self.conversation_history.append({"role": "user", "content": user_message})
        if self.monitor:
            # The analyst checks the readings against this goal, so "walk
            # forward until it gets bright" has something to test against.
            self.monitor.set_goal(user_message)
        self.nudge_count = 0  # fresh turn: allow the full nudge budget again

        max_rounds = 10
        content = ""
        for _ in range(max_rounds):
            # Rebuild the messages (and re-read the monitor report) on every
            # round so the model always sees the freshest condition state.
            system = self.get_system_prompt()
            report = self.monitor.report() if self.monitor else None
            # Measure the fixed overhead (prompt + tools + report) so the
            # history trim leaves room for it inside the context budget.
            overhead_chars = (
                len(system) + len(json.dumps(self.get_tools())) + len(report or "")
            )
            self._trim_history(overhead_chars)
            messages = [{"role": "system", "content": system}]
            if report:
                messages.append({"role": "system", "content": report})
            messages.extend(self.conversation_history)
            payload = {
                "model": self._model_param(self.model),
                "messages": messages,
                "tools": self.get_tools(),
                "stream": False,
                "temperature": 0.7,
            }

            try:
                logger.debug(
                    "litert-lm POST %s (%d messages, %d tools)",
                    self.litert_lm_url,
                    len(payload["messages"]),
                    len(payload["tools"]),
                )
                # Offload the (blocking, multi-second) inference to a worker
                # thread so the event loop stays free — with the monitor
                # running, a blocking post here would freeze the loop and with
                # it the monitor's poll and the BLE notification handler for
                # the entire inference, so the model would always read a stale
                # sensor report.
                #
                # Hold inference_lock for the whole request: when the analyst
                # shares this server (--analyst-backend cpu) it will wait here
                # instead of generating concurrently and stealing the CPU /
                # server slot mid-generation.
                loop = asyncio.get_running_loop()
                async with self.inference_lock:
                    response = await loop.run_in_executor(
                        None, lambda: requests.post(self.litert_lm_url, json=payload, timeout=120)
                    )
                response.raise_for_status()
                result = response.json()
                logger.debug(
                    "raw response: %s", json.dumps(result)[:2000]
                )
            except requests.exceptions.RequestException as e:
                logger.debug("litert-lm request failed: %s", e)
                error_msg = (
                    f"Error communicating with LiteRT-LM (is `litert-lm serve` "
                    f"running at {self.litert_lm_url}?): {e}"
                )
                print(f"❌ {error_msg}")
                return error_msg

            choices = result.get("choices") or [{}]
            message = choices[0].get("message", {})
            content = message.get("content") or ""
            tool_calls = message.get("tool_calls") or []
            logger.debug(
                "model response: content=%r tool_calls=%d", content, len(tool_calls)
            )

            if not tool_calls:
                # A small model tends to narrate "I will keep walking" and stop
                # here while the goal is still unmet — but a text reply never
                # moves the robot; only a tool call does. So while the monitor
                # still reports the goal as NOT YET, refuse the premature stop
                # and force another round (bounded, so a genuinely finished or
                # failing run can still end).
                report = self.monitor.report() if self.monitor else None
                if (
                    self.nudge_count < self.MAX_GOAL_NUDGES
                    and report and "NOT YET" in report
                ):
                    self.nudge_count += 1
                    self.conversation_history.append(
                        {"role": "assistant", "content": content}
                    )
                    self.conversation_history.append(
                        {
                            "role": "system",
                            "content": (
                                "The sensor monitor's latest report still says "
                                "'Goal check: NOT YET'. A text reply does not make "
                                "the robot move — only a tool call does. Take the "
                                "next action NOW with a tool call (e.g. the "
                                "matching walk skill). Stop only if the report "
                                "says 'Goal check: MET' or the robot/link is "
                                "failing; if you stop, state exactly why."
                            ),
                        }
                    )
                    logger.info(
                        "goal not yet met — nudging model to continue (nudge %d/%d)",
                        self.nudge_count, self.MAX_GOAL_NUDGES,
                    )
                    continue
                self.nudge_count = 0
                self.conversation_history.append(
                    {"role": "assistant", "content": content}
                )
                return content

            # Record the assistant's tool-call turn, then dispatch each call to
            # the robot and feed the results back so the model can answer.
            self.conversation_history.append(
                {"role": "assistant", "content": content, "tool_calls": tool_calls}
            )
            for tool_call in tool_calls:
                fn = tool_call.get("function", {})
                tool_name = fn.get("name", "")
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args) if args.strip() else {}
                    except ValueError:
                        logger.debug(
                            "tool %s arguments not valid JSON: %r", tool_name, args
                        )
                        args = {}
                logger.debug("dispatching tool call: %s args=%s", tool_name, args)
                tool_result = await self.process_tool_call(tool_name, args)
                logger.debug("tool %s -> %s", tool_name, tool_result)
                if len(tool_result) > self.MAX_TOOL_RESULT_CHARS:
                    logger.debug(
                        "truncating tool %s result from %d to %d chars",
                        tool_name,
                        len(tool_result),
                        self.MAX_TOOL_RESULT_CHARS,
                    )
                    tool_result = (
                        tool_result[: self.MAX_TOOL_RESULT_CHARS]
                        + "...[truncated]"
                    )
                self.conversation_history.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.get("id", ""),
                        "name": tool_name,
                        "content": tool_result,
                    }
                )

        # The model kept calling tools without producing a final text answer.
        logger.debug("exceeded %d tool-call rounds; returning last content", max_rounds)
        return content or "Stopped: the model kept calling tools without a final answer."

    async def interactive_chat(self):
        """Run an interactive chat loop"""
        print("\n" + "=" * 70)
        print("🤖 LLM-Controlled Petoi Bittle")
        print("=" * 70)
        if self.voice:
            print("Speak your commands in natural language (e.g., 'make Bittle dance')")
            print("Say 'exit' to quit, or press Ctrl-C\n")
        else:
            print("Type your commands in natural language (e.g., 'make Bittle dance')")
            print("Type 'exit' to quit\n")

        loop = asyncio.get_event_loop()

        while True:
            try:
                if self.voice:
                    print("🎤 Listening...")
                    user_input = (await loop.run_in_executor(None, self.voice.listen) or "").strip()
                    if not user_input:
                        print("🤷 (didn't catch that — try again)\n")
                        continue
                    print(f"You: {user_input}\n")
                else:
                    # Quiet the monitor's per-poll print while we block on the
                    # user's line so it can't land on the prompt (see _heartbeat).
                    self.awaiting_input = True
                    try:
                        user_input = await loop.run_in_executor(None, input, "You: ")
                    finally:
                        self.awaiting_input = False
                    user_input = user_input.strip()
                    if not user_input:
                        continue

                if user_input.lower() in ["exit", "quit"]:
                    print("\nGoodbye! 👋")
                    break

                print("\n🤔 Processing...")
                response = await self.chat(user_input)
                print(f"\n🤖 Bittle: {response}\n")

            except KeyboardInterrupt:
                print("\n\nInterrupted by user")
                break
            except Exception as e:
                print(f"❌ Error: {e}")


async def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="LiteRT-LM Petoi Bittle controller, slim + Hailo sensor monitor")
    parser.add_argument("bittle_address", nargs="?", default=None,
                        help="Bittle Bluetooth address (default: first found)")
    parser.add_argument("--voice", action="store_true",
                        help="take commands by voice (Whisper; pip install faster-whisper sounddevice)")
    parser.add_argument("--whisper-model", default="base.en",
                        help="Whisper model name (default base.en; small.en more accurate, ~2x slower)")
    parser.add_argument("--monitor", action="store_true",
                        help="run a background sensor monitor: it samples the attached sensor "
                             "and an analyst model feeds a condition report into "
                             "every reply")
    parser.add_argument("--poll-interval", type=float, default=3.0,
                        help="sensor monitor poll interval in seconds (default 3; needs --monitor)")
    parser.add_argument("--analyst-backend", choices=["hailo", "cpu"], default="hailo",
                        help="where the monitor's analyst model runs: 'hailo' (default, the "
                             "Hailo NPU via hailo-ollama) or 'cpu' (the Raspberry Pi CPU via "
                             "the LiteRT-LM server); needs --monitor")
    parser.add_argument("--analyst-model", default=None,
                        help="model for the monitor's condition analysis "
                             "(default: HAILO_MODEL/qwen2:1.5b for --analyst-backend hailo, "
                             "or the main LiteRT-LM model for --analyst-backend cpu; needs --monitor)")
    parser.add_argument("--sensor", choices=list(ATTACHABLE_SENSORS), default="light",
                        help="which shared-socket sensor is clipped into the Bittle's head "
                             "(only one of light/distance/touch can be attached at a time; "
                             "default light)")
    parser.add_argument("--max-tokens", type=int,
                        default=int(os.environ.get("LITERT_LM_MAX_TOKENS", LLMBittleController.MAX_CONTEXT_TOKENS)),
                        help="context budget (tokens) requested per LiteRT-LM request "
                             "(default %(default)s)")
    args = parser.parse_args()

    controller = LLMBittleController(
        bittle_address=args.bittle_address,
        voice=args.voice,
        whisper_model=args.whisper_model,
        monitor=args.monitor,
        poll_interval=args.poll_interval,
        analyst_model=args.analyst_model,
        sensor=args.sensor,
        analyst_backend=args.analyst_backend,
        max_tokens=args.max_tokens)

    if not await controller.connect():
        print("\n❌ Failed to connect to Bittle")
        print("Troubleshooting:")
        print("  1. Ensure Bittle is powered on")
        print("  2. Pair Bittle via Bluetooth settings")
        print("  3. Ensure `litert-lm serve` is running (default: http://localhost:9379)")
        if args.monitor:
            if args.analyst_backend == "cpu":
                print("  4. Ensure the LiteRT-LM server is running for the monitor's "
                      "analyst (cpu backend; default: http://localhost:9379)")
            else:
                print("  4. Ensure `hailo-ollama` is running for the monitor's analyst "
                      "(default: http://localhost:8000)")
        sys.exit(1)

    if controller.voice:
        # In voice mode we speak the same words the Bittle's own voice-command
        # module listens for, and that module re-arms itself at every boot —
        # so mute it for this session (no-op if the board has no voice module).
        await controller.deactivate_voice_mode()

    try:
        await controller.start_monitor()
        await controller.interactive_chat()
    finally:
        await controller.stop_monitor()
        await controller.disconnect()
        print("Program terminated.")


if __name__ == "__main__":
    asyncio.run(main())

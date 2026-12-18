#!/usr/bin/env python3
"""
LLM-controlled Petoi Bittle using a LiteRT-LM OpenAI-compatible server
Main controller that bridges LiteRT-LM tool calls to actual robot commands

Usage:
    python llm_bittle_controller_litert.py
    python llm_bittle_controller_litert.py --monitor               # + background sensor monitor/analyst
    python llm_bittle_controller_litert.py --monitor --sensor distance   # which shared-socket sensor is clipped in
    python llm_bittle_controller_litert.py --max-tokens 8192       # smaller context budget (less RAM)

Requires a running `litert-lm serve` (default http://localhost:9379):
    litert-lm import --from-huggingface-repo google/gemma-3n-E2B-it-litert-lm gemma-3n-E2B-it-int4.litertlm gemma4-e2b
    litert-lm serve --host 127.0.0.1 --port 9379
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

logger = logging.getLogger("llm_bittle_controller_litert")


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
    LiteRT-LM call to a worker thread. ``LLMBittleController.chat()`` reads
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
        # bittle / litert_lm_url are read from the controller at use time, not
        # cached here, so the robot link can be (re)established underneath us.
        self.analyst_model = analyst_model or controller.model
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
        print(f"👁 Sensor monitor started (poll {self.poll_interval:.0f}s, analyst: {self.analyst_model})")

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
        actually sampling, and what the analyst concluded for the goal."""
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
        # LiteRT-LM OpenAI-compatible server: response is in choices[0].message.
        resp = requests.post(
            self.controller.litert_lm_url,
            json={
                # Same <id>,,<max-token> override as the main model so the
                # analyst can't 500 on a long history of samples either.
                "model": self.controller._model_param(self.analyst_model),
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "temperature": 0.2,
            },
            timeout=30,
        )
        resp.raise_for_status()
        choices = resp.json().get("choices") or [{}]
        return choices[0].get("message", {}).get("content") or ""

    async def _analyze(self) -> None:
        try:
            analysis = await asyncio.get_running_loop().run_in_executor(
                None, self._call_analyst, self._analyst_prompt()
            )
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

    # LiteRT-LM models have a limited context window shared by the system prompt,
    # all tool schemas, and the conversation history.
    #
    # The `litert-lm serve` engine allocates only 4096 tokens by default, but our
    # fixed overhead (system prompt ~1.2k + 21 tool schemas ~2k tokens) already
    # consumes most of it, so any real tool loop overflows with
    # "Input token ids are too long ... 4xxx >= 4096". The model file itself
    # allows much more (gemma4-e2b: 32003, `litert-lm describe`), and litert-lm
    # accepts a per-request override in the `model` field:
    #   "<model-id>[,<backend>[,<max-token>]]"
    # MAX_CONTEXT_TOKENS is the budget we request; _model_param() encodes it.
    # _trim_history() additionally trims the history so requests stay under the
    # budget even if it is lowered (e.g. on a memory-constrained Pi).
    MAX_CONTEXT_TOKENS = 16384
    # Conservative chars-per-token for budgeting: real gemma-3n text runs
    # ~3.5-4 chars/token, JSON/dense text less — so chars/3 OVERestimates
    # tokens, keeping the budget safe.
    CHARS_PER_TOKEN = 3
    # Reserved for the model's own reply (output tokens count against the same
    # budget) plus server-side prompt-template overhead.
    OUTPUT_HEADROOM_TOKENS = 512
    # How many times chat() will force another round when the model returns a
    # final text answer while the monitor still says "Goal check: NOT YET".
    # Bounded so a finished (or failing) run can still terminate.
    MAX_GOAL_NUDGES = 3
    MAX_HISTORY_MESSAGES = 20
    MAX_TOOL_RESULT_CHARS = 500

    def __init__(self, bittle_address: Optional[str] = None, debug: Optional[bool] = None,
                 monitor: bool = False, poll_interval: float = 3.0,
                 analyst_model: Optional[str] = None, sensor: str = "light",
                 max_tokens: Optional[int] = None):
        self.bittle = BittleBLEController(address=bittle_address, command_delay=0.05)
        # LiteRT-LM `litert-lm serve` defaults to 0.0.0.0:9379
        base_url = os.environ.get("LITERT_LM_URL", "http://localhost:9379").rstrip("/")
        self.litert_lm_url = f"{base_url}/v1/chat/completions"
        self.models_url = f"{base_url}/v1/models"
        # Model name in the LiteRT-LM local registry (see `litert-lm list`).
        # If unset, we pick the first model reported by GET /v1/models.
        self.model = os.environ.get("LITERT_LM_MODEL", "gemma4-e2b")
        # Context budget (tokens) requested per request via the `model` field's
        # <id>,,<max-token> override — see _model_param(). The litert-lm engine
        # defaults to 4096, which our system prompt + tool schemas alone nearly
        # exhaust; gemma4-e2b's model file allows up to 32003.
        if max_tokens is None:
            max_tokens = int(os.environ.get("LITERT_LM_MAX_TOKENS", self.MAX_CONTEXT_TOKENS))
        self.max_tokens = max_tokens
        self.conversation_history = []
        # Serializes request/response sensor reads: the monitor's poll and the
        # LLM's sensor tool calls share the robot's single response queue.
        self.sensor_lock = asyncio.Lock()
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
        """Encode the per-request context budget into the `model` field.

        litert-lm's OpenAI handler accepts "<model-id>[,<backend>[,<max-token>]]"
        (openai_common.parse_model_parameter); the backend slot is left empty so
        the engine default is kept. Without the override the engine caps every
        request at 4096 tokens and rejects ours with a 500.
        """
        if self.max_tokens and self.max_tokens > 0:
            return f"{model},,{self.max_tokens}"
        return model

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

    async def start_monitor(self) -> None:
        """Start the background sensor monitor (if enabled via --monitor)."""
        if self.monitor:
            await self.monitor.start()

    async def stop_monitor(self) -> None:
        """Stop the background sensor monitor."""
        if self.monitor:
            await self.monitor.stop()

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
                            "enum": list(SKILLS.keys()),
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
                "name": "bittle_sequence_motion",
                "description": "Execute a sequence of movements to create custom behaviors",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "sequence": {
                            "type": "array",
                            "description": "List of motion steps",
                            "items": {
                                "type": "object",
                            },
                        },
                        "repeat": {
                            "type": "integer",
                            "description": "Number of times to repeat (default: 1)",
                            "default": 1,
                            "minimum": 1,
                        },
                    },
                    "required": ["sequence"],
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
                "name": "bittle_calibrate_motor",
                "description": "Calibrate a specific motor to its neutral position",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "motor_name": {
                            "type": "string",
                            "description": "Motor to calibrate",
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
                        "offset": {
                            "type": "integer",
                            "description": "Calibration offset in degrees (default: 0)",
                            "default": 0,
                        },
                    },
                    "required": ["motor_name"],
                },
            },
            {
                "name": "bittle_read_light",
                "description": "Read the ambient light sensor(s). Returns a brightness/ADC value per side; side 'both' reads left and right.",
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
            {
                "name": "bittle_read_back_touch",
                "description": "Read the back touch sensor. Returns which of the four pads was touched (Front Left / Front Right / Center / Back).",
                "parameters": {
                    "type": "object",
                    "properties": {},
                },
            },
            {
                "name": "bittle_read_imu",
                "description": "Read the IMU (accelerometer and gyroscope). Returns accel_x/y/z and gyro_x/y/z, useful for balance and orientation.",
                "parameters": {
                    "type": "object",
                    "properties": {},
                },
            },
            {
                "name": "bittle_read_gesture",
                "description": "Wait for and read a hand gesture (up / down / left / right). Ask the user to wave a hand near the robot while this runs.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "timeout": {
                            "type": "number",
                            "description": "How long to wait for a gesture, in seconds (default: 5)",
                            "default": 5,
                            "minimum": 1,
                            "maximum": 10,
                        }
                    },
                },
            },
            {
                "name": "bittle_read_vision",
                "description": "Wait for and read one camera detection from the Vision AI (Grove Vision AI V2). Returns the target's position (x, y in the 240x240 frame, centered so -120..120), its size, and a position label. Ask the user to put a face, an animal, or a clear object in front of the camera while this runs.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "timeout": {
                            "type": "number",
                            "description": "How long to wait for a detection, in seconds (default: 10)",
                            "default": 10,
                            "minimum": 1,
                            "maximum": 30,
                        }
                    },
                },
            },
            {
                "name": "bittle_activate_back_touch",
                "description": "Activate the back touch sensor mode (enables the 4-pad back touch module).",
                "parameters": {
                    "type": "object",
                    "properties": {},
                },
            },
            {
                "name": "bittle_activate_gesture",
                "description": "Activate the gesture sensor and start the continuous value stream. Optionally let the dog react (sit/scratch/head turn) to each gesture.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "reactions": {
                            "type": "boolean",
                            "description": "Whether the robot should react to gestures (default: false, stays still)",
                            "default": False,
                        }
                    },
                },
            },
            {
                "name": "bittle_activate_vision",
                "description": "Activate the Vision AI camera and start the continuous detection stream. Optionally let the dog track the target with its head (reactions).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "reactions": {
                            "type": "boolean",
                            "description": "Whether the robot should track the target with its head (default: false, stays still)",
                            "default": False,
                        }
                    },
                },
            },
            {
                "name": "bittle_deactivate_light",
                "description": "Deactivate the light sensor mode (turns the light module off on the shared sensor pins).",
                "parameters": {
                    "type": "object",
                    "properties": {},
                },
            },
            {
                "name": "bittle_deactivate_distance",
                "description": "Deactivate the IR distance sensor mode (turns the distance module off).",
                "parameters": {
                    "type": "object",
                    "properties": {},
                },
            },
            {
                "name": "bittle_deactivate_touch",
                "description": "Deactivate the touch sensor mode (turns the touch module off).",
                "parameters": {
                    "type": "object",
                    "properties": {},
                },
            },
            {
                "name": "bittle_deactivate_back_touch",
                "description": "Deactivate the back touch sensor mode (turns the 4-pad back touch module off).",
                "parameters": {
                    "type": "object",
                    "properties": {},
                },
            },
            {
                "name": "bittle_deactivate_gesture",
                "description": "Deactivate the gesture sensor and stop the continuous value stream.",
                "parameters": {
                    "type": "object",
                    "properties": {},
                },
            },
            {
                "name": "bittle_deactivate_vision",
                "description": "Deactivate the Vision AI camera and stop the continuous detection stream.",
                "parameters": {
                    "type": "object",
                    "properties": {},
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
            # read, which works without the module active).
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
        # The robot's BLE link is ONE connection with a shared response queue,
        # and its reconnect / start_notify path is not safe for two actors at
        # once. The LLM chat loop and the background monitor are exactly those
        # two actors, so serialize every tool call against the monitor's poll —
        # only one of them may be on the link at any moment.
        async with self.sensor_lock:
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
        """The 'Background Sensor Monitor' section of the system prompt,
        tailored to which shared-socket sensor is actually clipped in."""
        if self.monitor:
            attached = self.monitor.sensor
            others = [s for s in ATTACHABLE_SENSORS if s != attached]
            return (
                "## Background Sensor Monitor (running)\n\n"
                "Only ONE sensor is clipped into the robot's single shared head socket — "
                "the light, distance, and touch sensors all sit on the same pins and are "
                f"alternate functions of it. The attached sensor is: {attached}. The other "
                f"shared-socket sensor(s) ({', '.join(others)}) are NOT present: do not read "
                "them; they return nothing, and activating one would switch the attached "
                "sensor off.\n\n"
                "A background worker samples the attached " + attached + " sensor continuously "
                "and has a small model analyze the trend against the user's goal. Before each "
                "of your replies a fresh \"[SENSOR MONITOR]\" report is inserted into your "
                "context.\n"
                "- For goals with a stop condition (\"walk forward until it gets bright\", "
                "\"back away until the object is far\"): act in short steps — walk a couple of "
                "steps, then check the report; when the analyst says \"Goal check: MET\", "
                "stop and confirm it to the user\n"
                "- A text reply does NOT move the robot — only a tool call does. If the "
                "latest report still says \"Goal check: NOT YET\", your next message must be "
                "another tool call (the matching walk skill), not a promise to keep walking\n"
                "- Safety: if the attached sensor reads something near/very near (distance), "
                "or that it is touched (touch), while you are walking, turn or stop instead of "
                "continuing straight\n"
            )
        return (
            "## Background Sensor Monitor (when running with --monitor)\n\n"
            "A background worker samples the attached sensor continuously and has a small "
            "model analyze the trend against the user's goal. Before each of your replies a "
            "fresh \"[SENSOR MONITOR]\" report is inserted into your context.\n"
            "- For goals with a stop condition (\"walk forward until it gets bright\", "
            "\"back away until the object is far\"): act in short steps — walk a couple of "
            "steps, then check the report; when the analyst says \"Goal check: MET\", "
            "stop and confirm it to the user\n"
            "- Safety: if the attached sensor reads something near/very near (distance), or "
            "that it is touched (touch), while you are walking, turn or stop instead of "
            "continuing straight\n"
        )

    def get_system_prompt(self) -> str:
        """Return the system prompt for the LLM"""
        return """You are a helpful assistant that controls a Petoi Bittle robot. You have access to tools
that allow you to make the robot move, execute behaviors, and query its status.

## Core Capabilities

You can control the Bittle robot through the following tools:
1. Execute predefined skills (sit, stand, walk, etc.)
2. Control individual servo motors for precise movements
3. Create custom motion sequences
4. Query robot status and battery level
5. Make the robot beep for feedback
6. Calibrate motors to neutral positions
7. Read sensors to perceive the environment (light, distance, touch, IMU, gestures, vision)

## Sensors

Use the sensor tools to react to the world around the robot:
- bittle_read_light — ambient light level on each side ('L', 'R', or 'both'). This is a
  plain read only — it does NOT make the dog react to the light
- bittle_read_distance — IR distance to nearby objects; a closer object gives a lower value.
  Plain read only — it does NOT make the dog react to the distance
- bittle_read_touch — front touch pads; 1 = touched, 0 = not touched. Plain read only — it
  does NOT make the dog react to being touched
- bittle_read_back_touch — which back pad was touched (Front Left / Front Right / Center / Back)
- bittle_read_imu — accelerometer + gyroscope, useful for checking balance and orientation
- bittle_read_gesture — a hand gesture (up / down / left / right); ask the user to wave a hand
  near the robot while it runs
- bittle_read_vision — one detection from the Vision AI camera: target position (x, y in the
  240x240 frame, centered -120..120), size, and a position label (e.g. "upper left", "center");
  ask the user to put a face, an animal, or a clear object in front of the camera while it runs.
  A larger size means the target is closer. You can use the position to turn the neck toward
  the target, and the size to tell how close something is

Combine perception with action, e.g. read distance before walking to avoid collisions, read touch
to react when the robot is petted, or read the IMU to right itself if it seems unbalanced.

""" + self._monitor_prompt_section() + """
Some sensors can be switched on or off with the matching bittle_activate_* /
bittle_deactivate_* tools (bittle_activate_back_touch / bittle_deactivate_back_touch,
bittle_activate_gesture / bittle_deactivate_gesture, bittle_activate_vision /
bittle_deactivate_vision). bittle_activate_vision also has a "reactions" option that makes the
dog track the target with its head. The read tools already enable the mode they need, so this
is only necessary when you want to switch sensor modes yourself.

The light, distance, and touch sensors are READ-ONLY on purpose: there is no
bittle_activate_light / bittle_activate_distance / bittle_activate_touch, because enabling
those modules (firmware 'XL' / 'XD' / 'XT') makes the dog react to them on its own — turning
toward light, reacting to distance, reacting when petted — which overrides your control.
Read them with bittle_read_light / bittle_read_distance / bittle_read_touch instead; those
are plain pin reads that trigger no reaction. If one of those auto-responses is already on
(turned on by the app or an earlier session), use the matching bittle_deactivate_light /
bittle_deactivate_distance / bittle_deactivate_touch to switch it off.

## Guidelines

- Always be cautious with motor commands to avoid damaging the robot
- Motor angles must be between -90° and +90°
- Skills are the safest way to make the robot move - use them when possible
- Use motor control for fine adjustments or creative animations
- Always check robot status before executing complex sequences
- If the user asks for impossible movements, explain why and suggest alternatives

## Natural Language Understanding

Interpret user requests creatively:
- "Look around" → Move neck left and right
- "Dance" → Combine walking and trotting motions
- "Express confusion" → Tilt neck and adjust arms
- "Get tired" → Transition from walking to sitting down

When users describe emotions or actions, break them down into robot movements that
express those concepts.

## Safety First

- Before executing new motions, check the robot is connected
- Avoid extreme angles or rapid movements that could strain servos
- Respect the robot's physical limitations
- Always provide feedback on what the robot is doing"""

    def _trim_history(self, overhead_chars: int = 0) -> None:
        """Keep the conversation history bounded so requests stay under the
        model's context budget.

        Two bounds apply: the message-count cap (MAX_HISTORY_MESSAGES) and a
        token budget — the requested context (self.max_tokens) minus headroom
        for the reply, minus ``overhead_chars`` (the system prompt, tool
        schemas and monitor report, which the caller measures). History is
        dropped oldest-first until it fits.

        Any leading ``tool`` results whose assistant ``tool_calls`` anchor was
        trimmed off are dropped too — a tool result with no preceding tool call
        is an invalid message that the server would reject.
        """
        msgs = self.conversation_history
        if len(msgs) > self.MAX_HISTORY_MESSAGES:
            msgs[:] = msgs[-self.MAX_HISTORY_MESSAGES:]
        # Token budget: estimate from serialized size (conservative, see
        # CHARS_PER_TOKEN), so this also guards a small --max-tokens setting.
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
                # thread so the event loop stays free. A blocking requests.post
                # here would freeze the loop — and with it the background
                # monitor and the BLE notification handler — for the entire
                # inference, so the model would always read a stale sensor
                # report. Freeing the loop lets the monitor poll and the report
                # stay fresh between tool calls.
                loop = asyncio.get_running_loop()
                response = await loop.run_in_executor(
                    None, lambda: requests.post(self.litert_lm_url, json=payload, timeout=120)
                )
                response.raise_for_status()
                result = response.json()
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
        print("Type your commands in natural language (e.g., 'make Bittle dance')")
        print("Type 'exit' to quit\n")

        loop = asyncio.get_event_loop()

        while True:
            try:
                user_input = await loop.run_in_executor(None, input, "You: ")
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
    parser = argparse.ArgumentParser(description="LLM-controlled Petoi Bittle (LiteRT-LM)")
    parser.add_argument("bittle_address", nargs="?", default=None,
                        help="Bittle Bluetooth address (optional; auto-discovers if omitted)")
    parser.add_argument("--monitor", action="store_true",
                        help="run a background sensor monitor that samples the attached "
                             "sensor and feeds an analyst model's condition report into every reply")
    parser.add_argument("--poll-interval", type=float, default=3.0,
                        help="sensor monitor poll interval in seconds (default 3; needs --monitor)")
    parser.add_argument("--analyst-model", default=None,
                        help="LiteRT-LM model for the monitor's condition analysis "
                             "(default: the main model / LITERT_LM_MODEL)")
    parser.add_argument("--sensor", choices=list(ATTACHABLE_SENSORS), default="light",
                        help="which shared-socket sensor is clipped into the Bittle's head "
                             "(only one of light/distance/touch can be attached at a time; "
                             "default light)")
    parser.add_argument("--max-tokens", type=int,
                        default=int(os.environ.get("LITERT_LM_MAX_TOKENS", LLMBittleController.MAX_CONTEXT_TOKENS)),
                        help="context budget (tokens) requested per LiteRT-LM request. "
                             "The litert-lm engine defaults to 4096, which is too small for "
                             "the system prompt + tool schemas + a real tool loop "
                             "(gemma4-e2b's model file allows up to 32003). Lower it on a "
                             "memory-constrained device (default %(default)s)")
    args = parser.parse_args()

    controller = LLMBittleController(
        bittle_address=args.bittle_address,
        monitor=args.monitor,
        poll_interval=args.poll_interval,
        analyst_model=args.analyst_model,
        sensor=args.sensor,
        max_tokens=args.max_tokens)

    if not await controller.connect():
        print("\n❌ Failed to connect to Bittle")
        print("Troubleshooting:")
        print("  1. Ensure Bittle is powered on")
        print("  2. Pair Bittle via Bluetooth settings")
        print("  3. Ensure `litert-lm serve` is running (default: http://localhost:9379)")
        sys.exit(1)

    try:
        await controller.start_monitor()
        await controller.interactive_chat()
    finally:
        await controller.stop_monitor()
        await controller.disconnect()
        print("Program terminated.")


if __name__ == "__main__":
    asyncio.run(main())

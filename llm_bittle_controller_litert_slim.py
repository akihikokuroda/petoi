#!/usr/bin/env python3
"""
LLM-controlled Petoi Bittle using a LiteRT-LM OpenAI-compatible server (SLIM)

A trimmed variant of llm_bittle_controller_litert.py for models with a small
context window (e.g. FunctionGemma-270m at ~1024 tokens). It sends a short
system prompt and a reduced set of tools so the per-request payload fits a small
edge model. All robot-side methods are unchanged; only what is shown to the
model (get_system_prompt / get_tools) is slimmed. The full-featured controller
exposes all 25 tools.

Usage:
    python llm_bittle_controller_litert_slim.py
    python llm_bittle_controller_litert_slim.py --voice                 # speak commands
    python llm_bittle_controller_litert_slim.py --voice --whisper-model small.en

Voice mode (optional):
    pip install faster-whisper sounddevice
    The Whisper model (base.en by default) downloads once from Hugging Face;
    see voice_input.py for how the listening/endpointing works.

Requires a running `litert-lm serve` (default http://localhost:9379):
    litert-lm import --from-huggingface-repo google/gemma-3n-E2B-it-litert-lm gemma-3n-E2B-it-int4.litertlm gemma4-e2b
    litert-lm serve --host 127.0.0.1 --port 9379
"""

import argparse
import asyncio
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


class LLMBittleController:
    """Bridge between a LiteRT-LM LLM and the Petoi Bittle robot"""

    # Targets small-context models (e.g. FunctionGemma-270m at ~1024 tokens),
    # where the short system prompt, the reduced tool schemas, and the history
    # all share one small window. If you still see "Input token ids are too
    # long", trim MAX_TOOL_RESULT_CHARS or MAX_HISTORY_MESSAGES further.
    MAX_HISTORY_MESSAGES = 4
    MAX_TOOL_RESULT_CHARS = 200

    def __init__(self, bittle_address: Optional[str] = None, debug: Optional[bool] = None,
                 voice: bool = False, whisper_model: str = "base.en"):
        self.bittle = BittleBLEController(address=bittle_address, command_delay=0.05)
        # LiteRT-LM `litert-lm serve` defaults to 0.0.0.0:9379
        base_url = os.environ.get("LITERT_LM_URL", "http://localhost:9379").rstrip("/")
        self.litert_lm_url = f"{base_url}/v1/chat/completions"
        self.models_url = f"{base_url}/v1/models"
        # Model name in the LiteRT-LM local registry (see `litert-lm list`).
        # If unset, we pick the first model reported by GET /v1/models.
        self.model = os.environ.get("LITERT_LM_MODEL", "gemma4-e2b")
        self.conversation_history = []
        if debug is None:
            debug = os.environ.get("BITTLE_DEBUG", "").strip().lower() in (
                "1", "true", "yes", "on",
            )
        self.debug = debug
        self._configure_logging()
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
            await self.bittle.activate_distance_mode()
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
            await self.bittle.activate_touch_mode()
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

        result_json = json.dumps(result.to_dict())
        logger.debug(
            "tool %s finished in %.1f ms -> success=%s result=%s",
            tool_name,
            (time.perf_counter() - start) * 1000,
            result.success,
            result_json,
        )
        return result_json

    def get_system_prompt(self) -> str:
        """Return the (deliberately short) system prompt for the LLM"""
        return """You control a Petoi Bittle robot. Carry out the user's request using the tools.
Prefer bittle_execute_skill for named actions (sit, stand, walk, trot, dance-like motions);
use bittle_control_motor for precise poses (angles -90 to 90 degrees); use the bittle_read_*
tools to check the surroundings before moving. Keep your reply to the user brief and say
what the robot did."""

    def _trim_history(self) -> None:
        """Keep the conversation history bounded so requests stay under the
        model's context window.

        Only the most recent messages are kept, and any leading ``tool`` results
        whose assistant ``tool_calls`` anchor was trimmed off are dropped —
        a tool result with no preceding tool call is an invalid message that the
        server would reject.
        """
        msgs = self.conversation_history
        if len(msgs) > self.MAX_HISTORY_MESSAGES:
            msgs[:] = msgs[-self.MAX_HISTORY_MESSAGES:]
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

        max_rounds = 10
        content = ""
        for _ in range(max_rounds):
            self._trim_history()
            payload = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": self.get_system_prompt()},
                    *self.conversation_history,
                ],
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
                response = requests.post(self.litert_lm_url, json=payload)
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
    parser = argparse.ArgumentParser(
        description="LiteRT-LM Petoi Bittle controller, slim (typed or voice)")
    parser.add_argument("bittle_address", nargs="?", default=None,
                        help="Bittle Bluetooth address (default: first found)")
    parser.add_argument("--voice", action="store_true",
                        help="take commands by voice (Whisper; pip install faster-whisper sounddevice)")
    parser.add_argument("--whisper-model", default="base.en",
                        help="Whisper model name (default base.en; small.en more accurate, ~2x slower)")
    args = parser.parse_args()

    controller = LLMBittleController(
        bittle_address=args.bittle_address,
        voice=args.voice,
        whisper_model=args.whisper_model)

    if not await controller.connect():
        print("\n❌ Failed to connect to Bittle")
        print("Troubleshooting:")
        print("  1. Ensure Bittle is powered on")
        print("  2. Pair Bittle via Bluetooth settings")
        print("  3. Ensure `litert-lm serve` is running (default: http://localhost:9379)")
        sys.exit(1)

    if controller.voice:
        # In voice mode we speak the same words the Bittle's own voice-command
        # module listens for, and that module re-arms itself at every boot —
        # so mute it for this session (no-op if the board has no voice module).
        await controller.deactivate_voice_mode()

    try:
        await controller.interactive_chat()
    finally:
        await controller.disconnect()
        print("Program terminated.")


if __name__ == "__main__":
    asyncio.run(main())

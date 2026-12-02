#!/usr/bin/env python3
"""
Whisper voice front-end for the Bittle controllers (mic -> text).

Plugs in where the controllers call `input()`:

    controller.voice.listen() -> str   # transcribed command, or "" if none heard

Design notes:
  - faster-whisper (CTranslate2, int8 on CPU): on a Raspberry Pi 5, `base.en`
    transcribes a 3-5 s utterance in roughly 1-3 s — fine for command->action.
    `small.en` is more accurate and about 2x slower.
  - No wake word in v1: each round the robot listens for up to
    `max_listen_s` seconds for "speech then silence" (energy endpointing) and
    transcribes whatever it captured. Servo noise is short and quiet; the
    minimum-speech check drops most of it.
  - Mic sample rate: PortAudio does no rate conversion, and several USB mics
    on a Pi refuse 16 kHz (paInvalidSampleRate). Capture therefore opens at
    the first of 16/44.1/48 kHz the mic accepts and resamples to 16 kHz.
  - The model downloads from Hugging Face on first run (cached in
    ~/.cache/huggingface) — the Pi needs network access once, like the
    Needle engine does.

Dependencies (voice mode only; typed mode needs neither):
    pip install faster-whisper sounddevice
    (on a Raspberry Pi also: sudo apt install libportaudio2)
"""

import logging
import time

SAMPLE_RATE = 16000
FLOOR_WINDOW_S = 0.5           # first ~0.5 s sets the noise floor
FRAME_S = 0.03                 # 30 ms — resolution of the energy endpointer
CANDIDATE_RATES = (16000, 44100, 48000)

logger = logging.getLogger("voice_input")


def _rms_01(pcm16: bytes) -> float:
    """RMS of a PCM16 chunk, scaled to 0..1."""
    import numpy as np
    if len(pcm16) < 2:
        return 0.0
    if len(pcm16) % 2:  # a trailing sample byte from the last odd-length slice
        pcm16 = pcm16[:-1]
    x = np.frombuffer(pcm16, dtype="<i2").astype(np.float32)
    return float(np.sqrt(np.mean(x * x)) / 32768.0)


def _resample16(pcm16: bytes, from_rate: int) -> bytes:
    """Linearly resample mono PCM16 to 16 kHz (Whisper's expected input)."""
    if len(pcm16) % 2:
        pcm16 = pcm16[:-1]
    if from_rate == SAMPLE_RATE:
        return pcm16
    import numpy as np
    x = np.frombuffer(pcm16, dtype="<i2").astype(np.float32)
    n_out = int(len(x) * SAMPLE_RATE / from_rate)
    pos = np.arange(n_out, dtype=np.float64) * from_rate / SAMPLE_RATE
    i0 = pos.astype(np.int64)
    i1 = np.minimum(i0 + 1, len(x) - 1)
    frac = (pos - i0).astype(np.float32)
    out = x[i0] * (1.0 - frac) + x[i1] * frac
    return np.clip(np.round(out), -32768, 32767).astype("<i2").tobytes()


class VoiceFrontEnd:
    """Records an utterance from the default mic and transcribes it with Whisper."""

    def __init__(self, model: str = "base.en", language: str = "en",
                 max_listen_s: float = 10.0, silence_s: float = 0.8,
                 min_speech_s: float = 0.3):
        try:
            import numpy as np
            from faster_whisper import WhisperModel
        except ImportError as e:
            raise RuntimeError(
                "voice input needs faster-whisper and sounddevice: "
                "pip install faster-whisper sounddevice"
            ) from e

        self._np = np
        self.max_listen_s = max_listen_s
        self.silence_s = silence_s
        self.min_speech_s = min_speech_s
        self.language = language

        logger.info("loading Whisper model %r (int8/CPU)", model)
        t0 = time.monotonic()
        self._model = WhisperModel(model, device="cpu", compute_type="int8")
        logger.info("Whisper %r ready in %.1f s", model, time.monotonic() - t0)

    # ------------------------------------------------------------------ record

    def record_utterance(self):
        """Record until 'speech then silence'. Returns raw 16 kHz mono PCM16
        bytes (resampled if the mic needed another rate), or None if nothing
        speech-like was heard within max_listen_s."""
        try:
            import sounddevice as sd
        except Exception as e:   # e.g. "PortAudio library not found"
            raise RuntimeError(
                f"microphone unavailable: {e}. On a Raspberry Pi, PortAudio is "
                "a separate system library: sudo apt install libportaudio2"
            ) from e

        buf = bytearray()   # the audio callback appends (atomic in CPython)

        def callback(indata, _frames, _time, status):
            if status:
                logger.debug("audio status: %s", status)
            buf.extend(indata)

        # Several USB mics on a Pi refuse 16 kHz (PortAudio does no rate
        # conversion), so open at the first rate the mic accepts.
        stream, rate, last_err = None, None, None
        for cand in CANDIDATE_RATES:
            try:
                stream = sd.RawInputStream(
                    samplerate=cand, blocksize=int(cand * FRAME_S),
                    dtype="int16", channels=1, callback=callback)
                stream.__enter__()
                rate = cand
                break
            except Exception as e:   # PortAudioError subclasses Exception, not OSError
                last_err = e
                logger.debug("mic open at %d Hz failed: %s", cand, e)
        if stream is None:
            raise RuntimeError(
                f"microphone unavailable: {last_err}. Verify with: "
                'python3 -c "import sounddevice as sd; sd.print_devices()" and '
                "arecord -l (on a Raspberry Pi, also: sudo apt install libportaudio2)"
            )
        if rate != SAMPLE_RATE:
            logger.info("mic rejected 16 kHz; capturing at %d Hz and resampling", rate)

        try:
            frame_bytes = int(rate * FRAME_S) * 2         # 30 ms of PCM16 mono
            floor_bytes = int(rate * 2 * FLOOR_WINDOW_S)  # 0.5 s of PCM16 mono
            t_start = time.monotonic()
            floor = None        # noise-floor RMS, estimated from the first 0.5 s
            thr = None
            last_speech = None  # monotonic time of the last above-threshold frame
            speech_seconds = 0.0
            processed = 0       # bytes in buf already scored

            while time.monotonic() - t_start < self.max_listen_s:
                # Score whatever audio arrived since the last poll. The
                # backend may deliver blocks of a different size than asked,
                # so score in 30 ms sub-frames of one contiguous chunk.
                chunk = bytes(buf[processed:len(buf) - 1]) if len(buf) > processed else b""
                if chunk:
                    processed += len(chunk)
                    for off in range(0, len(chunk), frame_bytes):
                        frame = chunk[off:off + frame_bytes]
                        if floor is None:
                            if processed >= floor_bytes:
                                head = bytes(buf[:floor_bytes])
                                floor = _rms_01(head)
                                thr = max(floor * 3.0, 0.010)
                                logger.debug("noise floor %.5f, threshold %.5f", floor, thr)
                        elif _rms_01(frame) > thr:
                            last_speech = time.monotonic()
                            speech_seconds += FRAME_S

                if (last_speech is not None
                        and time.monotonic() - last_speech >= self.silence_s):
                    if speech_seconds >= self.min_speech_s:
                        break
                    # brief blip (servo, click): treat as noise, keep listening
                    logger.debug("ignoring %.2f s blip", speech_seconds)
                    last_speech = None
                    speech_seconds = 0.0
                time.sleep(0.02)

            if speech_seconds < self.min_speech_s:
                return None    # max_listen_s elapsed with no real speech
            return _resample16(bytes(buf[:processed]), rate)
        finally:
            stream.__exit__(None, None, None)

    # ------------------------------------------------------------- transcribe

    def transcribe(self, pcm16: bytes) -> str:
        """Transcribe raw 16 kHz mono PCM16 bytes. '' if nothing was said."""
        if len(pcm16) % 2:
            pcm16 = pcm16[:-1]
        x = self._np.frombuffer(pcm16, dtype="<i2").astype(self._np.float32) / 32768.0
        if len(x) < SAMPLE_RATE * 0.1:
            return ""
        segments, _info = self._model.transcribe(
            x,
            language=self.language,
            beam_size=1,                    # greedy: fastest on Pi 5
            condition_on_previous_text=False,
            without_timestamps=True,
        )
        return " ".join(s.text.strip() for s in segments).strip()

    def listen(self) -> str:
        """One round: listen, then transcribe. '' means nothing was heard."""
        pcm = self.record_utterance()
        if pcm is None:
            return ""
        text = self.transcribe(pcm)
        logger.info("heard: %r", text)
        return text

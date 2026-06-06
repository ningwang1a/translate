"""
Real-time-ish AI simultaneous interpreter.

Features:
- Record microphone audio continuously.
- Detect short English utterances with simple voice activity detection.
- Transcribe locally with faster-whisper.
- Translate English to Chinese with DeepSeek API.
- Speak the translated Chinese with local Windows TTS.
- Show source and translation in a small Tkinter GUI.

Run:
    set DEEPSEEK_API_KEY=your_api_key
    python ai_interpreter.py
"""

from __future__ import annotations

import os
import queue
import re
import tempfile
import threading
import time
import tkinter as tk
from dataclasses import dataclass
from tkinter import messagebox, scrolledtext, ttk

import numpy as np
import pyttsx3
import sounddevice as sd
import soundfile as sf
from faster_whisper import WhisperModel
from openai import OpenAI


SAMPLE_RATE = 16_000
CHANNELS = 1
BLOCK_SIZE = 1024
API_KEY_PATTERN = re.compile(r"sk-[A-Za-z0-9_-]+")


@dataclass
class AppConfig:
    """Runtime settings that can be tuned with environment variables."""

    local_whisper_model: str = os.getenv("LOCAL_WHISPER_MODEL", "base")
    local_whisper_device: str = os.getenv("LOCAL_WHISPER_DEVICE", "cpu")
    local_whisper_compute_type: str = os.getenv("LOCAL_WHISPER_COMPUTE_TYPE", "int8")
    deepseek_base_url: str = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    translation_model: str = os.getenv("DEEPSEEK_MODEL", "deepseek-v4-flash")
    tts_rate: int = int(os.getenv("TTS_RATE", "175"))
    tts_voice: str = os.getenv("TTS_VOICE", "")
    silence_threshold: float = float(os.getenv("SILENCE_THRESHOLD", "0.003"))
    min_speech_seconds: float = float(os.getenv("MIN_SPEECH_SECONDS", "0.45"))
    end_silence_seconds: float = float(os.getenv("END_SILENCE_SECONDS", "0.6"))
    max_utterance_seconds: float = float(os.getenv("MAX_UTTERANCE_SECONDS", "8.0"))


class InterpreterWorker:
    """Owns microphone capture and the AI processing pipeline."""

    def __init__(
        self,
        ui_queue: queue.Queue[tuple[str, str]],
        config: AppConfig,
        api_key: str | None,
        input_device: int | None,
    ) -> None:
        self.ui_queue = ui_queue
        self.config = config
        self.client = OpenAI(api_key=api_key, base_url=config.deepseek_base_url)
        self.whisper_model: WhisperModel | None = None
        self.input_device = input_device
        self.audio_queue: queue.Queue[np.ndarray] = queue.Queue()
        self.stop_event = threading.Event()
        self.worker_thread: threading.Thread | None = None
        self.stream: sd.InputStream | None = None
        self.play_lock = threading.Lock()
        self.last_level_sent = 0.0
        self.last_voice_status_sent = 0.0

    def start(self) -> None:
        if self.worker_thread and self.worker_thread.is_alive():
            return

        self.stop_event.clear()
        self.worker_thread = threading.Thread(target=self._run, daemon=True)
        self.worker_thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        if self.stream:
            self.stream.stop()
            self.stream.close()
            self.stream = None

    def _audio_callback(self, indata, frames, time_info, status) -> None:
        if status:
            self.ui_queue.put(("status", f"Audio status: {status}"))
        mono = np.asarray(indata[:, 0], dtype=np.float32).copy()
        self.audio_queue.put(mono)

        now = time.monotonic()
        if now - self.last_level_sent >= 0.12:
            rms = float(np.sqrt(np.mean(np.square(mono))))
            level = min(100, int(rms * 2500))
            self.ui_queue.put(("level", str(level)))
            self.last_level_sent = now

    def _run(self) -> None:
        try:
            self.ui_queue.put(("status", f"Loading local Whisper model: {self.config.local_whisper_model}..."))
            self.whisper_model = WhisperModel(
                self.config.local_whisper_model,
                device=self.config.local_whisper_device,
                compute_type=self.config.local_whisper_compute_type,
            )

            self.ui_queue.put(("status", "Opening microphone..."))
            self.stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=CHANNELS,
                blocksize=BLOCK_SIZE,
                dtype="float32",
                device=self.input_device,
                callback=self._audio_callback,
            )

            with self.stream:
                self.ui_queue.put(("status", "Listening. Speak English into the microphone."))
                self._process_microphone_audio()
        except Exception as exc:  # GUI apps should surface background errors clearly.
            self.ui_queue.put(("error", f"{type(exc).__name__}: {exc}"))

    def _process_microphone_audio(self) -> None:
        speech_frames: list[np.ndarray] = []
        speech_started_at: float | None = None
        silent_seconds = 0.0

        while not self.stop_event.is_set():
            try:
                block = self.audio_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            block_seconds = len(block) / SAMPLE_RATE
            rms = float(np.sqrt(np.mean(np.square(block))))
            is_voice = rms >= self.config.silence_threshold

            if is_voice:
                if speech_started_at is None:
                    speech_started_at = time.monotonic()
                    self.ui_queue.put(("status", "Speech detected..."))
                elif time.monotonic() - self.last_voice_status_sent >= 1.0:
                    self.ui_queue.put(("status", f"Recording speech... level={int(rms * 2500)}"))
                    self.last_voice_status_sent = time.monotonic()
                silent_seconds = 0.0
                speech_frames.append(block)
            elif speech_started_at is not None:
                silent_seconds += block_seconds
                speech_frames.append(block)

            if speech_started_at is None:
                continue

            utterance_seconds = sum(len(frame) for frame in speech_frames) / SAMPLE_RATE
            long_enough = utterance_seconds >= self.config.min_speech_seconds
            silence_finished = silent_seconds >= self.config.end_silence_seconds
            too_long = utterance_seconds >= self.config.max_utterance_seconds

            if long_enough and (silence_finished or too_long):
                audio = np.concatenate(speech_frames)
                captured_seconds = len(audio) / SAMPLE_RATE
                speech_frames = []
                speech_started_at = None
                silent_seconds = 0.0

                self.ui_queue.put(("status", f"Captured {captured_seconds:.1f}s of audio. Processing..."))
                self._handle_utterance(audio)

    def _handle_utterance(self, audio: np.ndarray) -> None:
        self._pause_capture()
        try:
            self.ui_queue.put(("status", "Transcribing locally with faster-whisper..."))
            original = self._transcribe(audio)
            original = original.strip()
            if not original:
                self.ui_queue.put(("status", "Audio was captured, but local Whisper did not detect text. Listening..."))
                return

            self.ui_queue.put(("original", original))
            self.ui_queue.put(("status", "Translating to Chinese..."))
            translation = self._translate(original)
            self.ui_queue.put(("translation", translation))

            self.ui_queue.put(("status", "Speaking translation..."))
            self._speak(translation)
        finally:
            self._drain_audio_queue()
            self._resume_capture()
            self.ui_queue.put(("status", "Listening."))

    def _pause_capture(self) -> None:
        if self.stream and self.stream.active:
            self.stream.stop()

    def _resume_capture(self) -> None:
        if self.stream and not self.stop_event.is_set() and not self.stream.active:
            self.stream.start()

    def _drain_audio_queue(self) -> None:
        while True:
            try:
                self.audio_queue.get_nowait()
            except queue.Empty:
                break

    def _transcribe(self, audio: np.ndarray) -> str:
        if self.whisper_model is None:
            raise RuntimeError("Local Whisper model is not loaded.")

        path = self._write_temp_wav(audio)
        try:
            segments, _ = self.whisper_model.transcribe(
                path,
                language="en",
                vad_filter=False,
                beam_size=1,
                condition_on_previous_text=False,
                initial_prompt="The following is clear spoken English.",
            )
            return "".join(segment.text for segment in segments)
        finally:
            self._delete_file(path)

    def _translate(self, text: str) -> str:
        response = self.client.chat.completions.create(
            model=self.config.translation_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Translate English speech transcripts into natural Simplified Chinese. "
                        "Return only the Chinese translation. Preserve names, numbers, and intent. "
                        "Do not explain."
                    ),
                },
                {"role": "user", "content": text},
            ],
            temperature=0.2,
            max_tokens=512,
            extra_body={"thinking": {"type": "disabled"}},
        )
        content = response.choices[0].message.content
        return (content or "").strip()

    def _speak(self, text: str) -> None:
        # Use a lock so multiple TTS responses never play over each other.
        with self.play_lock:
            engine = pyttsx3.init()
            engine.setProperty("rate", self.config.tts_rate)
            if self.config.tts_voice:
                for voice in engine.getProperty("voices"):
                    if self.config.tts_voice.lower() in voice.name.lower():
                        engine.setProperty("voice", voice.id)
                        break
            engine.say(text)
            engine.runAndWait()

    @staticmethod
    def _write_temp_wav(audio: np.ndarray) -> str:
        path = tempfile.NamedTemporaryFile(delete=False, suffix=".wav").name
        clipped = np.clip(audio, -1.0, 1.0)
        sf.write(path, clipped, SAMPLE_RATE, subtype="PCM_16")
        return path

    @staticmethod
    def _delete_file(path: str) -> None:
        try:
            os.remove(path)
        except OSError:
            pass


class InterpreterApp(tk.Tk):
    """Small Tkinter GUI for the interpreter."""

    def __init__(self) -> None:
        super().__init__()
        self.title("AI Simultaneous Interpreter")
        self.geometry("860x620")
        self.minsize(720, 520)

        self.ui_queue: queue.Queue[tuple[str, str]] = queue.Queue()
        self.config_data = AppConfig()
        self.worker: InterpreterWorker | None = None
        self.input_devices = self._load_input_devices()

        self._build_ui()
        self._poll_ui_queue()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(2, weight=1)

        header = ttk.Frame(self, padding=(16, 14, 16, 8))
        header.grid(row=0, column=0, sticky="ew")
        header.columnconfigure(0, weight=1)

        title = ttk.Label(header, text="DeepSeek English -> Chinese Interpreter", font=("Segoe UI", 16, "bold"))
        title.grid(row=0, column=0, sticky="w")

        controls = ttk.Frame(header)
        controls.grid(row=0, column=1, sticky="e")

        self.start_button = ttk.Button(controls, text="Start", command=self._start)
        self.start_button.grid(row=0, column=0, padx=(0, 8))

        self.stop_button = ttk.Button(controls, text="Stop", command=self._stop, state="disabled")
        self.stop_button.grid(row=0, column=1)

        settings = ttk.Frame(self, padding=(16, 0, 16, 8))
        settings.grid(row=1, column=0, sticky="ew")
        settings.columnconfigure(1, weight=1)
        settings.columnconfigure(3, weight=1)

        ttk.Label(settings, text="DeepSeek Key").grid(row=0, column=0, sticky="w", padx=(0, 8))
        self.api_key_var = tk.StringVar(value=os.getenv("DEEPSEEK_API_KEY", ""))
        self.api_key_entry = ttk.Entry(settings, textvariable=self.api_key_var, show="*")
        self.api_key_entry.grid(row=0, column=1, sticky="ew", padx=(0, 16))

        ttk.Label(settings, text="Microphone").grid(row=0, column=2, sticky="w", padx=(0, 8))
        self.device_var = tk.StringVar()
        self.device_combo = ttk.Combobox(
            settings,
            textvariable=self.device_var,
            values=[label for _, label in self.input_devices],
            state="readonly",
        )
        self.device_combo.grid(row=0, column=3, sticky="ew")
        if self.input_devices:
            self.device_combo.current(0)

        ttk.Label(settings, text="Mic Level").grid(row=1, column=0, sticky="w", padx=(0, 8), pady=(8, 0))
        self.mic_level_var = tk.IntVar(value=0)
        self.mic_level_bar = ttk.Progressbar(settings, variable=self.mic_level_var, maximum=100)
        self.mic_level_bar.grid(row=1, column=1, columnspan=3, sticky="ew", pady=(8, 0))

        body = ttk.Frame(self, padding=(16, 8, 16, 12))
        body.grid(row=2, column=0, sticky="nsew")
        body.columnconfigure(0, weight=1)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(1, weight=1)

        ttk.Label(body, text="Original English", font=("Segoe UI", 11, "bold")).grid(row=0, column=0, sticky="w")
        ttk.Label(body, text="Chinese Translation", font=("Segoe UI", 11, "bold")).grid(row=0, column=1, sticky="w")

        self.original_text = scrolledtext.ScrolledText(body, wrap=tk.WORD, height=18, font=("Segoe UI", 11))
        self.original_text.grid(row=1, column=0, sticky="nsew", padx=(0, 8), pady=(6, 0))

        self.translation_text = scrolledtext.ScrolledText(body, wrap=tk.WORD, height=18, font=("Microsoft YaHei UI", 11))
        self.translation_text.grid(row=1, column=1, sticky="nsew", padx=(8, 0), pady=(6, 0))

        footer = ttk.Frame(self, padding=(16, 0, 16, 14))
        footer.grid(row=3, column=0, sticky="ew")
        footer.columnconfigure(0, weight=1)

        self.status_var = tk.StringVar(value="Ready. Enter an API key, choose a microphone, then press Start.")
        status = ttk.Label(footer, textvariable=self.status_var)
        status.grid(row=0, column=0, sticky="w")

    def _start(self) -> None:
        api_key = self.api_key_var.get().strip()
        if not api_key:
            messagebox.showerror("Missing API key", "Please enter DEEPSEEK_API_KEY before starting.")
            return

        input_device = self._selected_input_device()
        self.worker = InterpreterWorker(self.ui_queue, self.config_data, api_key, input_device)
        self.worker.start()
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")

    def _stop(self) -> None:
        if self.worker:
            self.worker.stop()
            self.worker = None
        self.status_var.set("Stopped.")
        self.start_button.configure(state="normal")
        self.stop_button.configure(state="disabled")

    def _poll_ui_queue(self) -> None:
        while True:
            try:
                kind, value = self.ui_queue.get_nowait()
            except queue.Empty:
                break

            if kind == "status":
                self.status_var.set(value)
            elif kind == "original":
                self._append_text(self.original_text, value)
            elif kind == "translation":
                self._append_text(self.translation_text, value)
            elif kind == "level":
                self.mic_level_var.set(int(value))
            elif kind == "error":
                self._stop()
                messagebox.showerror("Runtime error", sanitize_error(value))

        self.after(100, self._poll_ui_queue)

    @staticmethod
    def _load_input_devices() -> list[tuple[int, str]]:
        devices: list[tuple[int, str]] = []
        try:
            default_input = sd.default.device[0]
            for index, device in enumerate(sd.query_devices()):
                if int(device.get("max_input_channels", 0)) > 0:
                    name = str(device.get("name", f"Input device {index}"))
                    prefix = "Default - " if index == default_input else ""
                    devices.append((index, f"{prefix}{name}"))
        except Exception:
            return []
        return devices

    def _selected_input_device(self) -> int | None:
        selected = self.device_combo.current()
        if selected < 0 or selected >= len(self.input_devices):
            return None
        return self.input_devices[selected][0]

    @staticmethod
    def _append_text(widget: scrolledtext.ScrolledText, text: str) -> None:
        widget.insert(tk.END, text + "\n\n")
        widget.see(tk.END)

    def _on_close(self) -> None:
        self._stop()
        self.destroy()


def sanitize_error(message: str) -> str:
    """Hide API keys before showing exceptions in the GUI."""

    return API_KEY_PATTERN.sub("sk-***", message)


if __name__ == "__main__":
    app = InterpreterApp()
    app.mainloop()

"""
Basic OpenAI AI simultaneous interpreter.

Features:
- Record microphone audio continuously.
- Detect short Chinese utterances with simple voice activity detection.
- Transcribe with OpenAI Whisper.
- Translate Chinese to English with OpenAI Responses API.
- Speak the translated English with OpenAI TTS.
- Show source and translation in a small Tkinter GUI.
"""

from __future__ import annotations

import os
import queue
import tempfile
import threading
import time
import tkinter as tk
from dataclasses import dataclass
from tkinter import messagebox, scrolledtext, ttk

import numpy as np
import sounddevice as sd
import soundfile as sf
from openai import OpenAI


SAMPLE_RATE = 16_000
CHANNELS = 1
BLOCK_SIZE = 1024


@dataclass
class AppConfig:
    transcription_model: str = os.getenv("TRANSCRIBE_MODEL", "whisper-1")
    translation_model: str = os.getenv("TRANSLATE_MODEL", "gpt-5.4-mini")
    tts_model: str = os.getenv("TTS_MODEL", "gpt-4o-mini-tts")
    tts_voice: str = os.getenv("TTS_VOICE", "alloy")
    silence_threshold: float = float(os.getenv("SILENCE_THRESHOLD", "0.012"))
    min_speech_seconds: float = float(os.getenv("MIN_SPEECH_SECONDS", "0.8"))
    end_silence_seconds: float = float(os.getenv("END_SILENCE_SECONDS", "0.9"))
    max_utterance_seconds: float = float(os.getenv("MAX_UTTERANCE_SECONDS", "8.0"))


class InterpreterWorker:
    def __init__(self, ui_queue: queue.Queue[tuple[str, str]], config: AppConfig) -> None:
        self.ui_queue = ui_queue
        self.config = config
        self.client = OpenAI()
        self.audio_queue: queue.Queue[np.ndarray] = queue.Queue()
        self.stop_event = threading.Event()
        self.worker_thread: threading.Thread | None = None
        self.stream: sd.InputStream | None = None
        self.play_lock = threading.Lock()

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
        self.audio_queue.put(np.asarray(indata[:, 0], dtype=np.float32).copy())

    def _run(self) -> None:
        try:
            self.ui_queue.put(("status", "Opening microphone..."))
            self.stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=CHANNELS,
                blocksize=BLOCK_SIZE,
                dtype="float32",
                callback=self._audio_callback,
            )
            with self.stream:
                self.ui_queue.put(("status", "Listening. Speak Chinese into the microphone."))
                self._process_microphone_audio()
        except Exception as exc:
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
                speech_frames = []
                speech_started_at = None
                silent_seconds = 0.0
                self._handle_utterance(audio)

    def _handle_utterance(self, audio: np.ndarray) -> None:
        self.ui_queue.put(("status", "Transcribing with Whisper..."))
        original = self._transcribe(audio).strip()
        if not original:
            self.ui_queue.put(("status", "No speech text detected. Listening..."))
            return

        self.ui_queue.put(("original", original))
        self.ui_queue.put(("status", "Translating to English..."))
        translation = self._translate(original)
        self.ui_queue.put(("translation", translation))

        self.ui_queue.put(("status", "Speaking translation..."))
        self._speak(translation)
        self.ui_queue.put(("status", "Listening."))

    def _transcribe(self, audio: np.ndarray) -> str:
        path = self._write_temp_wav(audio)
        try:
            with open(path, "rb") as audio_file:
                result = self.client.audio.transcriptions.create(
                    model=self.config.transcription_model,
                    file=audio_file,
                    language="zh",
                    response_format="text",
                )
            return str(result)
        finally:
            self._delete_file(path)

    def _translate(self, text: str) -> str:
        response = self.client.responses.create(
            model=self.config.translation_model,
            instructions=(
                "Translate Chinese speech transcripts into natural spoken English. "
                "Return only the English translation. Do not explain."
            ),
            input=text,
        )
        return response.output_text.strip()

    def _speak(self, text: str) -> None:
        with self.play_lock:
            path = tempfile.NamedTemporaryFile(delete=False, suffix=".wav").name
            try:
                with self.client.audio.speech.with_streaming_response.create(
                    model=self.config.tts_model,
                    voice=self.config.tts_voice,
                    input=text[:4096],
                    response_format="wav",
                ) as response:
                    response.stream_to_file(path)
                data, rate = sf.read(path, dtype="float32")
                sd.play(data, rate)
                sd.wait()
            finally:
                self._delete_file(path)

    @staticmethod
    def _write_temp_wav(audio: np.ndarray) -> str:
        path = tempfile.NamedTemporaryFile(delete=False, suffix=".wav").name
        sf.write(path, np.clip(audio, -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16")
        return path

    @staticmethod
    def _delete_file(path: str) -> None:
        try:
            os.remove(path)
        except OSError:
            pass


class InterpreterApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("AI Simultaneous Interpreter")
        self.geometry("860x620")
        self.minsize(720, 520)
        self.ui_queue: queue.Queue[tuple[str, str]] = queue.Queue()
        self.config_data = AppConfig()
        self.worker: InterpreterWorker | None = None

        self._build_ui()
        self._poll_ui_queue()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        header = ttk.Frame(self, padding=(16, 14, 16, 8))
        header.grid(row=0, column=0, sticky="ew")
        header.columnconfigure(0, weight=1)
        ttk.Label(header, text="AI Chinese -> English Interpreter", font=("Segoe UI", 16, "bold")).grid(
            row=0, column=0, sticky="w"
        )

        controls = ttk.Frame(header)
        controls.grid(row=0, column=1, sticky="e")
        self.start_button = ttk.Button(controls, text="Start", command=self._start)
        self.start_button.grid(row=0, column=0, padx=(0, 8))
        self.stop_button = ttk.Button(controls, text="Stop", command=self._stop, state="disabled")
        self.stop_button.grid(row=0, column=1)

        body = ttk.Frame(self, padding=(16, 8, 16, 12))
        body.grid(row=1, column=0, sticky="nsew")
        body.columnconfigure(0, weight=1)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(1, weight=1)
        ttk.Label(body, text="Original Chinese", font=("Segoe UI", 11, "bold")).grid(row=0, column=0, sticky="w")
        ttk.Label(body, text="English Translation", font=("Segoe UI", 11, "bold")).grid(row=0, column=1, sticky="w")
        self.original_text = scrolledtext.ScrolledText(body, wrap=tk.WORD, height=18, font=("Microsoft YaHei UI", 11))
        self.original_text.grid(row=1, column=0, sticky="nsew", padx=(0, 8), pady=(6, 0))
        self.translation_text = scrolledtext.ScrolledText(body, wrap=tk.WORD, height=18, font=("Segoe UI", 11))
        self.translation_text.grid(row=1, column=1, sticky="nsew", padx=(8, 0), pady=(6, 0))

        footer = ttk.Frame(self, padding=(16, 0, 16, 14))
        footer.grid(row=2, column=0, sticky="ew")
        self.status_var = tk.StringVar(value="Ready. Set OPENAI_API_KEY, then press Start.")
        ttk.Label(footer, textvariable=self.status_var).grid(row=0, column=0, sticky="w")

    def _start(self) -> None:
        if not os.getenv("OPENAI_API_KEY"):
            messagebox.showerror("Missing API key", "Please set OPENAI_API_KEY before starting.")
            return
        self.worker = InterpreterWorker(self.ui_queue, self.config_data)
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
            elif kind == "error":
                self._stop()
                messagebox.showerror("Runtime error", value)
        self.after(100, self._poll_ui_queue)

    @staticmethod
    def _append_text(widget: scrolledtext.ScrolledText, text: str) -> None:
        widget.insert(tk.END, text + "\n\n")
        widget.see(tk.END)

    def _on_close(self) -> None:
        self._stop()
        self.destroy()


if __name__ == "__main__":
    InterpreterApp().mainloop()

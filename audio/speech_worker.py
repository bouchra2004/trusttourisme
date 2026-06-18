"""Thread de reconnaissance vocale Whisper pour sous-titrage en temps réel."""

from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from audio.microphone import MicrophoneCapture
from audio.whisper_loader import (
    check_whisper_available,
    get_whisper_install_command,
    load_whisper_model,
    should_use_fp16,
)
from config import settings
from translation.translator import TranslationService


@dataclass
class SubtitleSnapshot:
    """Instantané thread-safe des sous-titres affichés à l'écran."""

    original_text: str = ""
    translated_text: str = ""
    source_language: str = ""
    target_language: str = ""
    is_speaking: bool = False
    status_message: str = ""
    last_update: float = field(default_factory=time.time)


class SubtitleState:
    """État partagé entre le thread Whisper et la boucle vidéo principale."""

    def __init__(self):
        self._lock = threading.Lock()
        self._snapshot = SubtitleSnapshot()

    def update(
        self,
        original_text: str,
        translated_text: str,
        source_language: str,
        target_language: str,
        is_speaking: bool,
    ):
        with self._lock:
            self._snapshot = SubtitleSnapshot(
                original_text=original_text,
                translated_text=translated_text,
                source_language=source_language,
                target_language=target_language,
                is_speaking=is_speaking,
                status_message="",
                last_update=time.time(),
            )

    def set_status(self, message: str):
        with self._lock:
            self._snapshot.status_message = message
            self._snapshot.last_update = time.time()

    def get(self) -> SubtitleSnapshot:
        with self._lock:
            snapshot = SubtitleSnapshot(
                original_text=self._snapshot.original_text,
                translated_text=self._snapshot.translated_text,
                source_language=self._snapshot.source_language,
                target_language=self._snapshot.target_language,
                is_speaking=self._snapshot.is_speaking,
                status_message=self._snapshot.status_message,
                last_update=self._snapshot.last_update,
            )

        # Efface les sous-titres après une période d'inactivité
        if (
            not snapshot.is_speaking
            and snapshot.original_text
            and (time.time() - snapshot.last_update) > settings.SUBTITLE_FADE_SECONDS
        ):
            return SubtitleSnapshot(status_message=snapshot.status_message)

        return snapshot


class SpeechRecognitionWorker:
    """
    Worker exécuté dans un thread séparé.

    Pipeline :
    1. Capture des segments audio
    2. Transcription Whisper (détection automatique de langue)
    3. Traduction EN ↔ AR
    4. Mise à jour continue des sous-titres pendant la parole
    """

    def __init__(self, microphone: MicrophoneCapture, subtitle_state: SubtitleState):
        self._microphone = microphone
        self._subtitle_state = subtitle_state
        self._translator = TranslationService()
        self._whisper_model = None
        self._use_fp16 = False
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._whisper_status = check_whisper_available()

    @property
    def whisper_available(self) -> bool:
        """Indique si Whisper est installé et utilisable."""
        return self._whisper_status.available

    @property
    def whisper_error(self) -> str:
        """Message d'erreur si Whisper est indisponible."""
        return self._whisper_status.error_message

    def _load_whisper(self):
        """Charge le modèle Whisper (lazy loading pour accélérer le démarrage vidéo)."""
        if self._whisper_model is not None:
            return

        if not self._whisper_status.available:
            raise RuntimeError(self._whisper_status.error_message)

        print(f"Chargement du modèle Whisper '{settings.WHISPER_MODEL}'...")
        self._whisper_model = load_whisper_model(settings.WHISPER_MODEL)
        self._use_fp16 = should_use_fp16()
        print(f"Modèle Whisper prêt (fp16={'activé' if self._use_fp16 else 'désactivé'}).")

    def _transcribe(self, audio: np.ndarray) -> tuple[str, str]:
        """
        Transcrit l'audio et retourne (texte, code_langue).

        Whisper attend de l'audio float32 normalisé à 16 kHz.
        Compatible avec openai-whisper (dernière API stable).
        """
        audio = np.asarray(audio, dtype=np.float32).flatten()
        if audio.size == 0:
            return "", ""

        # Normalisation légère pour améliorer la reconnaissance
        peak = np.max(np.abs(audio))
        if peak > 0:
            audio = audio / peak

        result = self._whisper_model.transcribe(
            audio,
            fp16=self._use_fp16,
            language=None,  # Détection automatique EN / AR
            task="transcribe",
            verbose=False,
        )

        text = result.get("text", "").strip()
        language = result.get("language", "").lower()
        return text, language

    def _process_loop(self):
        """Boucle principale du thread de reconnaissance vocale."""
        try:
            self._load_whisper()
        except Exception as error:
            install_cmd = get_whisper_install_command()
            message = (
                f"Erreur Whisper : {error}\n"
                f"Python : {sys.executable}\n"
                f"Installation : {install_cmd}"
            )
            print(message)
            self._subtitle_state.set_status(message)
            return

        rolling_buffer = np.array([], dtype=np.float32)
        buffer_limit = int(settings.SAMPLE_RATE * settings.AUDIO_CHUNK_SECONDS * 2)

        while self._running:
            chunk = self._microphone.read_chunk(settings.AUDIO_CHUNK_SECONDS)

            if chunk is None:
                time.sleep(0.05)
                continue

            is_speaking = self._microphone.has_speech(chunk)

            if is_speaking:
                rolling_buffer = np.concatenate([rolling_buffer, chunk])
                rolling_buffer = rolling_buffer[-buffer_limit:]

                try:
                    text, language = self._transcribe(rolling_buffer)
                except Exception as error:
                    print(f"Erreur transcription Whisper : {error}")
                    time.sleep(0.2)
                    continue

                if text and language in settings.SUPPORTED_LANGUAGES:
                    translated, target_lang = self._translator.translate(text, language)
                    self._subtitle_state.update(
                        original_text=text,
                        translated_text=translated,
                        source_language=language,
                        target_language=target_lang,
                        is_speaking=True,
                    )
                elif text:
                    self._subtitle_state.update(
                        original_text=text,
                        translated_text="(Langue non supportée pour la traduction)",
                        source_language=language or "?",
                        target_language="?",
                        is_speaking=True,
                    )
            else:
                snapshot = self._subtitle_state.get()
                if snapshot.is_speaking:
                    self._subtitle_state.update(
                        original_text=snapshot.original_text,
                        translated_text=snapshot.translated_text,
                        source_language=snapshot.source_language,
                        target_language=snapshot.target_language,
                        is_speaking=False,
                    )
                rolling_buffer = np.array([], dtype=np.float32)

            time.sleep(0.05)

    def start(self) -> bool:
        """
        Démarre le thread de reconnaissance vocale.

        Returns:
            True si le thread a démarré, False si Whisper est absent.
        """
        if not self._whisper_status.available:
            print(f"[Whisper] {self._whisper_status.error_message}")
            self._subtitle_state.set_status(self._whisper_status.error_message)
            return False

        if self._thread and self._thread.is_alive():
            return True

        self._running = True
        self._thread = threading.Thread(
            target=self._process_loop,
            name="SpeechRecognitionWorker",
            daemon=True,
        )
        self._thread.start()
        print("Thread de reconnaissance vocale démarré.")
        return True

    def stop(self):
        """Arrête le thread de reconnaissance vocale."""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        print("Thread de reconnaissance vocale arrêté.")

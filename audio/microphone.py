"""Capture audio du microphone avec gestion d'erreurs."""

from __future__ import annotations

import queue
import threading
from dataclasses import dataclass
from typing import Optional

import numpy as np

from config import settings


@dataclass
class MicrophoneStatus:
    """État de disponibilité du microphone."""

    available: bool
    error_message: str = ""


class MicrophoneCapture:
    """
    Capture continue l'audio du microphone dans une file thread-safe.

    Utilise sounddevice pour l'enregistrement non bloquant.
    """

    def __init__(self):
        self._audio_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=32)
        self._stream = None
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self.status = MicrophoneStatus(available=False)

    def _audio_callback(self, indata, frames, time_info, status):
        """Callback appelé par sounddevice à chaque bloc audio."""
        if status:
            print(f"Avertissement audio : {status}")

        audio_chunk = indata.copy().reshape(-1)
        try:
            self._audio_queue.put_nowait(audio_chunk)
        except queue.Full:
            # Ignore les blocs les plus anciens si la file est saturée
            try:
                self._audio_queue.get_nowait()
            except queue.Empty:
                pass
            self._audio_queue.put_nowait(audio_chunk)

    def start(self) -> MicrophoneStatus:
        """
        Démarre la capture microphone.

        Returns:
            MicrophoneStatus indiquant si le micro est opérationnel.
        """
        try:
            import sounddevice as sd

            sd.check_input_settings(
                samplerate=settings.SAMPLE_RATE,
                channels=settings.CHANNELS,
            )

            self._stream = sd.InputStream(
                samplerate=settings.SAMPLE_RATE,
                channels=settings.CHANNELS,
                dtype="float32",
                callback=self._audio_callback,
            )
            self._stream.start()
            self._running = True
            self.status = MicrophoneStatus(available=True)
            print("Microphone initialisé avec succès.")
            return self.status

        except ImportError:
            message = "Le module 'sounddevice' n'est pas installé."
            print(f"Erreur microphone : {message}")
            self.status = MicrophoneStatus(available=False, error_message=message)
            return self.status

        except Exception as error:
            message = (
                "Microphone non disponible. Vérifiez qu'un périphérique d'entrée "
                f"audio est connecté et autorisé. Détail : {error}"
            )
            print(f"Erreur microphone : {message}")
            self.status = MicrophoneStatus(available=False, error_message=message)
            return self.status

    def read_chunk(self, duration_seconds: float) -> Optional[np.ndarray]:
        """
        Lit et concatène des blocs audio jusqu'à atteindre la durée demandée.

        Args:
            duration_seconds: Durée souhaitée en secondes.

        Returns:
            Tableau numpy mono float32, ou None si pas assez de données.
        """
        target_samples = int(settings.SAMPLE_RATE * duration_seconds)
        collected: list[np.ndarray] = []
        total_samples = 0

        while total_samples < target_samples:
            try:
                block = self._audio_queue.get(timeout=0.5)
            except queue.Empty:
                break

            collected.append(block)
            total_samples += block.shape[0]

        if not collected:
            return None

        audio = np.concatenate(collected)
        return audio[:target_samples]

    @staticmethod
    def has_speech(audio: np.ndarray) -> bool:
        """Détecte la présence de parole via l'énergie RMS du signal."""
        if audio is None or audio.size == 0:
            return False

        rms = float(np.sqrt(np.mean(np.square(audio))))
        return rms >= settings.SPEECH_ENERGY_THRESHOLD

    def stop(self):
        """Arrête proprement la capture audio."""
        self._running = False

        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

        print("Capture microphone arrêtée.")

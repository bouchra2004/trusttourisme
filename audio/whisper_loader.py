"""
Vérification et chargement d'OpenAI Whisper.

Package PyPI  : openai-whisper
Import Python : import whisper
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any, Optional

# Nom du package pip (≠ nom du module importé)
WHISPER_PIP_PACKAGE = "openai-whisper"
WHISPER_IMPORT_MODULE = "whisper"


def get_whisper_install_command() -> str:
    """
    Commande pip exacte pour l'interpréteur Python qui exécute ce projet.
    Important sous Windows : utiliser le même python.exe que pour lancer l'app.
    """
    return f'"{sys.executable}" -m pip install {WHISPER_PIP_PACKAGE} torch'


# Conservé pour compatibilité avec les imports existants
WHISPER_INSTALL_COMMAND = get_whisper_install_command()


@dataclass
class WhisperStatus:
    """Résultat de la vérification de disponibilité de Whisper."""

    available: bool
    error_message: str = ""
    install_command: str = WHISPER_INSTALL_COMMAND


def check_whisper_available() -> WhisperStatus:
    """
    Vérifie que le module 'whisper' (package openai-whisper) est installé
    et compatible avec l'API attendue par TourismTrust AI.
    """
    try:
        import whisper  # noqa: F401 — fourni par le package openai-whisper
    except ImportError as error:
        install_cmd = get_whisper_install_command()
        return WhisperStatus(
            available=False,
            error_message=(
                f"Whisper n'est pas installé ({error}). "
                f"Python utilisé : {sys.executable}\n"
                f"Commande : {install_cmd}"
            ),
            install_command=install_cmd,
        )

    import whisper

    if not hasattr(whisper, "load_model"):
        return WhisperStatus(
            available=False,
            error_message=(
                "Version de Whisper incompatible (fonction load_model introuvable). "
                f"Réinstallez avec : pip install -U {WHISPER_PIP_PACKAGE}"
            ),
        )

    if not callable(getattr(whisper, "load_model", None)):
        return WhisperStatus(
            available=False,
            error_message="Whisper est installé mais load_model n'est pas callable.",
        )

    return WhisperStatus(available=True)


def check_ffmpeg_available() -> bool:
    """
    Vérifie si FFmpeg est accessible dans le PATH.

    Note : TourismTrust AI passe des tableaux numpy à Whisper (pas de fichiers audio),
    donc FFmpeg n'est PAS obligatoire pour le sous-titrage micro en temps réel.
    Il reste recommandé si vous transcrivez des fichiers .mp3/.wav plus tard.
    """
    import shutil

    return shutil.which("ffmpeg") is not None


def load_whisper_model(model_name: str) -> Any:
    """
    Charge un modèle Whisper (API stable openai-whisper).

    Args:
        model_name: Nom du modèle (tiny, base, small, medium, large, …).

    Returns:
        Instance du modèle Whisper prête pour .transcribe().
    """
    import whisper

    return whisper.load_model(model_name)


def get_whisper_device() -> str:
    """Retourne 'cuda' si un GPU NVIDIA est disponible, sinon 'cpu'."""
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass

    return "cpu"


def should_use_fp16(device: Optional[str] = None) -> bool:
    """
    fp16 accélère Whisper sur GPU CUDA.
    Sur CPU Windows, fp16 doit rester False (comportement stable).
    """
    resolved_device = device or get_whisper_device()
    return resolved_device == "cuda"

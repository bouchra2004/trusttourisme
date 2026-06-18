"""
TourismTrust AI — Point d'entrée principal.

Fonctionnalités :
- Détection et floutage des visages (MediaPipe + OpenCV)
- Sous-titrage traduit en temps réel EN ↔ AR (Whisper + deep-translator)
- Affichage vidéo non bloquant avec reconnaissance vocale en thread séparé

Contrôles :
- Touche 'q' : quitter l'application
"""

import sys

import cv2

from audio.microphone import MicrophoneCapture
from audio.speech_worker import SpeechRecognitionWorker, SubtitleState
from audio.whisper_loader import (
    check_ffmpeg_available,
    check_whisper_available,
    get_whisper_install_command,
)
from config import settings
from core.face_blur import FaceBlurProcessor
from core.subtitle_renderer import SubtitleRenderer


def _check_subtitle_dependencies(subtitle_state: SubtitleState) -> bool:
    """
    Vérifie au démarrage que Whisper (openai-whisper) est installé.

    Returns:
        True si les sous-titres peuvent être activés, False sinon.
    """
    whisper_status = check_whisper_available()

    if whisper_status.available:
        print("[Whisper] Module détecté (package openai-whisper → import whisper).")
        print(f"[Whisper] Python : {sys.executable}")
        if not check_ffmpeg_available():
            print(
                "[Whisper] FFmpeg absent du PATH — OK pour le micro en temps réel "
                "(audio numpy). Installez FFmpeg seulement pour transcrire des fichiers."
            )
        return True

    install_cmd = get_whisper_install_command()
    print("=" * 60)
    print("[Whisper] MODULE NON INSTALLÉ")
    print(f"[Whisper] Python utilisé : {sys.executable}")
    print(whisper_status.error_message)
    print(f"Commande exacte : {install_cmd}")
    print("La vidéo et le floutage des visages continueront sans sous-titrage.")
    print("=" * 60)
    subtitle_state.set_status(whisper_status.error_message)
    return False


def run_video_pipeline(enable_subtitles: bool = True) -> int:
    """
    Lance la boucle principale vidéo avec protection des visages et sous-titres.

    Returns:
        Code de sortie (0 = succès, 1 = erreur caméra).
    """
    face_processor = FaceBlurProcessor()
    subtitle_renderer = SubtitleRenderer()
    subtitle_state = SubtitleState()

    microphone = MicrophoneCapture()
    speech_worker = None

    if enable_subtitles:
        whisper_ready = _check_subtitle_dependencies(subtitle_state)

        if whisper_ready:
            mic_status = microphone.start()
            if mic_status.available:
                speech_worker = SpeechRecognitionWorker(microphone, subtitle_state)
                if not speech_worker.start():
                    enable_subtitles = False
            else:
                subtitle_state.set_status(
                    mic_status.error_message or "Microphone indisponible"
                )
        else:
            enable_subtitles = False

    cap = cv2.VideoCapture(settings.VIDEO_CAPTURE_INDEX)
    if not cap.isOpened():
        print("Erreur : impossible d'ouvrir la webcam.")
        _cleanup(cap, face_processor, microphone, speech_worker)
        return 1

    print("TourismTrust AI démarré. Appuyez sur 'q' pour quitter.")

    try:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                print("Erreur : impossible de lire la frame webcam.")
                break

            if settings.MIRROR_FRAME:
                frame = cv2.flip(frame, 1)

            # --- Protection de la vie privée (logique originale conservée) ---
            frame = face_processor.process_frame(frame)

            # --- Sous-titres bilingues ---
            if enable_subtitles or subtitle_state.get().status_message:
                snapshot = subtitle_state.get()
                frame = subtitle_renderer.render(
                    frame=frame,
                    original_text=snapshot.original_text,
                    translated_text=snapshot.translated_text,
                    source_language=snapshot.source_language,
                    target_language=snapshot.target_language,
                    status_message=snapshot.status_message or None,
                )

            cv2.imshow(settings.WINDOW_TITLE, frame)

            if cv2.waitKey(5) & 0xFF == ord("q"):
                break

    except KeyboardInterrupt:
        print("\nArrêt demandé par l'utilisateur.")

    finally:
        _cleanup(cap, face_processor, microphone, speech_worker)

    return 0


def _cleanup(cap, face_processor, microphone, speech_worker):
    """Libère toutes les ressources proprement."""
    if speech_worker is not None:
        speech_worker.stop()

    microphone.stop()
    face_processor.close()

    cap.release()
    cv2.destroyAllWindows()
    print("Ressources libérées. Au revoir.")


if __name__ == "__main__":
    sys.exit(run_video_pipeline(enable_subtitles=True))

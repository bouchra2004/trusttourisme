"""
Configuration centralisée pour TourismTrust AI.
Modifiez ces valeurs selon vos besoins matériels et de performance.
"""

# --- Vidéo ---
VIDEO_CAPTURE_INDEX = 0
WINDOW_TITLE = "TourismTrust AI - Protection & Sous-titrage"
MIRROR_FRAME = True

# --- Détection de visages (MediaPipe) ---
FACE_MODEL_SELECTION = 0
FACE_MIN_DETECTION_CONFIDENCE = 0.5
FACE_BLUR_KERNEL = (99, 99)
FACE_BLUR_SIGMA = 30
DRAW_FACE_RECTANGLE = True

# --- Audio / Whisper ---
SAMPLE_RATE = 16000
CHANNELS = 1
# Durée d'un segment audio analysé par Whisper (secondes)
AUDIO_CHUNK_SECONDS = 2.0
# Seuil d'énergie RMS pour détecter la parole (évite le traitement du silence)
SPEECH_ENERGY_THRESHOLD = 0.008
# Modèle Whisper : tiny, base, small, medium, large (plus lent = plus précis)
WHISPER_MODEL = "base"
# Langues supportées pour la traduction bidirectionnelle
SUPPORTED_LANGUAGES = ("en", "ar")

# --- Sous-titres ---
SUBTITLE_FADE_SECONDS = 5.0
SUBTITLE_FONT_SIZE = 22
SUBTITLE_PADDING = 12
SUBTITLE_MAX_CHARS_PER_LINE = 60

# --- Polices (Windows) — utilisées par Pillow pour l'arabe et le latin ---
FONT_CANDIDATES = [
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/tradbdo.ttf",
    "C:/Windows/Fonts/tahoma.ttf",
]

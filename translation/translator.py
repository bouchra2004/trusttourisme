"""Traduction bidirectionnelle anglais ↔ arabe via deep-translator."""

from __future__ import annotations

from deep_translator import GoogleTranslator

from config import settings


class TranslationService:
    """Encapsule la logique de traduction EN ↔ AR."""

    LANGUAGE_LABELS = {
        "en": "English",
        "ar": "Arabic",
    }

    def __init__(self):
        self._translators = {
            ("en", "ar"): GoogleTranslator(source="en", target="ar"),
            ("ar", "en"): GoogleTranslator(source="ar", target="en"),
        }

    @staticmethod
    def _resolve_target(source_language: str) -> str:
        """Détermine la langue cible à partir de la langue source détectée."""
        normalized = source_language.lower().strip()

        if normalized == "en":
            return "ar"
        if normalized == "ar":
            return "en"

        return ""

    def translate(self, text: str, source_language: str) -> tuple[str, str]:
        """
        Traduit le texte vers la langue opposée (EN → AR ou AR → EN).

        Args:
            text: Texte source transcrit par Whisper.
            source_language: Code langue détecté ('en' ou 'ar').

        Returns:
            Tuple (texte_traduit, code_langue_cible).
        """
        if not text.strip():
            return "", ""

        target_language = self._resolve_target(source_language)
        if not target_language:
            return "", ""

        if target_language not in settings.SUPPORTED_LANGUAGES:
            return "", ""

        translator = self._translators.get((source_language, target_language))
        if translator is None:
            return "", target_language

        try:
            translated = translator.translate(text)
            return translated, target_language
        except Exception as error:
            print(f"Erreur de traduction : {error}")
            return f"[Erreur traduction] {text}", target_language

"""Rendu des sous-titres bilingues sur les frames OpenCV via Pillow."""

from __future__ import annotations

import os
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config import settings

try:
    import arabic_reshaper
    from bidi.algorithm import get_display

    _HAS_BIDI = True
except ImportError:
    _HAS_BIDI = False


class SubtitleRenderer:
    """Dessine le texte original et traduit en bas de la frame vidéo."""

    def __init__(self):
        self._font = self._load_font()
        self._font_size = settings.SUBTITLE_FONT_SIZE

    @staticmethod
    def _load_font() -> ImageFont.FreeTypeFont:
        """Charge une police TrueType compatible arabe/latin."""
        for font_path in settings.FONT_CANDIDATES:
            if os.path.isfile(font_path):
                try:
                    return ImageFont.truetype(font_path, settings.SUBTITLE_FONT_SIZE)
                except OSError:
                    continue

        print("Avertissement : police système introuvable, utilisation de la police par défaut.")
        return ImageFont.load_default()

    @staticmethod
    def _prepare_text(text: str, language: str) -> str:
        """Prépare le texte arabe pour un affichage RTL correct."""
        if not text:
            return ""

        if language == "ar" and _HAS_BIDI:
            reshaped = arabic_reshaper.reshape(text)
            return get_display(reshaped)

        return text

    @staticmethod
    def _wrap_text(text: str, max_chars: int) -> List[str]:
        """Découpe le texte en lignes pour éviter le débordement."""
        if not text:
            return []

        words = text.split()
        lines: List[str] = []
        current_line = ""

        for word in words:
            candidate = f"{current_line} {word}".strip()
            if len(candidate) <= max_chars:
                current_line = candidate
            else:
                if current_line:
                    lines.append(current_line)
                current_line = word

        if current_line:
            lines.append(current_line)

        return lines

    def _measure_block(
        self,
        draw: ImageDraw.ImageDraw,
        lines: List[str],
    ) -> Tuple[int, int]:
        """Calcule la largeur et la hauteur d'un bloc de texte."""
        if not lines:
            return 0, 0

        max_width = 0
        total_height = 0
        line_spacing = 4

        for line in lines:
            bbox = draw.textbbox((0, 0), line, font=self._font)
            line_width = bbox[2] - bbox[0]
            line_height = bbox[3] - bbox[1]
            max_width = max(max_width, line_width)
            total_height += line_height + line_spacing

        return max_width, max(total_height - line_spacing, 0)

    def render(
        self,
        frame: np.ndarray,
        original_text: str,
        translated_text: str,
        source_language: str,
        target_language: str,
        status_message: Optional[str] = None,
    ) -> np.ndarray:
        """
        Superpose les sous-titres sur la frame.

        Affiche :
        - Ligne du haut : texte original (langue source)
        - Ligne du bas : texte traduit (langue cible)
        """
        display_original = self._prepare_text(original_text.strip(), source_language)
        display_translated = self._prepare_text(translated_text.strip(), target_language)

        if not display_original and not display_translated and not status_message:
            return frame

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_frame)
        draw = ImageDraw.Draw(pil_image, "RGBA")

        original_lines = self._wrap_text(display_original, settings.SUBTITLE_MAX_CHARS_PER_LINE)
        translated_lines = self._wrap_text(display_translated, settings.SUBTITLE_MAX_CHARS_PER_LINE)

        if status_message and not original_lines and not translated_lines:
            original_lines = [status_message]

        _, original_height = self._measure_block(draw, original_lines)
        _, translated_height = self._measure_block(draw, translated_lines)

        padding = settings.SUBTITLE_PADDING
        block_height = original_height + translated_height + padding * 3
        if original_lines and translated_lines:
            block_height += padding

        frame_width, frame_height = pil_image.size
        overlay_top = frame_height - block_height - padding

        draw.rectangle(
            [(0, overlay_top), (frame_width, frame_height)],
            fill=(0, 0, 0, 170),
        )

        y_cursor = overlay_top + padding

        if original_lines:
            label = f"Original ({source_language.upper()})" if source_language else "Original"
            draw.text((padding, y_cursor), label, font=self._font, fill=(180, 180, 180, 255))
            y_cursor += self._font_size + 4

            for line in original_lines:
                draw.text((padding, y_cursor), line, font=self._font, fill=(255, 255, 255, 255))
                bbox = draw.textbbox((padding, y_cursor), line, font=self._font)
                y_cursor += (bbox[3] - bbox[1]) + 4

        if translated_lines:
            y_cursor += padding // 2
            label = f"Traduction ({target_language.upper()})" if target_language else "Traduction"
            draw.text((padding, y_cursor), label, font=self._font, fill=(120, 220, 255, 255))
            y_cursor += self._font_size + 4

            for line in translated_lines:
                draw.text((padding, y_cursor), line, font=self._font, fill=(120, 255, 180, 255))
                bbox = draw.textbbox((padding, y_cursor), line, font=self._font)
                y_cursor += (bbox[3] - bbox[1]) + 4

        result = cv2.cvtColor(np.array(pil_image.convert("RGB")), cv2.COLOR_RGB2BGR)
        return result

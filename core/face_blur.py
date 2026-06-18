"""Module de détection et floutage des visages via MediaPipe."""

import cv2
import numpy as np

from config import settings


class FaceBlurProcessor:
    """Encapsule la logique de détection et d'anonymisation des visages."""

    def __init__(self):
        self._face_detection = self._init_mediapipe()

    @staticmethod
    def _init_mediapipe():
        """Initialise MediaPipe avec repli en cas d'échec d'import."""
        try:
            import mediapipe as mp

            print("MediaPipe chargé avec succès.")
            return mp.solutions.face_detection.FaceDetection(
                model_selection=settings.FACE_MODEL_SELECTION,
                min_detection_confidence=settings.FACE_MIN_DETECTION_CONFIDENCE,
            )
        except Exception as first_error:
            print(f"Import MediaPipe standard échoué : {first_error}")
            from mediapipe.python.solutions import face_detection as mp_face

            return mp_face.FaceDetection(
                model_selection=settings.FACE_MODEL_SELECTION,
                min_detection_confidence=settings.FACE_MIN_DETECTION_CONFIDENCE,
            )

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Détecte les visages sur la frame et applique un flou gaussien fort.

        Args:
            frame: Image BGR OpenCV.

        Returns:
            Frame avec visages floutés.
        """
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._face_detection.process(rgb_frame)

        if not results.detections:
            return frame

        height, width, _ = frame.shape

        for detection in results.detections:
            bbox = detection.location_data.relative_bounding_box

            x = max(0, int(bbox.xmin * width))
            y = max(0, int(bbox.ymin * height))
            face_width = int(bbox.width * width)
            face_height = int(bbox.height * height)

            x_end = min(width, x + face_width)
            y_end = min(height, y + face_height)

            face_roi = frame[y:y_end, x:x_end]
            if face_roi.size == 0:
                continue

            blurred_face = cv2.GaussianBlur(
                face_roi,
                settings.FACE_BLUR_KERNEL,
                settings.FACE_BLUR_SIGMA,
            )
            frame[y:y_end, x:x_end] = blurred_face

            if settings.DRAW_FACE_RECTANGLE:
                cv2.rectangle(frame, (x, y), (x_end, y_end), (0, 255, 0), 2)

        return frame

    def close(self):
        """Libère les ressources MediaPipe."""
        self._face_detection.close()

"""MediaPipe Tasks HandLandmarker adapter (live camera path).

STATUS: import/guard logic is unit-tested; live detection was NOT verified in this build
(the .task model file is not bundled and was not available offline). Download
`hand_landmarker.task` from the official MediaPipe site and pass its path.
"""
from __future__ import annotations
import os
import numpy as np


class HandLandmarkExtractor:
    def __init__(self, model_path: str, max_hands: int = 1, min_conf: float = 0.5):
        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f"MediaPipe model not found at '{model_path}'. Download hand_landmarker.task "
                "from the official MediaPipe documentation and pass its path.")
        import mediapipe as mp
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision
        self._mp = mp
        opts = vision.HandLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.IMAGE, num_hands=max_hands,
            min_hand_detection_confidence=min_conf)
        self._det = vision.HandLandmarker.create_from_options(opts)

    def extract(self, frame_rgb: np.ndarray):
        """-> (21,3) normalised landmarks, handedness label, or (None, None)."""
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame_rgb))
        res = self._det.detect(img)
        if not res.hand_landmarks:
            return None, None
        lm = np.array([[p.x, p.y, p.z] for p in res.hand_landmarks[0]])
        side = res.handedness[0][0].category_name if res.handedness else None
        return lm, side

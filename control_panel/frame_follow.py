"""Camera-rate center follow between YOLO frames.

The detector acquires the balloon. After that, each camera frame shifts the
box by template match so the aim loop is not stuck at the detector rate.
A failed match returns None and leaves the last speed estimate alone.
"""
from __future__ import annotations

import math


def _center(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


class PatchFollower:
    def __init__(self, min_score=0.55):
        self.min_score = min_score
        self.patches = {}

    def clear(self):
        self.patches.clear()

    def drop_except(self, track_ids):
        for key in list(self.patches):
            if key not in track_ids:
                del self.patches[key]

    def seed(self, track_id, gray, box):
        import cv2

        height, width = gray.shape[:2]
        x1, y1, x2, y2 = (int(round(value)) for value in box)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        if x2 - x1 < 8 or y2 - y1 < 8:
            return False
        patch = gray[y1:y2, x1:x2]
        if patch.shape[0] > 80 or patch.shape[1] > 80:
            scale = 80 / max(patch.shape[:2])
            patch = cv2.resize(patch, (max(8, int(patch.shape[1] * scale)), max(8, int(patch.shape[0] * scale))))
        self.patches[track_id] = patch
        return True

    def follow(self, track_id, gray, box):
        """Return the box shifted to this frame, or None when the patch is lost."""
        import cv2

        patch = self.patches.get(track_id)
        if patch is None:
            return None
        height, width = gray.shape[:2]
        cx, cy = _center(box)
        ph, pw = patch.shape[:2]
        margin = max(pw, ph, 24)
        x1 = max(0, int(math.floor(cx - pw / 2 - margin)))
        y1 = max(0, int(math.floor(cy - ph / 2 - margin)))
        x2 = min(width, int(math.ceil(cx + pw / 2 + margin)))
        y2 = min(height, int(math.ceil(cy + ph / 2 + margin)))
        window = gray[y1:y2, x1:x2]
        if window.shape[0] < ph + 1 or window.shape[1] < pw + 1:
            return None
        score_map = cv2.matchTemplate(window, patch, cv2.TM_CCOEFF_NORMED)
        _, score, _, location = cv2.minMaxLoc(score_map)
        if score < self.min_score:
            return None
        found_x = x1 + location[0] + pw / 2
        found_y = y1 + location[1] + ph / 2
        box_w = box[2] - box[0]
        box_h = box[3] - box[1]
        return [found_x - box_w / 2, found_y - box_h / 2, found_x + box_w / 2, found_y + box_h / 2]

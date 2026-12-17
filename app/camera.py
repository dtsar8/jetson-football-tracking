"""Estimate camera shift between frames (pan, drone).

Without this, camera motion leaks into player distance and speed.
We take background points outside the boxes, track them with optical
flow (Lucas-Kanade) and compute the median shift. The accumulated shift
is subtracted from the foot coordinates, so distance is measured in
field coordinates rather than frame coordinates. Zoom is not handled.
"""
import cv2
import numpy as np

WORK_W = 320          # width of the downscaled frame used for optical flow
MAX_POINTS = 150
MIN_POINTS = 12       # below this many points, skip the shift estimate (assume 0)


class CameraMotion:
    def __init__(self) -> None:
        # Small frames (320px): OpenCV multithreading adds overhead here, cap at 2 threads.
        cv2.setNumThreads(2)
        self.prev_gray = None
        self.prev_pts = None
        self.scale = 1.0
        self.offset = (0.0, 0.0)   # accumulated image shift, px of the source frame
        self.last_shift = (0.0, 0.0)

    def _mask(self, shape, boxes) -> np.ndarray:
        mask = np.full(shape, 255, np.uint8)
        for x1, y1, x2, y2 in boxes:
            pad = 4
            mask[max(0, int(y1 * self.scale) - pad): int(y2 * self.scale) + pad,
                 max(0, int(x1 * self.scale) - pad): int(x2 * self.scale) + pad] = 0
        return mask

    def update(self, frame, boxes) -> tuple[float, float]:
        """Returns the accumulated image shift (dx, dy) after this frame."""
        h, w = frame.shape[:2]
        self.scale = WORK_W / float(w)
        gray = cv2.cvtColor(cv2.resize(frame, (WORK_W, max(1, int(h * self.scale)))), cv2.COLOR_BGR2GRAY)
        shift = (0.0, 0.0)
        if self.prev_gray is not None and self.prev_pts is not None and len(self.prev_pts) >= MIN_POINTS:
            nxt, status, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, self.prev_pts, None,
                                                      winSize=(21, 21), maxLevel=3)
            ok = status.reshape(-1) == 1
            if ok.sum() >= MIN_POINTS:
                d = (nxt[ok] - self.prev_pts[ok]).reshape(-1, 2)
                shift = (float(np.median(d[:, 0])) / self.scale, float(np.median(d[:, 1])) / self.scale)
        self.offset = (self.offset[0] + shift[0], self.offset[1] + shift[1])
        self.last_shift = shift
        self.prev_pts = cv2.goodFeaturesToTrack(gray, MAX_POINTS, 0.01, 8, mask=self._mask(gray.shape, boxes))
        self.prev_gray = gray
        return self.offset

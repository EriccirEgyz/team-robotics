"""Local palm boxes from the OpenCV Zoo MediaPipe palm model, using OpenCV DNN."""

import hashlib
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from .config import ROOT

# OpenCV Zoo model and Git LFS pointer (Apache-2.0), mirrored by OpenCV on Hugging Face.
NAME = "palm_detection_mediapipe_2023feb.onnx"
MODEL = ROOT / ".cache" / NAME
URLS = (
    f"https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/palm_detection_mediapipe/{NAME}",
    f"https://huggingface.co/opencv/palm_detection_mediapipe/resolve/main/{NAME}",
)
SIZE = 3905734
SHA256 = "78ff51c38496b7fc8b8ebdb6cc8c1abb02fa6c38427c6848254cdaba57fcce7c"


def _check(content: bytes):
    if len(content) != SIZE or hashlib.sha256(content).hexdigest() != SHA256:
        raise ValueError("Invalid palm model. Size or SHA-256 differs from OpenCV Zoo.")


def install_model(path: Path = MODEL):
    """Only the explicit hand-model command is allowed to download weights."""
    if path.is_file():
        _check(path.read_bytes())
        return path
    for url in URLS:
        try:
            with urllib.request.urlopen(url, timeout=20) as stream:
                content = stream.read(SIZE + 1)
            _check(content)
        except (OSError, ValueError):
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(content)
        return path
    raise ValueError(
        "Could not download and verify the OpenCV Zoo palm model. See docs/handover.md."
    )


def _anchors():
    # Two priors at each stride-8 location and six at each stride-16 location.
    return np.array(
        [
            ((x + 0.5) / grid, (y + 0.5) / grid)
            for grid, count in [(24, 2), (12, 6)]
            for y in range(grid)
            for x in range(grid)
            for _ in range(count)
        ],
        np.float32,
    )


class PalmDetector:
    def __init__(self, path: Path = MODEL):
        if not path.is_file():
            raise ValueError("Run python -m team hand-model once before using video or camera.")
        data = path.read_bytes()
        _check(data)
        self.net = cv2.dnn.readNetFromONNX(np.frombuffer(data, np.uint8))
        self.anchors = _anchors()

    def detect(self, rgb: np.ndarray) -> list[tuple[int, int, int, int]]:
        """Return pixel rectangles (x1,y1,x2,y2). The input tensor is NHWC RGB."""
        h, w = rgb.shape[:2]
        scale = 192 / max(h, w)
        sw, sh = round(w * scale), round(h * scale)
        left, top = (192 - sw) // 2, (192 - sh) // 2
        pixels = np.zeros((192, 192, 3), np.float32)
        pixels[top : top + sh, left : left + sw] = cv2.resize(rgb, (sw, sh)) / 255.0
        self.net.setInput(pixels[None])
        outputs = self.net.forward(self.net.getUnconnectedOutLayersNames())
        offsets, logits = sorted(outputs, key=lambda a: -a.shape[-1])
        scores = 1 / (1 + np.exp(-np.clip(logits[0, :, 0], -50, 50)))
        mask = scores >= 0.55
        if not mask.any():
            return []
        pred = offsets[0, mask, :4]
        centers = 192 * self.anchors[mask] + pred[:, :2] - (left, top)
        boxes = np.column_stack((centers - pred[:, 2:] * 0.5, pred[:, 2:])) / scale
        rects = np.rint(boxes).astype(int).tolist()
        keep = cv2.dnn.NMSBoxes(rects, scores[mask].tolist(), 0.55, 0.3)
        return [
            (x, y, x + cw, y + ch)
            for i in np.asarray(keep).reshape(-1)
            for x, y, cw, ch in [rects[i]]
        ]

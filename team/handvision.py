"""RGB-only station observations. The camera never supplies a robot motion permit."""

from dataclasses import dataclass
from math import dist, isfinite
from pathlib import Path
from time import monotonic

import cv2
import numpy as np

from .grounding import classify, gallery
from .handover import Reading
from .vision import Cube, Detector, Scene

# Work in a square crop, independently of the original camera resolution.
SIZE = 480
SIDE = SIZE // 4
PATCH = 180
TILE = Scene(0, (Cube(1, (PATCH // 2, PATCH // 2), (0, 0, PATCH, PATCH)),))


@dataclass(frozen=True)
class Square:
    center: tuple[int, int]
    side: int
    corners: np.ndarray


def _squares(rgb):
    """Find near-frontal quadrilaterals of the expected size, merging nested borders."""
    gray = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (5, 5), 0)
    smooth = cv2.GaussianBlur(rgb, (5, 5), 0)
    edges = cv2.Canny(smooth, 30, 90)
    masks = [
        cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)),
        cv2.morphologyEx(cv2.Canny(gray, 30, 90), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)),
        cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 6),
    ]
    # Solid coloured faces can share luminance with the background. Use colour
    # edges as well as channel thresholds to recover those untextured squares.
    for channel in (*cv2.split(smooth), cv2.cvtColor(smooth, cv2.COLOR_RGB2HSV)[:, :, 1]):
        mask = cv2.threshold(channel, 0, 255, cv2.THRESH_OTSU)[1]
        masks.append(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)))
    candidates = []
    for mask in masks:
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if not (0.65 * SIDE) ** 2 <= area <= (1.4 * SIDE) ** 2:
                continue
            poly = cv2.approxPolyDP(contour, 0.035 * cv2.arcLength(contour, True), True)
            if len(poly) != 4 or not cv2.isContourConvex(poly):
                rect = cv2.minAreaRect(contour)
                if area < 0.88 * rect[1][0] * rect[1][1]:
                    continue
                corners = cv2.boxPoints(rect)
            else:
                corners = poly[:, 0].astype(np.float32)
            center = tuple(map(int, np.rint(corners.mean(axis=0))))
            if dist(center, (SIZE // 2, SIZE // 2)) > 0.48 * SIDE:
                continue
            sides = np.roll(corners, -1, axis=0) - corners
            lengths = np.linalg.norm(sides, axis=1)
            if lengths.max() > 1.32 * lengths.min():
                continue
            unit = sides / lengths[:, None]
            if abs((unit * np.roll(unit, 1, axis=0)).sum(axis=1)).max() > 0.32:
                continue
            # Order corners clockwise, starting near the upper left.
            if cv2.contourArea(corners, oriented=True) < 0:
                corners = corners[::-1]
            corners = np.roll(corners, -int(corners.sum(axis=1).argmin()), axis=0)
            candidates.append(Square(center, round(float(lengths.mean())), corners))
    distinct = []
    for square in sorted(candidates, key=lambda c: -c.side):
        if all(dist(square.center, other.center) > 0.32 * SIDE for other in distinct):
            distinct.append(square)
    return distinct


def _face(rgb, square):
    d = PATCH - 1
    dst = np.array([[0, 0], [d, 0], [d, d], [0, d]], np.float32)
    transform = cv2.getPerspectiveTransform(square.corners, dst)
    return cv2.warpPerspective(rgb, transform, (PATCH, PATCH))


def references(data: Path):
    empty = sorted(data.glob("*_empty.jpg"))
    if empty and any(data.glob("*_single_*.jpg")):
        return gallery(data, Detector(empty))
    return None


def _contact(changed, inner, palm):
    """Look for the same foreground component at the face edge and inside the palm box."""
    # All coordinates here refer to the normalized station. Exclude the cube itself.
    x1, y1, x2, y2 = np.asarray(palm).round().astype(int).clip(0, SIZE)
    if x2 <= x1 or y2 <= y1:
        return False
    outside = (changed & (inner == 0)).astype(np.uint8)
    outside = cv2.morphologyEx(outside, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, components = cv2.connectedComponents(outside)
    support = np.bincount(components[y1:y2, x1:x2].ravel(), minlength=n)
    edge = cv2.dilate(inner, np.ones((11, 11), np.uint8)).astype(bool)
    adjacent = np.bincount(components[edge], minlength=n)
    return bool(((support[1:] > max(50, 0.12 * (x2 - x1) * (y2 - y1))) & (adjacent[1:] > 32)).any())


class Station:
    """Check the target face and the surrounding background independently of hand detection."""

    def __init__(self, palms, refs, zone=None):
        self.palms = palms
        self.refs = refs
        self.zone = zone
        self.shape = None
        self.background = None
        self.initial = []

    def read(self, rgb, ms):
        h, w = rgb.shape[:2]
        if self.shape is None:
            self.shape = (h, w)
            if self.zone is None:
                self.zone = (w // 2, h // 2, min(h, w) // 5)
        if self.shape != (h, w):
            raise ValueError("Camera resolution changed during handover.")
        x, y, s = self.zone
        if s < 32 or x - 2 * s < 0 or x + 2 * s > w or y - 2 * s < 0 or y + 2 * s > h:
            raise ValueError("Choose --zone X Y SIDE with full 4*SIDE crop inside the frame.")
        roi = cv2.resize(rgb[y - 2 * s : y + 2 * s, x - 2 * s : x + 2 * s], (SIZE, SIZE))
        palms = self.palms.detect(rgb)
        squares = _squares(roi)
        if self.background is None:
            if palms or squares:
                self.initial.clear()
                return Reading(ms, "blocked", reason="clear_station")
            self.initial.append(roi)
            if len(self.initial) < 5:
                return Reading(ms, "blocked", reason="sampling_background")
            self.background = np.median(self.initial, axis=0).astype(np.uint8)
            self.initial.clear()

        changed = np.max(cv2.absdiff(roi, self.background), axis=2) > 35
        if len(palms) > 1 or len(squares) > 1:
            return Reading(ms, "blocked", reason="multiple_hands_or_cubes")
        if not squares:
            if not palms and changed.mean() < 0.025:
                return Reading(ms, "empty")
            return Reading(ms, "blocked", reason="no_clear_face")

        square = squares[0]
        scale = s / SIDE
        center = tuple(
            round(v * scale) + origin - 2 * s
            for v, origin in zip(square.center, (x, y), strict=True)
        )
        side = round(square.side * scale)
        inner = np.zeros((SIZE, SIZE), np.uint8)
        cv2.fillConvexPoly(inner, square.corners.astype(np.int32), 1)
        if changed[inner == 1].mean() < 0.25:
            return Reading(ms, "blocked", reason="static_background")
        exterior = cv2.dilate(inner, np.ones((15, 15), np.uint8)) == 0
        ring = cv2.dilate(inner, np.ones((53, 53), np.uint8)).astype(bool) & exterior
        if palms:
            x1, y1, x2, y2 = palms[0]
            separation = dist(((x1 + x2) / 2, (y1 + y2) / 2), center) / side
            if separation < 0.55:
                return Reading(ms, "blocked", reason="palm_over_face")
            local = (np.asarray(palms[0]) - (x, y, x, y)) / scale + SIZE / 2
            if separation <= 1.6 and _contact(changed, inner, local):
                phase = "held"
            elif separation > 1.05:
                phase = "retreat"
            else:
                return Reading(ms, "blocked", reason="no_adjacent_hand")
        elif changed[ring].mean() > 0.06 or changed[exterior].mean() > 0.045:
            return Reading(ms, "blocked", reason="station_obstructed")
        else:
            phase = "alone"
        patch = _face(roi, square)
        label = classify(patch, TILE, self.refs, conservative=True)[1] if self.refs else "unknown"
        return Reading(ms, phase, label, center, side, patch)


def capture(source: Path | int, station: Station, max_frames: int):
    """Only an explicit numeric camera source opens a device. Never record raw frames."""
    live = isinstance(source, int)
    if not live and not source.is_file():
        raise ValueError("Video must be a local file.")
    cap = cv2.VideoCapture(source if live else str(source.resolve()))
    try:
        if not cap.isOpened():
            raise ValueError("Could not open RGB camera or video.")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not live and (not isfinite(fps) or not 0 < fps <= 1000):
            raise ValueError("Video needs a valid frame rate.")
        start = monotonic()
        last = -1
        for i in range(max_frames):
            ok, bgr = cap.read()
            if not ok:
                if i == 0 or live:
                    raise ValueError("No RGB camera or video frame available.")
                break
            # Use the recording's time base, not the speed of the computer playing it.
            if live:
                ms = max(last + 1, round((monotonic() - start) * 1000))
            else:
                stamp = cap.get(cv2.CAP_PROP_POS_MSEC)
                ms = round(stamp) if isfinite(stamp) and stamp > 0 else round(i * 1000 / fps)
            last = ms
            yield station.read(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), ms)
    finally:
        cap.release()

"""Detect cube candidates on the course camera board. Coordinates are in input pixels."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi


@dataclass(frozen=True)
class Board:
    # Measured on the course camera. Calibrate again for a different camera or crop.
    size: tuple[int, int] = (1920, 1080)
    roi: tuple[int, int, int, int] = (532, 266, 1250, 980)
    tags: tuple[tuple[int, int], ...] = ((660, 392), (1075, 838))
    stride: int = 3
    min_tag_score: float = 0.60
    min_radius_px: int = 45
    min_separation_px: int = 111

    def sample(self, frame: np.ndarray) -> np.ndarray:
        if frame.shape != (self.size[1], self.size[0], 3):
            raise ValueError(f"Camera profile expects RGB {self.size}, got {frame.shape}")
        x0, y0, x1, y1 = self.roi
        return frame[y0 : y1 : self.stride, x0 : x1 : self.stride].astype(np.float32)


@dataclass(frozen=True)
class Cube:
    id: int
    center: tuple[int, int]
    bbox: tuple[int, int, int, int]  # left, top, exclusive right, exclusive bottom


@dataclass(frozen=True)
class Scene:
    anchors: int
    cubes: tuple[Cube, ...]


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.array(im.convert("RGB"))


def _align(sample: np.ndarray, reference: np.ndarray, board: Board) -> tuple[np.ndarray, int]:
    """Match the printed tags. Two support similarity alignment, one only translation."""
    gray, base = sample.mean(axis=2), reference.mean(axis=2)
    x0, y0 = board.roi[:2]
    matches = []
    half, search = 14, 32
    for x, y in board.tags:
        col, row = (x - x0) // board.stride, (y - y0) // board.stride
        patch = base[row - half : row + half + 1, col - half : col + half + 1]
        if patch.std() < 20:
            continue
        left, top = max(col - search - half, 0), max(row - search - half, 0)
        area = gray[top : row + search + half + 1, left : col + search + half + 1]
        scores = cv2.matchTemplate(area, patch, cv2.TM_CCOEFF_NORMED)
        _, score, _, (u, v) = cv2.minMaxLoc(scores)
        if score > board.min_tag_score:
            matches.append((complex(col, row), complex(left + u + half, top + v + half)))
    if not matches:
        raise ValueError("No visible board markers. Recheck camera and empty references.")
    origin, observed = matches[0]
    scale = 1 + 0j
    if len(matches) == 2:
        other, measured = matches[1]
        scale = (measured - observed) / (other - origin)
        if abs(scale - 1) > 0.12:
            raise ValueError("Markers disagree with the camera profile")
    offset = observed - scale * origin
    matrix = np.array(
        [[scale.real, -scale.imag, offset.real], [scale.imag, scale.real, offset.imag]]
    )
    warped = cv2.warpAffine(reference, matrix, gray.shape[::-1], borderMode=cv2.BORDER_REPLICATE)
    return warped, len(matches)


def _foreground(sample: np.ndarray, aligned: np.ndarray) -> np.ndarray:
    delta = sample - aligned
    peak = delta.max(axis=2)
    mask = (np.ptp(delta, axis=2) > 53) | (peak > 62) | (peak < -95)
    closed = ndi.binary_closing(mask, iterations=3)
    return ndi.binary_opening(ndi.binary_fill_holes(closed), iterations=4)


def _seeds(mask: np.ndarray, board: Board) -> list[tuple[int, int]]:
    distance = ndi.distance_transform_edt(mask)
    maxima = distance == ndi.maximum_filter(distance, size=41)
    peaks = np.argwhere(maxima & (distance * board.stride >= board.min_radius_px))
    ordered = sorted(peaks.tolist(), key=lambda p: -distance[p[0], p[1]])
    seeds = []
    for y, x in ordered:
        if all(
            (x - u) ** 2 + (y - v) ** 2 > (board.min_separation_px / board.stride) ** 2
            for u, v in seeds
        ):
            seeds.append((x, y))
    return seeds


def boxes(mask: np.ndarray, board: Board) -> tuple[Cube, ...]:
    """Split touching components at their distance peaks, then fit each footprint."""
    seeds = _seeds(mask, board)
    if not seeds:
        return ()
    labels, _ = ndi.label(mask)
    candidates = []
    for x, y in seeds:
        region = labels[y, x]
        ys, xs = np.where(labels == region)
        nearby = [(u, v) for u, v in seeds if labels[v, u] == region]
        if len(nearby) > 1:
            distances = np.stack([(xs - u) ** 2 + (ys - v) ** 2 for u, v in nearby])
            keep = np.argmin(distances, axis=0) == nearby.index((x, y))
            xs, ys = xs[keep], ys[keep]
        pixels = (np.column_stack((xs, ys)) * board.stride + board.roi[:2]).astype(np.int32)
        (cx, cy), _, _ = cv2.minAreaRect(pixels)
        left, top, width, height = cv2.boundingRect(pixels)
        candidates.append(((round(cx), round(cy)), (left, top, left + width, top + height)))
    candidates.sort(key=lambda item: item[0])  # IDs increase left to right
    return tuple(Cube(i, center, bbox) for i, (center, bbox) in enumerate(candidates, 1))


class Detector:
    def __init__(self, references: list[Path], board: Board = Board()):
        if not references:
            raise ValueError("Expected empty board references (*_empty.jpg) in --data")
        self.board = board
        self.reference = np.median([board.sample(load_rgb(path)) for path in references], axis=0)

    def detect(self, frame: np.ndarray) -> Scene:
        sample = self.board.sample(frame)
        aligned, anchors = _align(sample, self.reference, self.board)
        return Scene(anchors, boxes(_foreground(sample, aligned), self.board))

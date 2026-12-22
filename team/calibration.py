"""Plane calibration for a fixed camera looking at equal-height, single-layer cubes."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from pydantic import Field, ValidationError

from .advisor import StrictModel

Bin = Literal["A", "B", "C", "D"]
Pair = tuple[float, float, float, float]  # image u, v and arm base X, Y in mm


class Table(StrictModel):
    image_size: tuple[int, int]
    points: list[Pair] = Field(min_length=4)
    check_points: list[Pair] = Field(min_length=1)
    max_error_mm: float = Field(gt=0)
    forbidden_px: list[tuple[int, int, int, int]]
    bins_mm: dict[Bin, tuple[float, float, float]]
    pickup_z_mm: float
    travel_z_mm: float


@dataclass
class Calibration:
    table: Table
    matrix: np.ndarray
    hull: np.ndarray
    fit_error_mm: float
    check_error_mm: float

    @classmethod
    def read(cls, path: Path):
        try:
            table = Table.model_validate_json(path.read_bytes())
        except ValidationError:
            raise ValueError("Invalid calibration file. See docs/sim_calibration.json.") from None
        return cls.fit(table)

    @classmethod
    def fit(cls, table: Table):
        """Validate and fit one plane, including its independent check points."""
        w, h = table.image_size
        if (
            min(w, h) <= 0
            or not table.bins_mm
            or table.travel_z_mm
            <= max([table.pickup_z_mm] + [point[2] for point in table.bins_mm.values()])
        ):
            raise ValueError("Invalid image size, bins or travel height.")
        if any(
            not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h) for x1, y1, x2, y2 in table.forbidden_px
        ):
            raise ValueError("Invalid exclusion zone.")
        points = table.points + table.check_points
        if any(not (0 <= x < w and 0 <= y < h) for x, y, _, _ in points):
            raise ValueError("Calibration point outside image.")
        if len({row[:2] for row in points}) != len(points):
            raise ValueError("Use distinct calibration and check points.")
        src = np.asarray([row[:2] for row in table.points], dtype=np.float64)
        dst = np.asarray([row[2:] for row in table.points], dtype=np.float64)
        matrix, _ = cv2.findHomography(src, dst, method=0)
        if matrix is None or not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix) < 3:
            raise ValueError("Degenerate calibration points.")
        hull = cv2.convexHull(src.astype(np.float32))
        depth = src @ matrix[2, :2] + matrix[2, 2]
        if cv2.contourArea(hull) < 1 or np.min(depth) * np.max(depth) <= 0:
            raise ValueError("Invalid calibration plane.")
        result = cls(table, matrix, hull, 0, 0)

        def error(rows):
            return max(float(np.linalg.norm(result.xy((u, v)) - (x, y))) for u, v, x, y in rows)

        result.fit_error_mm = error(table.points)
        result.check_error_mm = error(table.check_points)
        if max(result.fit_error_mm, result.check_error_mm) > table.max_error_mm:
            raise ValueError("Calibration residual exceeds max_error_mm.")
        return result

    def xy(self, point):
        if cv2.pointPolygonTest(self.hull, tuple(map(float, point)), False) < 0:
            raise ValueError("Point outside calibrated area.")
        x, y, w = self.matrix @ [*point, 1]
        if abs(w) < 1e-9 or not np.isfinite([x / w, y / w]).all():
            raise ValueError("Invalid perspective projection.")
        return np.array([x / w, y / w])

    def pickup(self, center):
        u, v = center
        if any(x1 <= u < x2 and y1 <= v < y2 for x1, y1, x2, y2 in self.table.forbidden_px):
            raise ValueError("Target in forbidden zone.")
        return [*self.xy(center).round(3).tolist(), self.table.pickup_z_mm]

    def report(self):
        return {
            "matrix": self.matrix.tolist(),
            "max_fit_error_mm": self.fit_error_mm,
            "max_check_error_mm": self.check_error_mm,
            "image_size": self.table.image_size,
        }

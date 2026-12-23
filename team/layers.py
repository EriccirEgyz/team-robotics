"""Independent fixed-camera planes. No depth is inferred from a box's y coordinate."""

from dataclasses import dataclass
from math import dist
from pathlib import Path

import cv2
import numpy as np
from pydantic import Field, ValidationError

from .advisor import StrictModel
from .calibration import Calibration, Pair, Table

Pixel = tuple[int, int]
Face = tuple[Pixel, Pixel, Pixel, Pixel]


class UpperPlane(StrictModel):
    points: list[Pair] = Field(min_length=4)
    check_points: list[Pair] = Field(min_length=1)
    pickup_z_mm: float


class LayerTable(Table):
    upper_planes: list[UpperPlane]
    receive_mm: tuple[float, float, float] | None = None
    cube_mm: float = Field(gt=0)
    side_tolerance_mm: float = Field(gt=0)
    buffers_px: list[Pixel]
    orientation_deg: tuple[float, float, float]


class Pause(Exception):
    """The next physical assumption cannot be justified from the available data."""


@dataclass(frozen=True)
class Layers:
    table: LayerTable
    planes: tuple[Calibration, ...]

    @classmethod
    def read(cls, path: Path):
        try:
            profile = LayerTable.model_validate_json(path.read_bytes())
        except ValidationError:
            raise ValueError("Invalid layered profile. See docs/sim_layers.json.") from None
        if profile.side_tolerance_mm >= profile.cube_mm / 2:
            raise ValueError("Face tolerance must be below half a side.")
        if any(abs(a) > 180 for a in profile.orientation_deg):
            raise ValueError("Orientation must use degrees in [-180,180].")
        if profile.receive_mm is not None and not 0 < profile.receive_mm[2] < profile.travel_z_mm:
            raise ValueError("Invalid handover station height.")
        planes = [Calibration.fit(profile)]
        for upper in profile.upper_planes:
            dz = upper.pickup_z_mm - planes[-1].table.pickup_z_mm
            if dz <= 0 or abs(dz - profile.cube_mm) > profile.side_tolerance_mm:
                raise ValueError("Layer heights do not agree with the cube side.")
            planes.append(Calibration.fit(profile.model_copy(update=upper.model_dump())))
        if profile.travel_z_mm <= planes[-1].table.pickup_z_mm + profile.cube_mm:
            raise ValueError("Insufficient travel height for a carried cube.")
        slots = []
        for px in profile.buffers_px:
            xy = planes[0].pickup(px)[:2]
            if any(dist(xy, other) < profile.cube_mm for other in slots):
                raise ValueError("Overlapping buffer slots.")
            slots.append(xy)
        return cls(profile, tuple(planes))

    def report(self):
        return {
            "levels": [
                {"level": i, "pickup_z_mm": p.table.pickup_z_mm, **p.report()}
                for i, p in enumerate(self.planes, 1)
            ],
            "buffers_px": self.table.buffers_px,
        }

    def locate(self, center: Pixel, level: int | None, face: Face | None = None):
        """A measured layer or uniquely scaled, ordered top-face corners are required."""
        if face is not None:
            pts = np.asarray(face, dtype=np.float32)
            if (
                not cv2.isContourConvex(pts)
                or cv2.pointPolygonTest(pts, tuple(map(float, center)), False) < 0
            ):
                raise Pause("invalid_face")
            possible = []
            for i, plane in enumerate(self.planes, 1):
                try:
                    xy = np.array([plane.xy(p) for p in face])
                except ValueError:
                    continue
                sides = np.linalg.norm(xy - np.roll(xy, 1, axis=0), axis=1)
                diagonals = np.linalg.norm(xy[:2] - xy[2:], axis=1) / np.sqrt(2)
                err = max(abs(np.concatenate((sides, diagonals)) - self.table.cube_mm))
                if err <= self.table.side_tolerance_mm:
                    if dist(plane.xy(center), xy.mean(axis=0)) > self.table.max_error_mm:
                        raise Pause("off_center_face")
                    possible.append(i)
            if level is None:
                if len(possible) != 1:
                    raise Pause("ambiguous_layer")
                level = possible[0]
            elif level not in possible:
                raise Pause("layer_face_disagreement")
        if level is None or not 1 <= level <= len(self.planes):
            raise Pause("unverified_layer")
        try:
            pos = self.planes[level - 1].pickup(center)
        except ValueError as exc:
            raise Pause("outside_pick_area") from exc
        return level, tuple(pos)

"""One observation at a time, with frame-local IDs and independently measured layers."""

from dataclasses import dataclass, replace
from math import dist
from pathlib import Path

import numpy as np
from pydantic import Field, ValidationError

from .advisor import StrictModel
from .calibration import Bin
from .grounding import classify, gallery
from .layers import Face, Layers, Pause, Pixel
from .planning import MAX_SINGLE_SIDE_PX
from .vision import Cube, Detector, Scene, load_rgb

XYZ = tuple[float, float, float]


class Measurement(StrictModel):
    level: int | None = Field(default=None, ge=1)
    face_px: Face | None = None


class Seed(Measurement):
    label: str = Field(min_length=1)
    center_px: Pixel
    # Simulator state only. A concealed object's identity and position must not
    # reach the controller until the covering block has actually left its spot.
    beneath: "Seed | None" = None


class Review(Measurement):
    id: int = Field(ge=1)
    top_px: Pixel | None = None
    label: str | None = Field(default=None, min_length=1)
    hidden_support: bool = False


class Shot(StrictModel):
    image: str
    measurements: list[Review]
    bin_rois: dict[Bin, tuple[int, int, int, int]] = Field(default_factory=dict)


class Scenario(StrictModel):
    objects: list[Seed] = Field(default_factory=list)
    frames: list[Shot] = Field(default_factory=list)

    @classmethod
    def read(cls, path: Path):
        try:
            source = cls.model_validate_json(path.read_bytes())
        except ValidationError:
            raise ValueError(
                "Invalid scene. See docs/stack.json or docs/photo_sequence.json."
            ) from None
        if bool(source.objects) == bool(source.frames):
            raise ValueError("Specify either simulated objects or a sequence of pictures.")
        return source


@dataclass(frozen=True)
class Block:
    id: int  # valid in this observation only
    label: str
    px: Pixel
    level: int
    xyz: XYZ
    track: int = 0  # assigned only after reconciling with the previous observation
    hidden_support: bool = False

    @classmethod
    def measured(cls, i, label, px, measurement, rig, *, hidden_support=False):
        level, xyz = rig.locate(px, measurement.level, measurement.face_px)
        return cls(i, label, px, level, xyz, hidden_support=hidden_support)

    def at(self, other: "Block", tolerance: float):
        return (
            self.label == other.label
            and self.level == other.level
            and self.hidden_support == other.hidden_support
            and dist(self.xyz, other.xyz) <= tolerance
        )


@dataclass
class Observation:
    blocks: list[Block]
    shot: Shot | None = None
    scene: Scene | None = None
    frame: np.ndarray | None = None

    def spatial_scene(self):
        # Only centers are used for position-based queries, including synthetic scenes.
        return Scene(
            0, tuple(Cube(c.id, c.px, (*c.px, c.px[0] + 1, c.px[1] + 1)) for c in self.blocks)
        )


class VirtualBoard:
    """The simulator owns hidden state. Only expose visible, freshly numbered objects."""

    def __init__(self, objects: list[Seed], rig: Layers):
        self.rig = rig
        self.objects = list(objects)

    def observe(self):
        self.objects.sort(key=lambda c: c.center_px)
        return Observation(
            [
                Block.measured(
                    i, c.label, c.center_px, c, self.rig, hidden_support=c.beneath is not None
                )
                for i, c in enumerate(self.objects, 1)
            ]
        )

    def transfer(self, moved: Block, buffer: Pixel | None):
        seed = self.objects.pop(moved.id - 1)
        if seed.beneath is not None:
            self.objects.append(seed.beneath)
        if buffer is not None:
            self.objects.append(Seed(label=seed.label, center_px=buffer, level=1))
        return self.observe()


class Photos:
    def __init__(self, data: Path, rig: Layers):
        self.rig = rig
        self.data = data
        self.detector = Detector(sorted(data.glob("*_empty.jpg")))
        self.refs = None

    def read(self, shot: Shot):
        if Path(shot.image).name != shot.image or Path(shot.image).suffix.lower() not in {
            ".jpg",
            ".png",
            ".jpeg",
        }:
            raise ValueError("Each photo must be an image filename inside --data.")
        path = self.data / shot.image
        frame = load_rgb(path)
        if frame.shape[1::-1] != self.rig.table.image_size:
            raise Pause("camera_size_changed")
        scene = self.detector.detect(frame)
        measurements = {m.id: m for m in shot.measurements}
        if len(measurements) != len(shot.measurements) or set(measurements) != {
            c.id for c in scene.cubes
        }:
            raise Pause("unverified_detections")
        labels = {}
        if any(m.label is None for m in measurements.values()):
            if self.refs is None:
                self.refs = gallery(self.data, self.detector)
            refs = self.refs
            if "_single_" in shot.image:
                refs = gallery(self.data, self.detector, exclude=path)
            labels = classify(frame, scene, refs, conservative=True)
        blocks = []
        for c in scene.cubes:
            m = measurements[c.id]
            x1, y1, x2, y2 = c.bbox
            if max(x2 - x1, y2 - y1) > MAX_SINGLE_SIDE_PX and m.top_px is None:
                raise Pause("merged_region_needs_top_center")
            px = m.top_px or c.center
            if not (x1 <= px[0] < x2 and y1 <= px[1] < y2):
                raise Pause("top_center_outside_candidate")
            blocks.append(
                Block.measured(
                    c.id, m.label or labels[c.id], px, m, self.rig, hidden_support=m.hidden_support
                )
            )
        return Observation(blocks, shot, scene, frame)


def overlap(a: Block, b: Block, width: float):
    """Conservative projected overlap of square footprints in the table frame."""
    return max(abs(a.xyz[k] - b.xyz[k]) for k in (0, 1)) < width


def check_scene(blocks: list[Block], width: float):
    for i, block in enumerate(blocks):
        if block.label == "unknown":
            raise Pause("unverified_identity")
        if any(
            block.level == other.level and dist(block.xyz, other.xyz) < width
            for other in blocks[:i]
        ):
            raise Pause("same_level_conflict")
        if block.hidden_support and block.level == 1:
            raise Pause("invalid_hidden_support")
        if (
            block.level > 1
            and not block.hidden_support
            and not any(
                other.level == block.level - 1 and overlap(block, other, width) for other in blocks
            )
        ):
            raise Pause("unverified_support")


def blockers(target: Block, blocks: list[Block], width: float):
    """Compute the set of overlying cubes, including indirect obstructions."""
    found = {}
    todo = [target]
    while todo:
        current = todo.pop()
        for candidate in blocks:
            if (
                candidate.level > current.level
                and candidate.id not in found
                and overlap(current, candidate, width)
            ):
                found[candidate.id] = candidate
                todo.append(candidate)
    return sorted(found.values(), key=lambda c: (-c.level, c.id))


def reconcile(
    old: Observation,
    new: Observation,
    moved: Block,
    buffer: Pixel | None,
    rig: Layers,
    *,
    next_id: int,
):
    """Never inherit an ID by index. Refuse changed, missing or ambiguous neighbours."""
    if old.frame is not None and np.array_equal(old.frame, new.frame):
        raise Pause("unchanged_frame")
    width = rig.table.cube_mm
    check_scene(new.blocks, width)
    expected = [c for c in old.blocks if c.track != moved.track]
    if buffer is not None:
        expected.append(
            replace(
                moved,
                px=buffer,
                level=1,
                hidden_support=False,
                xyz=tuple(rig.planes[0].pickup(buffer)),
            )
        )
    matched = {}
    for block in expected:
        candidates = [c.id for c in new.blocks if block.at(c, width / 5)]
        if len(candidates) != 1 or candidates[0] in matched:
            raise Pause(
                "buffer_not_verified" if block.track == moved.track else "neighbour_changed"
            )
        matched[candidates[0]] = block.track
    # Only newly exposed lower-layer objects can legitimately appear.
    exposed = [c for c in new.blocks if c.id not in matched]
    for track, c in enumerate(exposed, next_id):
        if c.level >= moved.level or not overlap(c, moved, width):
            raise Pause("unexpected_object")
        matched[c.id] = track
    if moved.hidden_support and not any(c.level == moved.level - 1 for c in exposed):
        raise Pause("hidden_support_not_found")
    return replace(new, blocks=[replace(c, track=matched[c.id]) for c in new.blocks])

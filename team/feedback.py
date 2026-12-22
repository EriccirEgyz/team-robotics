"""Compare the source and (optionally) destination after a pick, without trusting frame IDs."""

import json
from math import dist
from typing import Literal

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from . import advisor
from .config import Settings
from .grounding import _image_url, crop
from .vision import Scene


class Diagnosis(advisor.StrictModel):
    hypothesis: Literal[
        "still_present",
        "displaced",
        "possible_occlusion",
        "unexpected_scene",
        "destination_unclear",
        "insufficient_evidence",
    ]
    suggestion: Literal[
        "retake_view", "relocalize", "inspect_suction", "inspect_bin", "human_review"
    ]


INSTRUCTIONS = (
    "Review a tabletop pick from before and after images. Only visible evidence counts. "
    "The after-frame IDs are temporary. Motion or other changes do not prove suction failure. "
    "Never claim success, trigger movement or suggest automatic retries. Output JSON only "
    "with hypothesis (still_present, displaced, possible_occlusion, unexpected_scene, "
    "destination_unclear or insufficient_evidence) and suggestion (retake_view, relocalize, "
    "inspect_suction, inspect_bin or human_review)."
)


def verdict(evidence):
    return {
        "evidence": evidence,
        "status": "verified" if evidence == "placement_visible" else "paused",
        "auto_retry": False,
        "next": {
            "placement_visible": "continue",
            "unchanged_frame": "retake_view",
            "source_occupied": "inspect_suction",
            "displaced_or_replaced": "relocalize",
            "scene_changed": "rescan_scene",
            "source_empty_only": "inspect_bin",
            "bin_unconfirmed": "inspect_bin",
            "timeout": "human_review",
        }[evidence],
    }


def _destination_check(before, after, target, roi):
    # Deliberately conservative. Require a new, textured match at the expected bin.
    x1, y1, x2, y2 = roi
    height, width = before.shape[:2]
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError("Bin rectangle outside image.")
    left, top, right, bottom = target.bbox
    if x1 < right and x2 > left and y1 < bottom and y2 > top:
        raise ValueError("Bin rectangle overlaps source.")
    face = crop(before, target, margin=0)
    h, w = face.shape[:2]
    patch = face[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
    if min(patch.shape[:2]) < 4 or y2 - y1 < patch.shape[0] or x2 - x1 < patch.shape[1]:
        raise ValueError("Bin rectangle or target patch too small.")

    def score(frame):
        area = frame[y1:y2, x1:x2]
        return float(cv2.matchTemplate(area, patch, cv2.TM_CCOEFF_NORMED).max())

    old, new = score(before), score(after)
    texture = float(np.std(patch, axis=(0, 1)).mean())
    return {
        "before": round(old, 4),
        "after": round(new, 4),
        "new_match": texture > 8 and old < 0.65 and new > 0.85,
    }


def compare(
    before,
    after,
    initial: Scene,
    final: Scene,
    target_id: int,
    *,
    bin_roi=None,
    backend="local",
    get_settings=Settings.load,
    refresh=False,
):
    if before.shape != after.shape:
        raise ValueError("Before and after images must share a camera profile.")
    if backend not in {"local", "auto", "openai"}:
        raise ValueError("Unknown review backend.")
    target = next((c for c in initial.cubes if c.id == target_id), None)
    if target is None:
        raise ValueError("Unknown source target ID.")
    check = _destination_check(before, after, target, bin_roi) if bin_roi is not None else None
    others = [c for c in initial.cubes if c != target]
    remaining = list(final.cubes)
    stable = True
    if others:
        costs = np.array([[dist(c.center, d.center) for d in remaining] for c in others])
        ii, jj = linear_sum_assignment(costs)
        stable = len(ii) == len(others) and all(
            costs[i, j] <= 24 and (costs[i] <= 24).sum() == 1 for i, j in zip(ii, jj, strict=True)
        )
        if stable:
            for c in others:
                delta = cv2.absdiff(crop(before, c, 0), crop(after, c, 0))
                if float(delta.mean()) > 22:
                    stable = False
        used = set(jj)
        remaining = [c for j, c in enumerate(remaining) if j not in used]

    if np.array_equal(before, after):
        evidence = "unchanged_frame"
    elif not stable or len(remaining) > 1:
        evidence = "scene_changed"
    elif remaining:
        evidence = (
            "source_occupied"
            if dist(remaining[0].center, target.center) <= 24
            else "displaced_or_replaced"
        )
    elif float(cv2.absdiff(crop(before, target, 0), crop(after, target, 0)).mean()) < 12:
        evidence = "scene_changed"
    elif check is None:
        evidence = "source_empty_only"
    else:
        evidence = "placement_visible" if check["new_match"] else "bin_unconfirmed"
    result = {
        **verdict(evidence),
        "source_px": target.center,
        "remaining_px": [c.center for c in remaining],
        "bin_match": check,
        "route": "local",
        "api": {"requests": 0},
    }
    if backend == "local" or evidence in {"placement_visible", "unchanged_frame"}:
        return result
    if backend == "auto" and evidence in {"source_empty_only", "bin_unconfirmed"}:
        return result

    views = [
        ("BEFORE target", _image_url(crop(before, target))),
        ("AFTER same location", _image_url(crop(after, target))),
    ]
    if stable and evidence == "displaced_or_replaced":
        views.append(
            ("AFTER candidate at different location", _image_url(crop(after, remaining[0])))
        )
    facts = {
        "observation": evidence,
        "source_px": target.center,
        "remaining_px": result["remaining_px"],
        "destination_observed": check is not None,
    }
    diagnosis, usage = advisor.ask(
        Diagnosis,
        INSTRUCTIONS,
        json.dumps(facts),
        views,
        get_settings(),
        refresh=refresh,
    )
    result.update(
        advisory=diagnosis.model_dump(),
        api=usage,
        route="cache" if usage["cache_hit"] else "openai",
    )
    return result

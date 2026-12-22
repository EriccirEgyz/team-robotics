"""Route a single scene. Only a unique, validated match may produce a dry-run preview."""

import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import ROOT, Settings
from .gateway import Usage, api_client, list_models
from .grounding import (
    INSTRUCTIONS,
    Selection,
    classify,
    crop,
    gallery,
    is_label,
    match_label,
    match_openai,
)
from .vision import Cube, Detector, Scene


@dataclass
class Decision:
    route: str
    selection: Selection | None = None
    labels: dict[int, str] | None = None
    api: dict | None = None


def parse_request(prompt: str | None, destination: str | None) -> tuple[str, str | None]:
    """Recognise only an explicit trailing destination; never infer it from an object ID."""
    query = (prompt or "").strip()
    bins = re.findall(r"(?:bin\s+([a-d])\b|([a-d])\s*(?:区|号箱|箱))", query, re.IGNORECASE)
    if len(bins) > 1:
        raise ValueError("Multiple destinations. Specify a single bin.")
    patterns = (
        r"(?:请)?(?:把|将)?(.+?)(?:放到|放进|放入|移到|送到)\s*([A-D])\s*(?:区|号箱|箱)[。！!]?",
        r"(?:please\s+)?(?:put|place|move)\s+(.+?)\s+(?:in|into|to)\s+bin\s+([A-D])[.!]?",
    )
    for pattern in patterns:
        match = re.fullmatch(pattern, query, flags=re.IGNORECASE)
        if match:
            query, found = match[1].strip(), match[2].upper()
            if destination and destination != found:
                raise ValueError("Conflicting destinations in prompt and --bin")
            destination = found
            break
    return query, destination


def preview(choice: Selection | None, destination: str | None) -> dict | None:
    if choice and choice.status == "matched" and len(choice.ids) == 1 and destination:
        return {"target_id": choice.ids[0], "destination": destination}
    return None


def _spatial_query(scene: Scene, query: str) -> Selection | None:
    """Resolve unqualified IDs and extremes without classifying or uploading crops."""
    text = query.lower().strip()
    number = re.fullmatch(r"(?:#|id\s*)([0-9]+)|([0-9]+)\s*号(?:方块)?", text)
    if number:
        wanted = int(number[1] or number[2])
        ids = [obj.id for obj in scene.cubes if obj.id == wanted]
        return Selection(status="matched" if ids else "not_found", ids=ids)
    if text in {"所有方块", "全部方块", "all blocks", "all cubes"}:
        return Selection(status="matched", ids=[obj.id for obj in scene.cubes])
    directions = {"左": (0, min), "右": (0, max), "上": (1, min), "下": (1, max)}
    chinese = re.fullmatch(r"最([左右上下])(?:边|面|方)?(?:的)?(?:方块|物块|那个)", text)
    english = re.fullmatch(r"(?:the )?(leftmost|rightmost|topmost|bottommost) (?:block|cube)", text)
    if chinese:
        direction = chinese[1]
    elif english:
        direction = {"leftmost": "左", "rightmost": "右", "topmost": "上", "bottommost": "下"}[
            english[1]
        ]
    else:
        return None
    axis, extreme = directions[direction]
    value = extreme(obj.center[axis] for obj in scene.cubes)
    ids = [obj.id for obj in scene.cubes if abs(obj.center[axis] - value) <= 6]
    return Selection(status="matched" if len(ids) == 1 else "ambiguous", ids=ids)


def _cache_path(directory, settings, frame, scene, prompt):
    # Invalidate on changed crop pixels, camera geometry, prompt, model or protocol.
    # Never persist keys, prompts, image bytes or provider URLs in the cache.
    fields = (
        "v1",
        INSTRUCTIONS,
        settings.base_url,
        settings.model,
        settings.mode,
        settings.format,
        scene,
        prompt,
    )
    digest = hashlib.sha256(repr(fields).encode("utf-8"))
    for obj in scene.cubes:
        digest.update(crop(frame, obj).tobytes())
    return directory / (digest.hexdigest() + ".json")


def _remote(frame, scene, prompt, settings, cache_dir, refresh):
    settings.validate()
    path = _cache_path(cache_dir, settings, frame, scene, prompt)
    usage = Usage()
    if not refresh and path.is_file():
        try:
            choice = Selection.model_validate_json(path.read_bytes()).checked(scene)
        except (ValueError, OSError):
            pass
        else:
            usage.cache_hit = True
            return Decision("cache", choice, api={"model": settings.model, **usage.report()})
    with api_client(settings) as client:
        choice = match_openai(
            frame,
            scene,
            prompt,
            settings.model,
            client,
            mode=settings.mode,
            output_format=settings.format,
            usage=usage,
        )
    try:
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(choice.model_dump_json(), encoding="utf-8")
    except OSError:
        # A read-only cache must not discard a paid result.
        pass
    return Decision("openai", choice, api={"model": settings.model, **usage.report()})


def decide(
    frame: np.ndarray,
    scene: Scene,
    query: str,
    *,
    backend: str,
    data: Path,
    detector: Detector,
    image: Path,
    get_settings: Callable[[], Settings] = Settings.load,
    cache_dir: Path = ROOT / ".cache" / "selections",
    refresh: bool = False,
) -> Decision:
    if not scene.cubes:
        return Decision("empty", Selection(status="not_found", ids=[]) if query else None)
    if backend == "geometry" or (not query and backend != "local"):
        return Decision("geometry")
    if backend in ("auto", "local") and (choice := _spatial_query(scene, query)):
        return Decision("geometry", choice.checked(scene))
    if backend == "local" or (backend == "auto" and is_label(query)):
        try:
            references = gallery(data, detector, exclude=image)
            labels = classify(frame, scene, references, conservative=backend == "auto")
        except (ValueError, OSError):
            if backend == "local":
                raise
        else:
            if "unknown" not in labels.values() or backend == "local":
                choice = match_label(query, labels).checked(scene) if query else None
                return Decision("local", choice, labels=labels)
    if not query or backend not in ("auto", "openai"):
        raise ValueError("Expected a prompt and a valid backend for semantic matching")
    return _remote(frame, scene, query, get_settings(), cache_dir, refresh)


def check_api(settings: Settings, vision: bool) -> dict:
    """List model IDs and, on request, test vision with two synthetic tiles."""
    with api_client(settings) as client:
        report = {"model": settings.model, **list_models(client, settings.model, optional=vision)}
        if vision:
            frame = np.empty((128, 256, 3), dtype=np.uint8)
            frame[:, :128] = (225, 26, 29)
            frame[:, 128:] = (16, 80, 245)
            scene = Scene(
                0, (Cube(1, (64, 64), (8, 8, 120, 120)), Cube(2, (192, 64), (136, 8, 248, 120)))
            )
            usage = Usage()
            choice = match_openai(
                frame,
                scene,
                "Select the solid blue square.",
                settings.model,
                client,
                mode=settings.mode,
                output_format=settings.format,
                usage=usage,
            )
            report.update(
                vision_ok=choice.status == "matched" and choice.ids == [2],
                selection=choice.model_dump(),
                api=usage.report(),
            )
    return report

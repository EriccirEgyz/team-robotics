"""Command line interface for a local, read-only camera dataset."""

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

import cv2
from PIL import Image

from .grounding import classify, gallery, match_label, match_openai
from .vision import Detector, Scene, load_rgb

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT.parent / "image"
COUNTS = {"empty": 0, "single": 1, "two": 2, "three": 3, "four": 4}


def render(frame, scene: Scene, labels: dict[int, str], selected: set[int], path: Path):
    canvas = frame.copy()
    for obj in scene.cubes:
        color = (70, 250, 154) if obj.id in selected else (84, 197, 255)
        left, top, right, bottom = obj.bbox
        cv2.rectangle(canvas, (left, top), (right - 1, bottom - 1), color, 3)
        cv2.drawMarker(canvas, obj.center, (15, 22, 30), cv2.MARKER_CROSS, 25, 5)
        cv2.drawMarker(canvas, obj.center, color, cv2.MARKER_CROSS, 23, 2)
        caption = f"#{obj.id} {labels.get(obj.id, '')}".strip()
        (w, h), _ = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
        cv2.rectangle(canvas, (left, top - h - 15), (left + w + 14, top), color, -1)
        cv2.putText(
            canvas,
            caption,
            (left + 6, top - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (11, 19, 30),
            2,
            cv2.LINE_AA,
        )
    Image.fromarray(canvas).save(path, quality=94)


def evaluate(data: Path) -> dict:
    references = sorted(data.glob("*_empty.jpg"))
    if len(references) < 2:
        raise ValueError("Evaluation requires at least two *_empty.jpg references")
    detector = Detector(references)
    rows = []
    for file in sorted(data.glob("*.jpg")):
        parts = file.stem.split("_")
        if len(parts) < 2 or parts[1] not in {*COUNTS, "stacked"}:
            continue
        expected = COUNTS.get(parts[1])
        # Never compare an empty board against a template containing the same photo.
        current = Detector([p for p in references if p != file]) if file in references else detector
        try:
            scene = current.detect(load_rgb(file))
            row = {
                "file": file.name,
                "expected": expected,
                "count": len(scene.cubes),
                **asdict(scene),
            }
        except (OSError, ValueError) as exc:
            row = {"file": file.name, "expected": expected, "count": None, "error": str(exc)}
        rows.append(row)
    scored = [row for row in rows if row["expected"] is not None]
    return {
        "images": len(rows),
        "count_correct": sum(row["expected"] == row["count"] for row in scored),
        "count_total": len(scored),
        "stacked_unscored": len(rows) - len(scored),
        "errors": sum("error" in row for row in rows),
        "rows": rows,
    }


def choose_remote(frame, scene, args):
    from openai import OpenAI, OpenAIError

    if not os.environ.get("OPENAI_API_KEY"):
        raise ValueError("Missing OPENAI_API_KEY. Use --backend local for offline matching.")
    try:
        with OpenAI(timeout=25, max_retries=0) as client:
            return match_openai(frame, scene, args.prompt, args.model, client)
    except OpenAIError as exc:
        raise ValueError(
            f"OpenAI request failed ({type(exc).__name__}). No target selected."
        ) from exc


def inspect_scene(args) -> dict:
    detector = Detector(sorted(args.data.glob("*_empty.jpg")))
    frame = load_rgb(args.image)
    scene = detector.detect(frame)
    labels = {}
    selection = None
    if args.backend == "local" and scene.cubes:
        labels = classify(frame, scene, gallery(args.data, detector, exclude=args.image))
    if args.prompt:
        selection = (
            choose_remote(frame, scene, args)
            if args.backend == "openai"
            else match_label(args.prompt, labels).checked(scene)
        )
    preview = None
    if selection and selection.status == "matched" and len(selection.ids) == 1 and args.bin:
        preview = {"target_id": selection.ids[0], "destination": args.bin}
    selected = set(selection.ids) if selection and selection.status == "matched" else set()
    args.out.mkdir(parents=True, exist_ok=True)
    image_path = args.out / f"{args.image.stem}.annotated.jpg"
    render(frame, scene, labels, selected, image_path)
    return {
        "image": args.image.name,
        "dry_run": True,
        **asdict(scene),
        "backend": args.backend,
        "labels": labels,
        "selection": selection.model_dump() if selection else None,
        "preview": preview,
        "overlay": str(image_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="TEAM · tabletop vision (dry run only)")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="course image directory")
    parser.add_argument("--out", type=Path, default=ROOT / "out")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("evaluate", help="score counts without sending data anywhere")
    show = commands.add_parser("inspect", help="detect and optionally select cube IDs")
    show.add_argument("image", type=Path)
    show.add_argument(
        "--backend",
        choices=["local", "geometry", "openai"],
        default="local",
        help="openai sends object crops and prompt to the API",
    )
    show.add_argument("--prompt", help="local label or natural language for OpenAI")
    show.add_argument("--bin", choices=["A", "B", "C", "D"], help="dry-run destination only")
    show.add_argument("--model", default="gpt-6.1-terra")
    args = parser.parse_args()
    if args.command == "inspect":
        if args.backend == "openai" and not args.prompt:
            parser.error("OpenAI requires --prompt")
        if args.prompt and args.backend == "geometry":
            parser.error("Geometry only supports detection")
        if args.bin and not args.prompt:
            parser.error("--bin requires --prompt")
    try:
        if args.command == "evaluate":
            result = evaluate(args.data)
            dest = args.out / "counts.json"
        else:
            result = inspect_scene(args)
            dest = args.out / f"{args.image.stem}.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        summary = {k: v for k, v in result.items() if k != "rows"}
        print(json.dumps({**summary, "report": str(dest)}, ensure_ascii=False, indent=2))
        return 1 if result.get("errors") else 0
    except (ValueError, OSError) as exc:
        print(f"TEAM: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Command line interface for a local, read-only camera dataset."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import cv2
from PIL import Image

from .calibration import Calibration
from .config import FORMATS, MODES, ROOT, Settings
from .feedback import compare
from .grounding import classify, gallery
from .layers import Layers
from .observations import Scenario
from .pipeline import check_api, decide, parse_request, preview
from .planning import plan
from .sequence import sequence
from .simulation import FAULTS, simulate
from .vision import Detector, Scene, load_rgb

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


def api_options(parser):
    parser.add_argument("--model", help="override OPENAI_MODEL (default gpt-6.3-astra)")
    parser.add_argument("--api-mode", choices=MODES, help="override TEAM_API_MODE")
    parser.add_argument("--api-format", choices=FORMATS, help="override TEAM_API_FORMAT")


def settings_for(args):
    return Settings.load(model=args.model, mode=args.api_mode, output_format=args.api_format)


def inspect_scene(args) -> dict:
    query, destination = parse_request(args.prompt, args.bin)
    detector = Detector(sorted(args.data.glob("*_empty.jpg")))
    frame = load_rgb(args.image)
    scene = detector.detect(frame)
    decision = decide(
        frame,
        scene,
        query,
        backend=args.backend,
        data=args.data,
        detector=detector,
        image=args.image,
        get_settings=lambda: settings_for(args),
        refresh=args.refresh,
    )
    selection = decision.selection
    labels = decision.labels or {}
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
        "preview": preview(selection, destination),
        "route": decision.route,
        "api": decision.api or {"requests": 0},
        "overlay": str(image_path),
    }


def hand_commands(commands):
    commands.add_parser("hand-model", help="download and verify the OpenCV Zoo palm detector")
    cmd = commands.add_parser("handover", help="RGB hand-to-robot handover, simulation only")
    source = cmd.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--demo", action="store_true", help="built-in annotated replay, no model needed"
    )
    source.add_argument("--replay", type=Path, help="local annotated timing JSON")
    source.add_argument("--video", type=Path, help="recorded local video")
    source.add_argument("--camera", type=int, help="open an RGB camera by index")
    cmd.add_argument(
        "--zone",
        nargs=3,
        type=int,
        metavar=("CX", "CY", "SIDE"),
        help="receiver center and expected cube side, in pixels",
    )
    cmd.add_argument("--max-frames", type=int, default=900)
    cmd.add_argument(
        "--interactive", action="store_true", help="change sorting rules between deliveries"
    )
    cmd.add_argument(
        "--calibration", type=Path, help="optional fixed receiver and bin poses, simulation only"
    )
    cmd.add_argument("--prompt", default="动物放到 A 区，水果放到 B 区，剩下的放到 C 区")
    cmd.add_argument(
        "--backend",
        choices=["local", "auto"],
        default="local",
        help="auto allows sending unclear face crops and conditions to the configured gateway",
    )
    cmd.add_argument(
        "--budget", type=int, default=1, help="maximum model consultations in auto mode"
    )
    api_options(cmd)


def _live_event(record):
    names = {
        "clear_station_first": "请先清空接收区，再用手持方块进入画面",
        "waiting_for_hand": "等待手持方块进入接收位",
        "hand_and_cube": "请保持方块稳定",
        "offer_ready": "已识别递交意图，仅模拟，请勿在空中松手",
        "hand_retreating": "观察到手正在离开",
        "simulate_delivery": "已模拟分拣，请清空接收区",
        "canceled": "已取消，清空接收区后重试",
    }
    if record["event"] in names:
        details = " ".join(
            str(record[k]) for k in ("label", "destination", "reason") if record.get(k)
        )
        print(
            f"{record['ms']:6d} ms  {names[record['event']]} {details}", file=sys.stderr, flush=True
        )


def _read_instruction():
    # Windows PowerShell can prefix the first piped input line with a UTF-8 BOM.
    return input().removeprefix("\ufeff").strip()


def _hand_review(receiver):
    last = receiver.moves[-1]
    print(
        f"第 {last['id']} 件已模拟送到 {last['destination']} 区。回车继续，输入新规则，或 q 结束。",
        file=sys.stderr,
    )
    while True:
        command = _read_instruction()
        if command.lower() in {"q", "stop", "停止"}:
            return False
        if command:
            try:
                receiver.change(command)
            except ValueError as exc:
                print(f"{exc} 请重新输入。", file=sys.stderr)
                continue
        return True


def run_hand(args):
    from .palm import SHA256, PalmDetector, install_model

    if args.command == "hand-model":
        path = install_model()
        PalmDetector(path)
        return {"model": path.name, "sha256": SHA256, "loaded": True}, "hand-model.json"

    from collections import Counter
    from contextlib import closing
    from itertools import islice

    from .handover import OfferAdvice, Receiver, Replay
    from .handvision import Station, capture, references

    live = args.camera is not None
    replay = ROOT / "docs" / "handover.json" if args.demo else args.replay
    if args.max_frames < 1 or args.budget < 1 or (live and args.camera < 0):
        raise ValueError("Invalid frame limit, budget or camera ID.")
    if replay and (args.backend != "local" or args.zone):
        raise ValueError("Annotated replay has no images. Use local without --zone.")
    table = Layers.read(args.calibration).table if args.calibration else None
    consult = (
        OfferAdvice(lambda: settings_for(args), args.budget) if args.backend == "auto" else None
    )
    receiver = Receiver(
        args.prompt, on_event=_live_event if live else None, consult=consult, table=table
    )
    station = None
    if replay:
        stream = Replay.read(replay).readings()
        stem = "demo" if args.demo else replay.stem
    else:
        station = Station(PalmDetector(), references(args.data), args.zone)
        if live:
            print("本地模拟，不控制实机。将接收区清空后展示方块。按 Ctrl+C 结束。", file=sys.stderr)
        stream = capture(args.camera if live else args.video, station, args.max_frames)
        stem = f"camera-{args.camera}" if live else args.video.stem
    counts = Counter()
    blocked = Counter()
    interrupted = False
    with closing(stream):
        try:
            for reading in islice(stream, args.max_frames):
                counts[reading.phase] += 1
                if reading.reason:
                    blocked[reading.reason] += 1
                    if live and blocked[reading.reason] == 15:
                        print(
                            f"接收区多次未通过检查（{reading.reason}），请查看 docs/handover.md。",
                            file=sys.stderr,
                        )
                previous = len(receiver.moves)
                receiver.feed(reading)
                if (
                    args.interactive
                    and len(receiver.moves) > previous
                    and not _hand_review(receiver)
                ):
                    interrupted = True
                    break
        except (KeyboardInterrupt, EOFError):
            interrupted = True
    result = receiver.report()
    if interrupted:
        result["status"] = "interrupted"
    usage = consult.usage if consult else []
    result.update(
        mode="annotated_replay" if replay else "rgb_camera" if live else "rgb_video",
        phase_counts=dict(counts),
        blocked_frames=dict(blocked),
        api={"requests": sum(item["requests"] for item in usage), "consultations": usage},
    )
    if station:
        result.update(zone_px=station.zone, local_gallery=station.refs is not None)
    return result, f"{stem}.handover.json"


def task_commands(commands):
    cal = commands.add_parser("calibrate", help="fit and validate a fixed-height plane from JSON")
    cal.add_argument("profile", type=Path)
    cal.add_argument("--layers", action="store_true", help="validate all fixed-camera planes")
    seq = commands.add_parser(
        "sequence", help="rescan after each move in simulation or photo replay"
    )
    seq.add_argument("scenario", type=Path, help="scene or annotated frames JSON")
    seq.add_argument("--calibration", type=Path, required=True, help="layered calibration JSON")
    seq.add_argument("--prompt", required=True)
    seq.add_argument("--advice", type=Path, help="previous plan JSON for the first photo only")
    seq.add_argument("--max-steps", type=int, default=32, help="includes temporary placements")
    seq.add_argument("--interactive", action="store_true", help="review between verified steps")
    seq.add_argument("--change-after", type=int, help="replace instructions after N verified steps")
    seq.add_argument("--change", help="replacement instruction for remaining objects")
    sort = commands.add_parser("plan", help="plan one or more bin assignments, simulation only")
    sort.add_argument("image", type=Path)
    sort.add_argument("--prompt", required=True)
    sort.add_argument(
        "--stacked", action="store_true", help="review possible occlusions, never move"
    )
    sort.add_argument("--simulate", action="store_true")
    sort.add_argument("--calibration", type=Path, help="table JSON, only used for simulation")
    for sub in (sort, seq):
        sub.add_argument("--fault", choices=FAULTS, default="none")
        sub.add_argument("--fault-at", type=int, default=1, help="one-based simulated step")
    verify = commands.add_parser("verify", help="review two frames from a fixed camera")
    verify.add_argument("before", type=Path)
    verify.add_argument("after", type=Path)
    verify.add_argument("--target-id", required=True, type=int, help="ID in BEFORE only")
    verify.add_argument(
        "--bin-roi",
        type=int,
        nargs=4,
        metavar=("X1", "Y1", "X2", "Y2"),
        help="expected destination rectangle in pixels",
    )
    for sub in (sort, verify):
        api_options(sub)
        sub.add_argument(
            "--backend",
            choices=["local", "auto", "openai"],
            default="local",
            help="auto and openai may send candidate crops to your gateway",
        )
        sub.add_argument(
            "--refresh", action="store_true", help="bypass the structured response cache"
        )


def _review_step(step, obs):
    labels = "，".join(f"#{c.id} {c.label}（第{c.level}层）" for c in obs.blocks)
    print(f"第 {step} 步已核对，当前桌面有 {labels}", file=sys.stderr)
    print("回车继续，输入新指令替换剩余任务，或输入 q 暂停。", file=sys.stderr)
    try:
        return _read_instruction()
    except (EOFError, KeyboardInterrupt):
        return "q"


def run_sequence(args):
    if (args.change_after is None) != (args.change is None):
        raise ValueError("Use --change-after and --change together.")
    callback = _review_step if args.interactive else None
    if args.change_after is not None:
        if (
            args.interactive
            or not args.change.strip()
            or not 1 <= args.change_after <= args.max_steps
        ):
            raise ValueError("Supply a valid change step and prompt, without --interactive.")

        def callback(step, obs):
            return args.change if step == args.change_after else ""

    report = sequence(
        Scenario.read(args.scenario),
        Layers.read(args.calibration),
        args.prompt,
        data=args.data,
        advice=args.advice,
        max_steps=args.max_steps,
        fault=args.fault,
        fault_at=args.fault_at,
        after_step=callback,
    )
    report["profile"] = args.calibration.name
    return report, f"{args.scenario.stem}.sequence.json"


def run_task(args):
    if args.command == "calibrate":
        calibration = Layers.read(args.profile) if args.layers else Calibration.read(args.profile)
        return {"dry_run": True, **calibration.report()}, "calibration.json"
    if args.command == "sequence":
        return run_sequence(args)
    detector = Detector(sorted(args.data.glob("*_empty.jpg")))
    options = dict(
        backend=args.backend, refresh=args.refresh, get_settings=lambda: settings_for(args)
    )
    if args.command == "verify":
        before, after = load_rgb(args.before), load_rgb(args.after)
        result = compare(
            before,
            after,
            detector.detect(before),
            detector.detect(after),
            args.target_id,
            bin_roi=args.bin_roi,
            **options,
        )
        return {
            "dry_run": True,
            "before": args.before.name,
            "after": args.after.name,
            "target_id": args.target_id,
            "bin_roi": args.bin_roi,
            **result,
        }, f"{args.before.stem}-{args.after.stem}.verify.json"
    if not args.simulate and (args.calibration or args.fault != "none" or args.fault_at != 1):
        raise ValueError("Calibration and fault options require --simulate.")
    calibration = Calibration.read(args.calibration) if args.calibration else None
    frame = load_rgb(args.image)
    if calibration and calibration.table.image_size != frame.shape[1::-1]:
        raise ValueError("Calibration and image size differ.")
    scene = detector.detect(frame)
    labels = {}
    if scene.cubes and args.backend != "openai":
        try:
            refs = gallery(args.data, detector, exclude=args.image)
            labels = classify(frame, scene, refs, conservative=True)
        except (ValueError, OSError):
            labels = {}
    task = plan(frame, scene, args.prompt, labels, stacked=args.stacked, **options)
    report = {
        "image": args.image.name,
        "dry_run": True,
        "backend": args.backend,
        **asdict(scene),
        "local_labels": labels,
        **task,
    }
    if args.simulate:
        report["simulation"] = simulate(
            task, scene, calibration=calibration, fault=args.fault, fault_at=args.fault_at
        )
        if calibration:
            report["simulation"]["profile"] = args.calibration.name
            report["simulation"]["max_check_error_mm"] = calibration.check_error_mm
        if args.fault != "none":
            report["simulation"]["injected"] = {"fault": args.fault, "step": args.fault_at}
    return report, f"{args.image.stem}.plan.json"


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="python -m team", description="TEAM · tabletop vision (dry run only)"
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="course image directory")
    parser.add_argument("--out", type=Path, default=ROOT / "out")
    commands = parser.add_subparsers(dest="command", required=True)
    task_commands(commands)
    hand_commands(commands)
    commands.add_parser("evaluate", help="score counts without sending data anywhere")
    check = commands.add_parser(
        "api-check", help="list gateway models and optionally test synthetic images"
    )
    api_options(check)
    probe = check.add_mutually_exclusive_group()
    probe.add_argument(
        "--config-only", action="store_true", help="check settings locally, no API traffic"
    )
    probe.add_argument(
        "--vision", action="store_true", help="also run one billable synthetic vision test"
    )
    show = commands.add_parser("inspect", help="detect and optionally select cube IDs")
    api_options(show)
    show.add_argument(
        "--refresh", action="store_true", help="skip cached selections for this request"
    )
    show.add_argument("image", type=Path)
    show.add_argument(
        "--backend",
        choices=["auto", "local", "geometry", "openai"],
        default="auto",
        help="auto resolves known labels locally and may send crops and prompt to the API",
    )
    show.add_argument("--prompt", help="local label or natural language for OpenAI")
    show.add_argument("--bin", choices=["A", "B", "C", "D"], help="dry-run destination only")
    args = parser.parse_args()
    if args.command == "inspect":
        if args.prompt is not None and not args.prompt.strip():
            parser.error("Empty prompt")
        if args.backend == "openai" and not args.prompt:
            parser.error("OpenAI requires --prompt")
        if args.prompt and args.backend == "geometry":
            parser.error("Geometry only supports detection")
        if args.bin and not args.prompt:
            parser.error("--bin requires --prompt")
    try:
        if args.command == "api-check":
            settings = settings_for(args)
            if args.config_only:
                issues = settings.issues()
                print(
                    json.dumps(
                        {
                            "model": settings.model,
                            "mode": settings.mode,
                            "format": settings.format,
                            "configured": not issues,
                            "issues": issues,
                        },
                        indent=2,
                    )
                )
                return int(bool(issues))
            result = check_api(settings, args.vision)
            print(json.dumps(result, indent=2, ensure_ascii=False))
            ok = result["vision_ok"] if args.vision else result["model_listed"]
            return 0 if ok else 1
        if args.command in {"hand-model", "handover"}:
            result, filename = run_hand(args)
            dest = args.out / filename
        elif args.command in {"plan", "calibrate", "verify", "sequence"}:
            result, filename = run_task(args)
            dest = args.out / filename
        elif args.command == "evaluate":
            result = evaluate(args.data)
            dest = args.out / "counts.json"
        else:
            result = inspect_scene(args)
            dest = args.out / f"{args.image.stem}.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        summary = {k: v for k, v in result.items() if k not in {"rows", "observations", "trace"}}
        if args.command == "handover":
            summary["actions"] = [
                {k: v for k, v in action.items() if k != "path"} for action in result["actions"]
            ]
            summary["cancellations"] = [
                t["reason"] for t in result["trace"] if t["event"] == "canceled"
            ]
        if args.command == "sequence":
            summary["actions"] = [
                {
                    k: v
                    for k, v in action.items()
                    if k in {"step", "label", "level", "destination", "status"}
                }
                for action in result["actions"]
            ]
        if "simulation" in summary:
            summary["simulation"] = {k: v for k, v in summary["simulation"].items() if k != "trace"}
        print(json.dumps({**summary, "report": str(dest)}, ensure_ascii=False, indent=2))
        return 1 if result.get("errors") else 0
    except (ValueError, OSError, cv2.error) as exc:
        print(f"TEAM: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Closed-loop tabletop sorting in simulation or from reviewed fixed-camera photographs."""

from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path

from .feedback import destination_check
from .goals import Goal, Reveal, bind, identify_revealed, newly_visible
from .layers import Layers, Pause
from .observations import (
    Block,
    Observation,
    Photos,
    Scenario,
    VirtualBoard,
    blockers,
    check_scene,
    reconcile,
)
from .simulation import FAULTS, dry_transfer, waypoints

NewInstruction = Callable[[int, Observation], str]


def _free_slot(obs: Observation, rig: Layers):
    for pixel in rig.table.buffers_px:
        xyz = rig.planes[0].pickup(pixel)
        if all(
            max(abs(xyz[k] - c.xyz[k]) for k in (0, 1))
            >= rig.table.cube_mm + rig.table.max_error_mm
            for c in obs.blocks
        ):
            return pixel
    raise Pause("no_free_buffer")


def _next_move(goal: Goal, obs: Observation, rig: Layers):
    target = next((c for c in obs.blocks if c.track == goal.track), None)
    if target is None:
        raise Pause("target_lost")
    above = blockers(target, obs.blocks, rig.table.cube_mm)
    if above:
        return above[0], _free_slot(obs, rig)
    if isinstance(goal, Reveal):
        return target, _free_slot(obs, rig)
    return target, None


def _check_bin(before: Observation, after: Observation, moved: Block, dest: str):
    roi = before.shot.bin_rois.get(dest)
    if roi is None:
        raise Pause("source_empty_only")
    target = next(c for c in before.scene.cubes if c.id == moved.id)
    match = destination_check(before.frame, after.frame, target, roi)
    if not match["new_match"]:
        raise Pause("bin_unconfirmed")
    return match


def _snapshot(obs: Observation):
    return {
        "image": obs.shot.image if obs.shot else None,
        "blocks": [asdict(c) for c in obs.blocks],
    }


def _goals(prompt, obs, rig, advice=None):
    goals, rest = bind(prompt, obs, rig.table.cube_mm, advice)
    required = {g.destination for g in goals}
    if rest:
        required.add(rest)
    if required.difference(rig.table.bins_mm):
        raise Pause("uncalibrated_destination")
    return goals, rest


def sequence(
    source: Scenario,
    rig: Layers,
    prompt: str,
    *,
    data: Path | None = None,
    advice: Path | None = None,
    max_steps: int = 32,
    fault: str = "none",
    fault_at: int = 1,
    after_step: NewInstruction | None = None,
):
    """Only the current observation can supply a pose. Never queue a second motion."""
    if max_steps < 1 or fault not in FAULTS or not 1 <= fault_at <= max_steps:
        raise ValueError("Invalid action budget or injected fault.")
    if bool(source.objects) == bool(source.frames):
        raise ValueError("Choose either a virtual scene or photographs.")
    if source.frames and (data is None or fault != "none"):
        raise ValueError("Photo replay needs a data directory and cannot inject simulated faults.")
    if source.objects and advice:
        raise ValueError("A plan report requires the matching camera frame.")
    photos = Photos(data, rig) if source.frames else None
    board = VirtualBoard(source.objects, rig) if not photos else None
    actions = []
    observations = []
    trace = []
    bins = {d: [] for d in "ABCD"}
    instructions = [{"after": 0, "prompt": prompt}]
    report = {
        "dry_run": True,
        "mode": "photo_replay" if photos else "simulation",
        "api": {"requests": 0},
        "advice": advice.name if advice else None,
        "instructions": instructions,
        "auto_retry": False,
        "verified_count": 0,
        "bins": bins,
        "actions": actions,
        "observations": observations,
        "trace": trace,
    }
    goals = []
    try:
        obs = photos.read(source.frames[0]) if photos else board.observe()
        check_scene(obs.blocks, rig.table.cube_mm)
        obs = replace(obs, blocks=[replace(c, track=c.id) for c in obs.blocks])
        observations.append(_snapshot(obs))
        highest = max((c.track for c in obs.blocks), default=0)
        goals, rest = _goals(prompt, obs, rig, advice)
        while goals:
            n = len(actions) + 1
            if n > max_steps:
                raise Pause("step_limit")
            goal = goals[0]
            moved, buffer = _next_move(goal, obs, rig)
            dest = "buffer" if buffer else goal.destination
            drop = rig.planes[0].pickup(buffer) if buffer else rig.table.bins_mm[dest]
            action = {
                "step": n,
                "target_track": goal.track,
                "track": moved.track,
                "frame_id": moved.id,
                "label": moved.label,
                "level": moved.level,
                "pick_mm": moved.xyz,
                "destination": dest,
                "drop_mm": drop,
            }
            if buffer:
                action["buffer_px"] = buffer
                if isinstance(goal, Reveal):
                    action["look_for"] = goal.lower_query
            if photos and n >= len(source.frames):
                report.update(status="awaiting_observation", next_action=action)
                break
            actions.append(action)
            if n == fault_at and fault != "none":
                report["injected"] = {"fault": fault, "step": n}
            points = waypoints(moved.xyz, drop, rig.table.travel_z_mm)
            events, _, failure = dry_transfer(
                n,
                moved.id,
                dest,
                points,
                fault if n == fault_at else "none",
                orientation=rig.table.orientation_deg,
            )
            trace.extend(events)
            if failure:
                raise Pause(failure)
            trace.append({"step": n, "event": "rescan"})
            fresh = photos.read(source.frames[n]) if photos else board.transfer(moved, buffer)
            fresh = reconcile(obs, fresh, moved, buffer, rig, next_id=highest + 1)
            if not buffer:
                if photos:
                    action["bin_match"] = _check_bin(obs, fresh, moved, dest)
                bins[dest].append(moved.track)
                goals.pop(0)
            obs = fresh
            observations.append(_snapshot(obs))
            action["status"] = "verified"
            report["verified_count"] = n
            if isinstance(goal, Reveal) and goal.track == moved.track:
                goals[0] = identify_revealed(goal, moved, fresh, rig.table.cube_mm, highest)
            goals.extend(
                newly_visible(
                    instructions[-1]["prompt"], fresh, goals, highest, rest, rig.table.cube_mm
                )
            )
            highest = max([highest] + [c.track for c in fresh.blocks])
            if after_step and obs.blocks:
                change = after_step(n, obs).strip()
                if change.lower() in {"q", "stop", "停止"}:
                    raise Pause("operator_stop")
                if change:
                    instructions.append({"after": n, "prompt": change})
                    goals = []  # an invalid replacement must not resume the old plan
                    try:
                        goals, rest = _goals(change, obs, rig)
                    except ValueError as exc:
                        raise Pause("invalid_replacement") from exc
        else:
            report["status"] = "completed"
            trace.append({"event": "return_home"})
    except Pause as exc:
        if actions and "status" not in actions[-1]:
            actions[-1]["status"] = "unverified"
        report.update(status="paused", reason=str(exc))
        trace.append({"event": "pause", "reason": str(exc)})
    report["pending"] = [asdict(g) for g in goals]
    return report

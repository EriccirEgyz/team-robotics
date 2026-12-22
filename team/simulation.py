"""Simulation only. There is no serial connection or physical motion in this module."""

from .feedback import verdict


def _prepare(plan, scene, calibration):
    objects = {c.id: c for c in scene.cubes}
    prepared = []
    seen = set()
    for step in plan["steps"]:
        target = step["target_id"]
        dest = step["destination"]
        if (
            target in seen
            or target not in objects
            or dest not in {"A", "B", "C", "D"}
            or tuple(step["center_px"]) != objects[target].center
        ):
            raise ValueError("Invalid or stale assignment.")
        seen.add(target)
        points = {}
        if calibration:
            table = calibration.table
            if dest not in table.bins_mm:
                raise ValueError(f"Missing drop point for bin {dest}.")
            pick = calibration.pickup(objects[target].center)
            drop = list(table.bins_mm[dest])
            points = {
                "above_source": [*pick[:2], table.travel_z_mm],
                "lower_to_pick": pick,
                "lift": [*pick[:2], table.travel_z_mm],
                "above_bin": [*drop[:2], table.travel_z_mm],
                "lower_to_drop": drop,
                "retreat": [*drop[:2], table.travel_z_mm],
            }
        prepared.append((target, dest, points))
    return prepared


def simulate(plan, scene, *, calibration=None, fault="none", fault_at=1):
    """Apply only validated, single-layer tasks to a virtual board. Stop on the first fault."""
    if (
        plan["status"] != "ready"
        or not plan["steps"]
        or plan.get("stack_check")
        or plan.get("above")
        or plan.get("uncertain_ids")
    ):
        return {"status": "blocked", "reason": plan["status"], "trace": []}
    prepared = _prepare(plan, scene, calibration)
    if not 1 <= fault_at <= len(prepared) or fault not in (
        "none",
        "miss",
        "shift",
        "misplace",
        "timeout",
    ):
        raise ValueError("Invalid fault or step number.")
    source = {c.id for c in scene.cubes}
    bins = {d: [] for d in "ABCD"}
    trace = []
    verified = 0
    for n, (target, dest, points) in enumerate(prepared, 1):
        injected = fault if n == fault_at else "none"

        def event(name, n=n, target=target, points=points):
            record = {"step": n, "target_id": target, "event": name}
            if name in points:
                record["xyz_mm"] = points[name]
            trace.append(record)

        event("check_scene")
        if injected == "shift":
            feedback = verdict("displaced_or_replaced")
        else:
            event("above_source")
            if injected == "timeout":
                feedback = verdict("timeout")
            else:
                event("lower_to_pick")
                event("suction_on")
                if injected != "miss":
                    source.remove(target)
                event("lift")
                event("check_pick")
                if target in source:
                    event("suction_off")
                    feedback = verdict("source_occupied")
                else:
                    event("above_bin")
                    event("lower_to_drop")
                    event("suction_off")
                    actual = dest if injected != "misplace" else ("A" if dest != "A" else "B")
                    bins[actual].append(target)
                    event("retreat")
                    event("check_bin")
                    feedback = verdict(
                        "placement_visible" if target in bins[dest] else "bin_unconfirmed"
                    )
        trace.append({"step": n, "target_id": target, "destination": dest, **feedback})
        if feedback["status"] != "verified":
            break
        verified += 1
    completed = verified == len(prepared)
    if completed:
        trace.append({"event": "return_home"})
    return {
        "status": "completed" if completed else "paused",
        "verified_count": verified,
        "mode": "calibrated_simulation" if calibration else "symbolic_simulation",
        "remaining_ids": sorted(source),
        "bins": bins,
        "trace": trace,
    }

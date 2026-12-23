"""Simulation only. There is no serial connection or physical motion in this module."""

from .feedback import verdict

FAULTS = ("none", "miss", "shift", "misplace", "timeout")


def waypoints(pick, drop, travel_z):
    return {
        "above_source": [*pick[:2], travel_z],
        "lower_to_pick": list(pick),
        "lift": [*pick[:2], travel_z],
        "above_bin": [*drop[:2], travel_z],
        "lower_to_drop": list(drop),
        "retreat": [*drop[:2], travel_z],
    }


def dry_transfer(step, target, dest, points, fault, *, orientation=None, received=False):
    """Record expected motion, without claiming any camera confirmation."""
    trace = []

    def event(name):
        record = {"step": step, "target_id": target, "event": name}
        if name in points:
            record["xyz_mm"] = points[name]
            if orientation is not None:
                record["rxyz_deg"] = list(orientation)
        trace.append(record)

    if received:
        # The receiver stayed parked throughout the offer. Do not approach the hand.
        event("simulated_receive")
    else:
        event("check_scene")
        if fault == "shift":
            return trace, None, "displaced_or_replaced"
        event("above_source")
        if fault == "timeout":
            return trace, None, "timeout"
        event("lower_to_pick")
        event("suction_on")
    event("lift")
    event("check_pick")
    if fault == "miss":
        event("suction_off")
        return trace, None, "source_occupied"
    event("above_bin")
    event("lower_to_drop")
    event("suction_off")
    event("retreat")
    event("check_bin")
    if fault == "misplace":
        return trace, ("A" if dest != "A" else "B"), "bin_unconfirmed"
    return trace, dest, None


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
            points = waypoints(pick, drop, table.travel_z_mm)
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
    if not 1 <= fault_at <= len(prepared) or fault not in FAULTS:
        raise ValueError("Invalid fault or step number.")
    source = {c.id for c in scene.cubes}
    bins = {d: [] for d in "ABCD"}
    trace = []
    verified = 0
    for n, (target, dest, points) in enumerate(prepared, 1):
        injected = fault if n == fault_at else "none"

        events, actual, failure = dry_transfer(n, target, dest, points, injected)
        trace.extend(events)
        if actual is not None:
            source.remove(target)
            bins[actual].append(target)
        feedback = verdict(failure or "placement_visible")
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

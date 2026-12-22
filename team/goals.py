"""Bind intent once, then locate the same physical objects in each subsequent view."""

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from .grounding import is_label
from .layers import Pause
from .observations import Block, Observation, blockers, overlap
from .planning import Above, Proposal, Task, is_remainder, parse_tasks, resolve

_UNDER = re.compile(
    r"被(.+?)(?:压住|挡住|盖住|遮挡|压在下面)(?:一部分)?的(.+)|(.+?)(?:下面|下方|底下)的(.+)"
)
_LEVEL = re.compile(r"(?:(?:第)?([一二三四五六七八九1-9])层|底层|最下层|最上层|顶层)的?(.+)")


@dataclass(frozen=True)
class Goal:
    track: int
    destination: str


@dataclass(frozen=True)
class Reveal(Goal):
    """Track identifies the visible cover. Only a later frame can identify the target."""

    lower_query: str


def _under(query: str):
    relation = _UNDER.fullmatch(query)
    if relation:
        return tuple(v for v in relation.groups() if v is not None)
    return None


def _probe(task: Task, obs: Observation):
    relation = _under(task.query)
    if not relation or task.plural:
        return None
    upper, lower = relation
    if not is_label(lower) or not is_label(upper):
        return None
    labels = {c.id: c.label for c in obs.blocks}
    cover = resolve(Task(upper, task.destination, False), obs.spatial_scene(), labels)
    if cover is None or cover.status == "not_found":
        return None
    if cover.status != "matched" or len(cover.ids) != 1:
        raise Pause("ambiguous")
    block = next(c for c in obs.blocks if c.id == cover.ids[0])
    if block.hidden_support:
        return Reveal(block.track, task.destination, lower)
    return None


def identify_revealed(goal: Reveal, moved: Block, fresh: Observation, width: float, highest: int):
    eligible = [
        c
        for c in fresh.blocks
        if c.track > highest and c.level == moved.level - 1 and overlap(c, moved, width)
    ]
    ids = _select(Task(goal.lower_query, goal.destination, False), Observation(eligible), width)
    if not ids:
        raise Pause("revealed_target_mismatch")
    if len(ids) != 1:
        raise Pause("ambiguous")
    return Goal(next(c.track for c in eligible if c.id == ids[0]), goal.destination)


def _select(task: Task, obs: Observation, width: float):
    labels = {c.id: c.label for c in obs.blocks}
    scene = obs.spatial_scene()

    def candidates(query):
        result = resolve(Task(query, task.destination, True), scene, labels)
        if result is None:
            return None
        if result.status == "ambiguous":
            raise Pause("ambiguous")
        return result.ids

    relation = _under(task.query)
    if relation:
        upper, lower = relation
        above, below = candidates(upper), candidates(lower)
        if above is None or below is None:
            return None
        return [
            c.id
            for c in obs.blocks
            if c.id in below and any(b.id in above for b in blockers(c, obs.blocks, width))
        ]
    layer = _LEVEL.fullmatch(task.query)
    if layer:
        indices = candidates(layer[2])
        if indices is None:
            return None
        if layer[1]:
            level = (
                int(layer[1]) if layer[1].isdigit() else "一二三四五六七八九".index(layer[1]) + 1
            )
        else:
            level = (
                max(c.level for c in obs.blocks) if task.query.startswith(("顶层", "最上层")) else 1
            )
        return [c.id for c in obs.blocks if c.id in indices and c.level == level]
    return candidates(task.query)


def _advice(path: Path, obs: Observation, tasks: list[Task], width: float, remainder: Task | None):
    """A plan can suggest targets, never destinations, heights, permissions or poses."""
    doc = json.loads(path.read_bytes())
    if (
        not obs.shot
        or not obs.scene
        or not isinstance(doc, dict)
        or doc.get("image") != obs.shot.image
        or doc.get("cubes")
        != [{"id": c.id, "center": list(c.center), "bbox": list(c.bbox)} for c in obs.scene.cubes]
    ):
        raise ValueError("Plan report and first camera observation differ.")
    groups = doc.get("groups")
    # A ready single-frame plan may include a locally computed remainder. Discard
    # those IDs and recompute membership from the current observation.
    if (
        remainder
        and isinstance(groups, list)
        and len(groups) == len(tasks) + 1
        and isinstance(groups[-1], dict)
        and all(groups[-1].get(k) == v for k, v in asdict(remainder).items())
    ):
        groups = groups[:-1]
    if not isinstance(groups, list) or len(groups) != len(tasks):
        raise ValueError("Plan report and task count differ.")
    choices = []
    for task, g in zip(tasks, groups, strict=True):
        if not isinstance(g, dict) or any(g.get(k) != v for k, v in asdict(task).items()):
            raise ValueError("Plan report does not match the requested instruction.")
        choices.append({"status": g.get("status"), "ids": g.get("ids")})
    proposal = Proposal.model_validate(
        {
            "selections": choices,
            "above": doc.get("above", []),
            "uncertain_ids": doc.get("uncertain_ids", []),
        }
    )
    proposal.check(obs.scene, tasks)
    relations = [
        Above(upper=b.id, lower=c.id) for c in obs.blocks for b in blockers(c, obs.blocks, width)
    ]
    if any(edge not in relations for edge in proposal.above):
        raise Pause("advice_layer_conflict")
    if any(i not in {edge.lower for edge in relations} for i in proposal.uncertain_ids):
        raise Pause("unverified_identity")
    return proposal.selections


def bind(prompt: str, obs: Observation, width: float, advice: Path | None = None):
    tasks = parse_tasks(prompt)
    by_id = {c.id: c for c in obs.blocks}
    if not by_id:
        raise Pause("empty_scene")
    remainder = tasks.pop() if is_remainder(tasks[-1]) else None
    rest = remainder.destination if remainder else None
    answers = _advice(advice, obs, tasks, width, remainder) if advice else None
    goals = []
    assigned = set()
    for i, task in enumerate(tasks):
        ids = _select(task, obs, width)
        if answers:
            choice = answers[i]
            if choice.status != "matched":
                raise Pause(choice.status)
            if ids is not None and set(ids) != set(choice.ids):
                raise Pause("advice_target_conflict")
            ids = choice.ids
        if ids is None:
            raise Pause("needs_semantic_plan")
        if not ids:
            # Only a named, measured cover permits an exploratory placement.
            if i == 0 and not answers and (probe := _probe(task, obs)):
                goals.append(probe)
                continue
            raise Pause("not_found")
        if len(ids) > 1 and not task.plural:
            raise Pause("ambiguous")
        if assigned.intersection(ids):
            raise Pause("conflict")
        assigned.update(ids)
        goals.extend(Goal(by_id[key].track, task.destination) for key in ids)
    if rest:
        goals.extend(Goal(c.track, rest) for c in obs.blocks if c.id not in assigned)
    return goals, rest


def newly_visible(
    prompt: str, obs: Observation, goals: list[Goal], highest: int, rest: str | None, width: float
):
    """Apply plural categories before the catch-all, without retargeting a singular goal."""
    assigned = {g.track for g in goals}
    extra = [c for c in obs.blocks if c.track > highest and c.track not in assigned]
    if not extra:
        return []
    destinations = {}
    for task in parse_tasks(prompt):
        if not task.plural or is_remainder(task):
            continue
        ids = _select(task, obs, width)
        if ids is None:
            raise Pause("needs_semantic_plan")
        for c in extra:
            if c.id in ids:
                if c.track in destinations:
                    raise Pause("conflict")
                destinations[c.track] = task.destination
    return [Goal(c.track, dest) for c in extra if (dest := destinations.get(c.track, rest))]

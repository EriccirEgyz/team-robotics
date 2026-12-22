"""Bounded, typed model requests shared by planning and post-action review."""

import hashlib
import json
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ConfigDict, ValidationError

from .config import ROOT, Settings
from .gateway import Usage, api_client, generate

T = TypeVar("T", bound=BaseModel)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


def ask(
    schema: type[T],
    instruction: str,
    prompt: str,
    crops: list[tuple[str, str]],
    settings: Settings,
    *,
    validate=None,
    refresh: bool = False,
    cache_dir: Path = ROOT / ".cache" / "tasks",
) -> tuple[T, dict]:
    """One structured query, rechecking scene constraints even on cache hits."""
    settings.validate()
    rules = schema.model_json_schema()
    signature = [
        settings.base_url,
        settings.model,
        settings.mode,
        settings.format,
        instruction,
        prompt,
        rules,
        crops,
    ]
    path = cache_dir / (hashlib.sha256(json.dumps(signature).encode()).hexdigest() + ".json")
    usage = Usage()
    if not refresh and path.is_file():
        try:
            parsed = schema.model_validate_json(path.read_bytes())
            if validate:
                validate(parsed)
        except (OSError, ValueError):
            pass
        else:
            usage.cache_hit = True
            return parsed, {"model": settings.model, **usage.report()}

    if settings.format != "json_schema":
        instruction += "\nOutput only JSON following " + json.dumps(rules)
    with api_client(settings) as client:
        reply = generate(
            client,
            mode=settings.mode,
            output_format=settings.format,
            model=settings.model,
            instructions=instruction,
            prompt=prompt,
            crops=crops,
            schema=rules,
            usage=usage,
        )
    try:
        parsed = schema.model_validate_json(reply)
    except ValidationError:
        raise ValueError(f"Invalid {schema.__name__} response. No action taken.") from None
    if validate:
        validate(parsed)
    try:
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(parsed.model_dump_json(), encoding="utf-8")
    except OSError:
        pass
    return parsed, {"model": settings.model, **usage.report()}

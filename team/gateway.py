"""OpenAI-compatible transport. Requests are bounded and never switch providers."""

from contextlib import contextmanager
from dataclasses import asdict, dataclass

import httpx2
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI, OpenAIError

from .config import DEFAULT_MODEL, Settings


@dataclass
class Usage:
    requests: int = 0
    endpoint: str | None = None
    reported_model: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_hit: bool = False

    def report(self) -> dict:
        return asdict(self)


def _endpoint_missing(exc: APIStatusError) -> bool:
    # Some relays return 404 for a missing model. Trying another route won't fix that.
    description = f"{exc.code} {exc.body}".lower()
    if any(word in description for word in ("model", "deployment", "模型")):
        return False
    return exc.status_code in (404, 405, 501) or (
        exc.status_code == 400
        and any(
            word in description
            for word in ("unsupported endpoint", "unknown endpoint", "invalid url")
        )
    )


def _status_message(exc: APIStatusError) -> str:
    tips = {
        400: "Check model, image support and TEAM_API_FORMAT.",
        401: "Check OPENAI_API_KEY.",
        403: "Check your permissions for this model and gateway.",
        404: "Check OPENAI_BASE_URL, TEAM_API_MODE and OPENAI_MODEL.",
        405: "Check TEAM_API_MODE.",
        422: "Check the requested image and JSON format.",
        429: "Rate limit or quota exceeded. No retry was made.",
    }
    return f"Gateway HTTP {exc.status_code}. " + tips.get(exc.status_code, "Check the gateway.")


@contextmanager
def api_client(settings: Settings, *, transport=None):
    settings.validate()
    try:
        with OpenAI(
            api_key=settings.key,
            base_url=settings.base_url,
            timeout=settings.timeout,
            max_retries=0,
            http_client=httpx2.Client(transport=transport, follow_redirects=False),
        ) as client:
            yield client
    except APIStatusError as exc:
        raise ValueError(_status_message(exc)) from None
    except APITimeoutError:
        raise ValueError("Gateway timed out. No retry was made.") from None
    except (APIConnectionError, httpx2.HTTPError):
        raise ValueError("Gateway connection failed. Check network and TLS.") from None
    except OpenAIError:
        raise ValueError("Gateway did not return a usable OpenAI response.") from None


def list_models(client, model: str, *, optional: bool = False) -> dict:
    try:
        page = client.models.list()
    except APIStatusError as exc:
        if optional and exc.status_code in (404, 405, 501):
            return {"models": None, "model_listed": None, "list_status": exc.status_code}
        raise
    items = getattr(page, "data", None)
    if not isinstance(items, list):
        raise ValueError("Invalid /models reply. Check the API path, including /v1.")
    names = sorted({item.id for item in items if isinstance(getattr(item, "id", None), str)})
    return {"models": names, "model_listed": model in names, "list_status": 200}


def _generate(client, endpoint, model, instructions, prompt, crops, schema, output_format):
    responses = endpoint == "responses"
    text_key = "input_text" if responses else "text"
    content = [{"type": text_key, "text": prompt}]
    for caption, url in crops:
        content.append({"type": text_key, "text": caption})
        image = {"url": url, "detail": "high"}
        content.append(
            {"type": "input_image", "image_url": url, "detail": "high"}
            if responses
            else {"type": "image_url", "image_url": image}
        )
    options = {"model": model, "store": False}
    if model == DEFAULT_MODEL:
        options.update(
            {"reasoning": {"effort": "low"}} if responses else {"reasoning_effort": "low"}
        )
    if output_format != "prompt":
        spec = {"type": output_format}
        if output_format == "json_schema":
            rules = {"name": "selection", "strict": True, "schema": schema}
            spec.update(rules if responses else {"json_schema": rules})
        if responses:
            options["text"] = {"format": spec}
        else:
            options["response_format"] = spec
    user = {"role": "user", "content": content}
    if responses:
        return client.responses.create(
            instructions=instructions, input=[user], max_output_tokens=1024, **options
        )
    return client.chat.completions.create(
        messages=[{"role": "system", "content": instructions}, user],
        max_completion_tokens=1024,
        **options,
    )


def _extract_text(result, usage: Usage) -> str:
    try:
        if usage.endpoint == "responses":
            if result.status != "completed" or any(
                part.type == "refusal"
                for msg in result.output
                if msg.type == "message"
                for part in msg.content
            ):
                raise ValueError("Model refused or did not complete the selection.")
            text = result.output_text
        else:
            choice = result.choices[0]
            if choice.finish_reason != "stop" or getattr(choice.message, "refusal", None):
                raise ValueError("Model refused or did not complete the selection.")
            text = choice.message.content
        usage.reported_model = getattr(result, "model", None)
        tokens = getattr(result, "usage", None)
        usage.input_tokens = getattr(tokens, "input_tokens", getattr(tokens, "prompt_tokens", None))
        usage.output_tokens = getattr(
            tokens, "output_tokens", getattr(tokens, "completion_tokens", None)
        )
    except (AttributeError, IndexError, TypeError):
        raise ValueError("Unexpected gateway response. Check the selected endpoint.") from None
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Empty model response.")
    return text


def generate(client, *, mode, output_format, model, instructions, prompt, crops, schema, usage):
    endpoints = ("responses", "chat") if mode == "auto" else (mode,)
    for endpoint in endpoints:
        usage.endpoint = endpoint
        usage.requests += 1
        try:
            reply = _generate(
                client, endpoint, model, instructions, prompt, crops, schema, output_format
            )
        except APIStatusError as exc:
            if mode == "auto" and endpoint == "responses" and _endpoint_missing(exc):
                continue
            raise
        return _extract_text(reply, usage)
    raise ValueError("No API mode available.")

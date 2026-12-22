"""Read project-scoped API settings only for operations that require a gateway."""

import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = "gpt-6.3-astra"
DEFAULT_BASE = "https://api.openai.com/v1"
MODES = ("auto", "responses", "chat")
FORMATS = ("json_schema", "json_object", "prompt")


def normalize_base(value: str) -> str:
    try:
        url = urlsplit(value.strip())
        host, port = url.hostname, url.port
    except ValueError:
        raise ValueError("Invalid OPENAI_BASE_URL") from None
    if (
        url.scheme not in ("http", "https")
        or not host
        or port == 0
        or url.username is not None
        or url.password is not None
        or url.query
        or url.fragment
        or not value.isascii()
        or any(c.isspace() for c in value)
        or "\\" in value
    ):
        raise ValueError("Use an HTTP(S) API base URL without credentials, query or fragment")
    path = url.path.rstrip("/")
    for endpoint in ("/chat/completions", "/responses", "/models"):
        if path.endswith(endpoint):
            path = path.removesuffix(endpoint).rstrip("/")
            break
    return f"{url.scheme}://{url.netloc}{path or '/v1'}"


@dataclass(frozen=True)
class Settings:
    key: str = field(repr=False)
    base_url: str = DEFAULT_BASE
    model: str = DEFAULT_MODEL
    mode: str = "auto"
    format: str = "json_schema"
    timeout: float = 40.0
    allow_http: bool = False

    @classmethod
    def load(cls, *, model=None, mode=None, output_format=None, path: Path | None = None):
        values = dotenv_values(path or ROOT / ".env", encoding="utf-8-sig", interpolate=False)

        def read(name, default=""):
            return (os.environ.get(name, values.get(name)) or default).strip()

        base = normalize_base(
            os.getenv("OPENAI_BASE_URL") or values.get("OPENAI_BASE_URL") or DEFAULT_BASE
        )
        key = read("OPENAI_API_KEY")
        # Never silently pair an unrelated shell credential with a project gateway.
        env_key, env_base = os.getenv("OPENAI_API_KEY"), os.getenv("OPENAI_BASE_URL")
        if env_key and not env_base and base != DEFAULT_BASE:
            raise ValueError("Set OPENAI_BASE_URL and OPENAI_API_KEY together in the shell or .env")
        if (
            env_base
            and not env_key
            and key
            and base != normalize_base(values.get("OPENAI_BASE_URL") or DEFAULT_BASE)
        ):
            raise ValueError("A different shell gateway requires its own OPENAI_API_KEY")
        try:
            timeout = float(read("TEAM_API_TIMEOUT", "40"))
        except ValueError:
            raise ValueError("TEAM_API_TIMEOUT must be a number of seconds") from None
        return cls(
            key,
            base,
            model or read("OPENAI_MODEL", DEFAULT_MODEL),
            mode or read("TEAM_API_MODE", "auto"),
            output_format or read("TEAM_API_FORMAT", "json_schema"),
            timeout,
            read("TEAM_ALLOW_HTTP").lower() in {"true", "1"},
        )

    def issues(self) -> list[str]:
        issues = []
        if not self.key or not self.key.isascii() or not self.key.isprintable() or " " in self.key:
            issues.append("Set a valid OPENAI_API_KEY in the project's .env or environment")
        if self.mode not in MODES or self.format not in FORMATS:
            issues.append("Invalid TEAM_API_MODE or TEAM_API_FORMAT. See .env.example.")
        if not self.model or not 0 < self.timeout <= 300:
            issues.append("Set a non-empty model and TEAM_API_TIMEOUT between 0 and 300 seconds")
        uri = urlsplit(self.base_url)
        if (
            uri.scheme == "http"
            and uri.hostname not in {"localhost", "127.0.0.1", "::1"}
            and not self.allow_http
        ):
            issues.append("Remote HTTP blocked. Set OPENAI_BASE_URL to a verified HTTPS gateway.")
        return issues

    def validate(self) -> None:
        if issues := self.issues():
            raise ValueError(" ".join(issues))

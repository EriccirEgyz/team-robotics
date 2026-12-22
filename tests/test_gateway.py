"""Exercise the installed SDK against an in-process transport, never a paid endpoint."""

import json
import os
import sys
from base64 import b64decode
from functools import partial
from io import BytesIO

import httpx2
import pytest
from PIL import Image

from team import pipeline
from team.__main__ import main
from team.config import DEFAULT_MODEL, Settings, normalize_base
from team.gateway import api_client
from team.pipeline import check_api


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch):
    for name in list(os.environ):
        if name.startswith(("OPENAI_", "TEAM_")):
            monkeypatch.delenv(name)
    monkeypatch.setenv("OPENAI_API_KEY", "mock-only")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://gateway.invalid")
    monkeypatch.setenv("OPENAI_MODEL", DEFAULT_MODEL)
    monkeypatch.setenv("TEAM_API_MODE", "auto")
    monkeypatch.setenv("TEAM_API_FORMAT", "json_schema")


def test_env_file_and_overrides(tmp_path, monkeypatch):
    path = tmp_path / ".env"
    path.write_text(
        "OPENAI_BASE_URL=https://relay.invalid/\nOPENAI_API_KEY=testing-only\n"
        "OPENAI_MODEL=alias\nTEAM_API_MODE=chat\n",
        encoding="utf-8-sig",
    )
    for name in ("OPENAI_API_KEY", "OPENAI_MODEL", "OPENAI_BASE_URL", "TEAM_API_MODE"):
        monkeypatch.delenv(name)
    settings = Settings.load(path=path)
    assert settings.model == "alias" and settings.mode == "chat"
    assert settings.base_url == "https://relay.invalid/v1"
    assert settings.key == "testing-only" and settings.key not in repr(settings)
    monkeypatch.setenv("OPENAI_MODEL", "other")
    assert Settings.load(path=path).model == "other"
    assert Settings.load(path=path, model="cli", mode="responses").model == "cli"
    monkeypatch.setenv("OPENAI_API_KEY", "wrong-credential")
    with pytest.raises(ValueError, match="together"):
        Settings.load(path=path)
    monkeypatch.delenv("OPENAI_API_KEY")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://different.invalid/v1")
    with pytest.raises(ValueError, match="different"):
        Settings.load(path=path)


def test_config_validation():
    assert normalize_base("https://host.invalid/v1/chat/completions/") == "https://host.invalid/v1"
    assert normalize_base("https://host.invalid/openai/v1/") == "https://host.invalid/openai/v1"
    for url in ("https://a:b@host.invalid", "https://host.invalid?token=x", "ftp://host.invalid"):
        with pytest.raises(ValueError):
            normalize_base(url)
    with pytest.raises(ValueError, match="HTTP blocked"):
        Settings("mock", "http://remote.invalid/v1").validate()
    Settings("mock", "http://127.0.0.1:3000/v1").validate()
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        Settings("").validate()


def mock_gateway(monkeypatch, handler):
    requests = []

    def track(request):
        assert request.url.host == "gateway.invalid"
        assert request.headers["Authorization"] == "Bearer mock-only"
        requests.append(request.url.path)
        return handler(request)

    monkeypatch.setattr(
        pipeline, "api_client", partial(api_client, transport=httpx2.MockTransport(track))
    )
    return requests


def models():
    return httpx2.Response(
        200,
        json={
            "object": "list",
            "data": [{"id": DEFAULT_MODEL, "object": "model", "owned_by": "test", "created": 1}],
        },
    )


def completion(text='{"status":"matched","ids":[2]}', *, stop="stop"):
    return httpx2.Response(
        200,
        json={
            "id": "chatcmpl_local",
            "object": "chat.completion",
            "created": 1,
            "model": DEFAULT_MODEL,
            "choices": [
                {
                    "index": 0,
                    "finish_reason": stop,
                    "message": {"role": "assistant", "content": text},
                }
            ],
            "usage": {"prompt_tokens": 15, "completion_tokens": 6, "total_tokens": 21},
        },
    )


def response():
    return httpx2.Response(
        200,
        json={
            "id": "resp_mock",
            "object": "response",
            "created_at": 0,
            "model": DEFAULT_MODEL,
            "status": "completed",
            "output": [
                {
                    "id": "m1",
                    "type": "message",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "output_text",
                            "annotations": [],
                            "text": '{"status":"matched","ids":[2]}',
                        }
                    ],
                }
            ],
            "usage": {"input_tokens": 12, "output_tokens": 9, "total_tokens": 21},
        },
    )


@pytest.mark.parametrize("mode", ["chat", "responses", "auto"])
def test_gateway_cli_vision(monkeypatch, capsys, mode):
    def handler(req):
        if req.method == "GET":
            return models()
        body = json.loads(req.content)
        assert body["model"] == DEFAULT_MODEL and body["store"] is False
        if req.url.path == "/v1/responses":
            if mode == "auto":
                return httpx2.Response(404, json={"error": {"message": "Unknown endpoint"}})
            assert body["text"]["format"]["strict"] is True
            assert body["max_output_tokens"] == 1024
            content = body["input"][0]["content"]
            urls = [c["image_url"] for c in content if c["type"] == "input_image"]
            reply = response()
        else:
            assert body["response_format"]["json_schema"]["strict"] is True
            assert body["max_completion_tokens"] == 1024
            content = body["messages"][-1]["content"]
            urls = [c["image_url"]["url"] for c in content if c["type"] == "image_url"]
            reply = completion()
        pixels = [
            Image.open(BytesIO(b64decode(url.split(",")[1]))).getpixel((30, 30)) for url in urls
        ]
        assert len(pixels) == 2 and pixels[0][0] > 200 and pixels[1][2] > 200
        return reply

    calls = mock_gateway(monkeypatch, handler)
    monkeypatch.setattr(sys, "argv", ["team", "api-check", "--vision", "--api-mode", mode])
    assert main() == 0
    item = json.loads(capsys.readouterr().out)
    assert item["vision_ok"] and item["model_listed"]
    assert item["api"]["reported_model"] == DEFAULT_MODEL
    assert item["api"]["requests"] == (2 if mode == "auto" else 1)
    assert item["api"]["input_tokens"] + item["api"]["output_tokens"] == 21
    assert calls[0] == "/v1/models" and len(calls) == item["api"]["requests"] + 1


def test_listing_is_not_inference(monkeypatch):
    requests = mock_gateway(monkeypatch, lambda req: models())
    assert check_api(Settings.load(), False)["models"] == [DEFAULT_MODEL]
    assert requests == ["/v1/models"]


def test_config_check_never_contacts_gateway(monkeypatch, capsys):
    requests = mock_gateway(monkeypatch, lambda req: pytest.fail("Unexpected network request"))
    monkeypatch.setattr(sys, "argv", ["team", "api-check", "--config-only"])
    assert main() == 0
    report = capsys.readouterr().out
    assert json.loads(report)["configured"] and "mock-only" not in report
    assert requests == []


@pytest.mark.parametrize("status", [400, 401, 403, 404, 429, 500, 503])
def test_no_retry_on_model_error_auth_quota_or_server_error(monkeypatch, status):
    def handler(req):
        if req.method == "GET":
            return models()
        return httpx2.Response(
            status, json={"error": {"code": "model_not_found", "message": "do not echo"}}
        )

    requests = mock_gateway(monkeypatch, handler)
    with pytest.raises(ValueError, match=f"HTTP {status}") as error:
        check_api(Settings.load(), True)
    assert "do not echo" not in str(error.value)
    assert requests == ["/v1/models", "/v1/responses"]


@pytest.mark.parametrize("bad", ["timeout", "malformed", "bad-id", "length", "redirect"])
def test_no_retry_on_incomplete_or_invalid_response(monkeypatch, bad):
    def handler(req):
        if req.method == "GET":
            return models()
        if bad == "timeout":
            raise httpx2.ReadTimeout("delayed", request=req)
        if bad == "malformed":
            return completion("sensitive junk")
        if bad == "bad-id":
            return completion('{"status":"matched","ids":[8]}')
        if bad == "redirect":
            return httpx2.Response(307, headers={"location": "https://other.invalid/"})
        return completion(stop="length")

    requests = mock_gateway(monkeypatch, handler)
    with pytest.raises(ValueError) as error:
        check_api(Settings.load(mode="chat"), True)
    assert "sensitive junk" not in str(error.value)
    assert requests == ["/v1/models", "/v1/chat/completions"]


@pytest.mark.parametrize("fmt", ["json_object", "prompt"])
def test_legacy_json_compatibility(monkeypatch, fmt):
    def handler(req):
        if req.method == "GET":
            return httpx2.Response(405)
        body = json.loads(req.content)
        if fmt == "json_object":
            assert body["response_format"] == {"type": "json_object"}
        else:
            assert "response_format" not in body
        return completion()

    requests = mock_gateway(monkeypatch, handler)
    report = check_api(Settings.load(mode="chat", output_format=fmt), True)
    assert report["models"] is None and report["vision_ok"]
    assert requests == ["/v1/models", "/v1/chat/completions"]

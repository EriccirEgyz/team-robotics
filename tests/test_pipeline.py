import json
import sys
from functools import partial

import httpx2
import numpy as np
import pytest

from team import __main__ as cli
from team import pipeline
from team.config import Settings
from team.gateway import api_client
from team.grounding import Selection
from team.pipeline import decide, parse_request, preview
from team.vision import Cube, Scene

FRAME = np.zeros((96, 120, 3), dtype=np.uint8)
SCENE = Scene(2, (Cube(1, (25, 40), (10, 25, 40, 55)), Cube(2, (90, 44), (75, 29, 105, 59))))


def forbid(*args, **kwargs):
    pytest.fail("Unexpected remote request")


@pytest.fixture
def run(tmp_path):
    return partial(
        decide,
        backend="auto",
        detector=None,
        image=tmp_path / "query.jpg",
        data=tmp_path,
        cache_dir=tmp_path / "cache",
        get_settings=forbid,
    )


def test_simple_targets_and_missing_inputs_never_use_api(run, monkeypatch):
    assert run(FRAME, SCENE, "").route == "geometry"
    assert run(FRAME, SCENE, "1号方块").selection.ids == [1]
    assert run(FRAME, SCENE, "最右边的方块").selection.ids == [2]
    assert run(FRAME, SCENE, "topmost cube").selection.status == "ambiguous"
    assert run(FRAME, SCENE, "#99").selection.status == "not_found"
    assert run(FRAME, Scene(2, ()), "an unfamiliar object", backend="openai").route == "empty"
    monkeypatch.setattr(pipeline, "gallery", lambda *a, **kw: None)
    monkeypatch.setattr(
        pipeline, "classify", lambda *a, **kw: {1: "apple_greenblock", 2: "apple_redblock"}
    )
    assert run(FRAME, SCENE, "苹果").selection.status == "ambiguous"
    assert run(FRAME, SCENE, "红色方块上的苹果").selection.ids == [2]


def test_previews_only_with_unique_id_and_one_bin():
    assert parse_request("把绿色方块上的苹果放到 B 区", None) == ("绿色方块上的苹果", "B")
    assert parse_request("Put the leftmost cube into bin c", None) == ("the leftmost cube", "C")
    with pytest.raises(ValueError):
        parse_request("把苹果放到A区", "D")
    with pytest.raises(ValueError):
        parse_request("把苹果放到A区或B区", None)
    assert preview(Selection(status="ambiguous", ids=[1]), "A") is None
    assert preview(Selection(status="matched", ids=[1, 2]), "A") is None
    assert preview(Selection(status="matched", ids=[1]), None) is None


def test_cache_revalidates_ids_and_tracks_inputs(run, tmp_path, monkeypatch):
    calls = []

    def answer(*args, **kwargs):
        calls.append(args[2])
        return Selection(status="matched", ids=[2])

    monkeypatch.setattr(pipeline, "match_openai", answer)
    settings = Settings("unused", base_url="https://no-network.invalid/v1")
    monkeypatch.setattr(
        pipeline, "api_client", partial(api_client, transport=httpx2.MockTransport(forbid))
    )
    infer = partial(run, get_settings=lambda: settings)
    prompt = "smallest fruit"
    assert infer(FRAME, SCENE, prompt).route == "openai"
    assert infer(FRAME, SCENE, prompt).api["cache_hit"]
    file = next((tmp_path / "cache").glob("*.json"))
    assert set(json.loads(file.read_bytes())) == {"status", "ids"}
    file.write_text('{"status":"matched","ids":[67]}')
    assert infer(FRAME, SCENE, prompt).route == "openai"
    assert infer(FRAME, SCENE, prompt, refresh=True).route == "openai"
    assert infer(FRAME, SCENE, "different request").route == "openai"
    frame = FRAME.copy()
    frame[40, 25] = 255
    assert infer(frame, SCENE, prompt).route == "openai"
    assert len(calls) == 5
    monkeypatch.setattr(pipeline, "gallery", lambda *a, **kw: None)
    monkeypatch.setattr(pipeline, "classify", lambda *a, **kw: {1: "unknown", 2: "apple_redblock"})
    assert infer(FRAME, SCENE, "苹果").route == "openai"


@pytest.mark.skipif(
    not (cli.DEFAULT_DATA / "049_four.jpg").is_file(), reason="course photos not installed"
)
def test_full_cli_selection_and_cache(tmp_path, monkeypatch, capsys):
    paths = []

    def handler(req):
        paths.append(req.url.path)
        body = json.loads(req.content)
        assert body["model"] == "gpt-6.3-astra"
        assert req.url.host == "local-test.invalid"
        assert req.headers["Authorization"] == "Bearer mock-only"
        content = body["messages"][-1]["content"]
        assert sum(item["type"] == "image_url" for item in content) == 4
        assert "049_four" not in str(content) and "husky" not in str(content)
        return httpx2.Response(
            200,
            json={
                "object": "chat.completion",
                "created": 10,
                "model": body["model"],
                "id": "mock",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": '{"status":"matched","ids":[4]}',
                        },
                    }
                ],
            },
        )

    monkeypatch.setattr(
        pipeline, "api_client", partial(api_client, transport=httpx2.MockTransport(handler))
    )
    monkeypatch.setattr(
        cli,
        "settings_for",
        lambda args: Settings("mock-only", "https://local-test.invalid/v1", mode="chat"),
    )
    monkeypatch.setattr(cli, "decide", partial(decide, cache_dir=tmp_path / "cache"))
    for route in ("openai", "cache"):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "team",
                "--out",
                str(tmp_path),
                "inspect",
                str(cli.DEFAULT_DATA / "049_four.jpg"),
                "--prompt",
                "把印着犬类图案的方块放到 D 区",
            ],
        )
        assert cli.main() == 0
        result = json.loads(capsys.readouterr().out)
        assert result["route"] == route
        assert result["preview"] == {"target_id": 4, "destination": "D"}
        assert result["dry_run"] and len(result["cubes"]) == 4
        assert "mock-only" not in (tmp_path / "049_four.json").read_text(encoding="utf-8")
        assert (tmp_path / "049_four.annotated.jpg").is_file()
    assert paths == ["/v1/chat/completions"]

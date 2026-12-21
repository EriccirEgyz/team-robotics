import json
from unittest.mock import Mock

import httpx2
import numpy as np
import pytest
from openai import OpenAI

from team.__main__ import DEFAULT_DATA, evaluate
from team.grounding import Selection, classify, gallery, match_label, match_openai
from team.vision import Board, Cube, Detector, Scene, _align, boxes, load_rgb

SCENE = Scene(2, (Cube(1, (30, 30), (18, 18, 42, 42)), Cube(2, (72, 60), (60, 48, 84, 72))))
FRAME = np.zeros((96, 96, 3), dtype=np.uint8)


def test_connected_squares_separated_and_numbered():
    mask = np.zeros((120, 180), dtype=bool)
    mask[20:76, 20:76] = True
    mask[20:76, 82:138] = True
    mask[45:49, 76:82] = True
    detections = boxes(mask, Board())
    assert [obj.id for obj in detections] == [1, 2]
    for obj in detections:
        x, y = obj.center
        lft, top, rgt, btm = obj.bbox
        assert lft <= x < rgt and top <= y < btm
    assert detections[0].center[0] < detections[1].center[0]


def test_no_markers_or_wrong_resolution_rejected():
    board = Board()
    blank = np.zeros((238, 240, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="No visible"):
        _align(blank, blank, board)
    with pytest.raises(ValueError, match="Camera profile"):
        board.sample(FRAME)
    with pytest.raises(ValueError, match="empty board"):
        Detector([])


def test_ambiguous_and_missing():
    labels = {1: "apple_greenblock", 2: "apple_redblock"}
    assert match_label("苹果", labels).status == "ambiguous"
    assert match_label("绿色方块上的苹果", labels).ids == [1]
    assert match_label("burger", labels).status == "not_found"
    assert match_label("unknown", {1: "unknown"}).ids == []


@pytest.mark.parametrize(
    ("status", "ids"), [("matched", [7]), ("matched", [1, 1]), ("matched", []), ("not_found", [2])]
)
def test_invalid_model_ids(status, ids):
    with pytest.raises(ValueError):
        Selection(status=status, ids=ids).checked(SCENE)


def test_empty_scene_does_not_send_a_request():
    client = Mock()
    assert match_openai(FRAME, Scene(2, ()), "apple", "model", client).ids == []
    client.responses.parse.assert_not_called()


def test_structured_sdk_request_offline():
    def handle(request):
        body = json.loads(request.content)
        assert request.url.path == "/v1/responses"
        assert body["store"] is False
        assert body["text"]["format"]["type"] == "json_schema"
        content = body["input"][0]["content"]
        assert sum(item["type"] == "input_image" for item in content) == 2
        assert content[2]["image_url"].startswith("data:image/jpeg;base64,")
        return httpx2.Response(
            200,
            json={
                "id": "resp_local",
                "object": "response",
                "status": "completed",
                "created_at": 1,
                "model": "gpt-6.1-terra",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "id": "msg_local",
                        "status": "completed",
                        "content": [
                            {
                                "type": "output_text",
                                "annotations": [],
                                "text": json.dumps({"status": "matched", "ids": [2]}),
                            }
                        ],
                    }
                ],
            },
        )

    with OpenAI(
        api_key="unused",
        base_url="https://mock.invalid/v1",
        http_client=httpx2.Client(transport=httpx2.MockTransport(handle)),
    ) as client:
        choice = match_openai(FRAME, SCENE, "red apple", "gpt-6.1-terra", client)
    assert choice.ids == [2]


@pytest.mark.skipif(
    not (DEFAULT_DATA / "038_two.jpg").is_file(), reason="course photos not installed"
)
def test_course_apples():
    detector = Detector(sorted(DEFAULT_DATA.glob("*_empty.jpg")))
    frame = load_rgb(DEFAULT_DATA / "038_two.jpg")
    labels = classify(frame, detector.detect(frame), gallery(DEFAULT_DATA, detector))
    assert labels == {1: "apple_greenblock", 2: "apple_redblock"}


@pytest.mark.skipif(
    not (DEFAULT_DATA / "056_stacked.jpg").is_file(), reason="course photos not installed"
)
def test_course_counts():
    result = evaluate(DEFAULT_DATA)
    assert result["errors"] == 0
    assert result["count_total"] == result["count_correct"] == 51
    assert result["stacked_unscored"] == 5

"""A saved Responses chat supplies the same images and token IDs as a full replay."""
import base64
import os
from unittest.mock import patch

from cpu_server import EOS, SPECIAL, TMP, Server, run


def picture(red):
    ppm = b"P6\n64 64\n255\n" + bytes([red, 0, 255 - red]) * 4096
    url = "data:image/x-portable-pixmap;base64," + base64.b64encode(ppm).decode()
    return dict(role="user", content=[dict(type="input_image", image_url=url),
                                      dict(type="input_text", text="What color?")])


def test_saved_pictures():
    path = "/v1/responses"
    log = TMP / "pictures"
    special = {"<｜hy_image▁start:opensource｜>": 120118, "<｜hy_image▁end:opensource｜>": 120119,
               "<｜hy_image▁pad:opensource｜>": 120120}
    red, blue = picture(255), picture(0)
    answer = dict(role="assistant", content="ok")
    question = dict(role="user", content="Compare them.")
    with patch.dict(os.environ, FAKE_PICTURES=str(log)), patch.dict(SPECIAL, special), Server([*b"ok", EOS]) as s:
        def ask(items, previous=None, stream=False, tools=False):
            log.write_text("")
            body = dict(input=items, reasoning_effort="no_think", temperature=0)
            if previous:
                body["previous_response_id"] = previous
            if tools:
                body["tools"] = [dict(type="function", name="look", parameters=dict(type="object"))]
            reply = s.stream(path, body)[-1]["response"] if stream else s.post(path, body)
            return reply["id"], (s.prompts_file.read_text().splitlines()[-1], log.read_text().split())

        for stream, tools in [(False, False), (True, False), (False, True), (True, True)]:
            first, (_, pixels) = ask([red], stream=stream, tools=tools)
            assert len(pixels) == 2
            _, text = ask([question], first)
            assert text == ask([red, answer, question])[1]
            second, both = ask([blue], first, stream=stream, tools=tools)
            assert both == ask([red, answer, blue], tools=tools)[1]
            assert len(both[1]) == 4 and both[1][1] != both[1][3]
            assert ask([question], second)[1] == ask([red, answer, blue, answer, question])[1]
            assert ask([question], first)[1] == text  # the other branch still has only red


if __name__ == "__main__":
    run(globals())

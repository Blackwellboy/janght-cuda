"""Tool results must put the same pixels beside the same text in either arrival order."""
import base64
import os
from unittest.mock import patch

from cpu_server import EOS, SPECIAL, TMP, Server, run


def picture(red):
    ppm = b"P6\n64 64\n255\n" + bytes([red, 0, 255 - red]) * 4096
    return dict(type="image", source=dict(type="base64", media_type="image/x-portable-pixmap",
                                          data=base64.b64encode(ppm).decode()))


def test_tool_pictures():
    log = TMP / "pictures"
    special = {"<｜hy_image▁start:opensource｜>": 120118, "<｜hy_image▁end:opensource｜>": 120119,
               "<｜hy_image▁pad:opensource｜>": 120120}
    user = dict(role="user", content="Compare the two windows.")
    calls = [dict(type="tool_use", id=i, name="capture", input=dict(window=i)) for i in ("left", "right")]
    results = [dict(type="tool_result", tool_use_id=i, content=[dict(type="text", text=i), picture(red)])
               for i, red in [("left", 255), ("right", 0)]]
    tools = [dict(name="capture", input_schema=dict(type="object"))]
    with patch.dict(os.environ, FAKE_PICTURES=str(log)), patch.dict(SPECIAL, special), Server([*b"ok", EOS]) as s:
        def ask(path, messages, stream=False, **options):
            log.write_text("")
            body = dict(messages=messages, stream=stream, max_tokens=16, temperature=0, **options)
            assert s.request(path, body)[0] == 200
            return s.prompts()[-1], log.read_text().split()

        path = "/v1/messages"
        _, expected = ask(path, [dict(role="user", content=[picture(255), picture(0)])])
        assert len(expected) == 4 and expected[1] != expected[3]
        for stream in (False, True):
            def send(parts):
                return ask(path, [user, dict(role="assistant", content=calls), dict(role="user", content=parts)],
                           stream, tools=tools)

            prompt, pixels = send(results)
            assert pixels == expected, pixels
            assert prompt.index("leftPicture 1:") < prompt.index("rightPicture 2:")
            assert send(results[::-1]) == (prompt, pixels)
            assert send(results[:1])[1] == expected[:2]
            unpaired = [dict(results[1], tool_use_id="unknown"), results[0]]
            assert send(unpaired)[1] == expected[2:] + expected[:2]
            split = [dict(role="user", content=[r]) for r in results[::-1]]
            split[0]["content"].append(dict(type="text", text=""))
            assert ask(path, [user, dict(role="assistant", content=calls), *split], stream, tools=tools) == (prompt, pixels)
            more, three = send(results[::-1] + [picture(255), dict(type="text", text="Compare with this.")])
            assert three == expected + expected[:2] and "Picture 3:" in more and "Compare with this." in more

            assistant = dict(role="assistant", tool_calls=[
                dict(id=c["id"], type="function", function=dict(name="capture", arguments="{}")) for c in calls])
            replies = []
            for r in results:
                text, img = r["content"]
                url = "data:image/x-portable-pixmap;base64," + img["source"]["data"]
                parts = [text, dict(type="image_url", image_url=dict(url=url))]
                replies.append(dict(role="tool", tool_call_id=r["tool_use_id"], content=parts))
            ordered = ask("/v1/chat/completions", [user, assistant, *replies], stream)
            assert ordered[1] == expected
            assert ask("/v1/chat/completions", [user, assistant, *reversed(replies)], stream) == ordered


if __name__ == "__main__":
    run(globals())

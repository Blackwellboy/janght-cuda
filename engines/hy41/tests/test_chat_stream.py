"""The OpenAI Python stream helper must see the final chat chunk without tools."""
from cpu_server import EOS, THINK_END, Server


def test_chat_stream_finish():
    try:
        from openai import OpenAI
    except ImportError:
        import pytest
        pytest.skip("needs the openai package")

    reply = [*b"plan", THINK_END, *b"answer", EOS]
    with Server(reply, args=["--host", "localhost"]) as s:
        with OpenAI(base_url=f"http://localhost:{s.port}/v1", api_key="test", max_retries=0, timeout=5) as client:
            chat = client.chat.completions
            for limit, expected in ((32, "stop"), (8, "length")):
                ask = dict(model="test", messages=[{"role": "user", "content": "Hi"}], max_tokens=limit)
                whole = chat.create(**ask)
                with chat.stream(**ask, stream_options={"include_usage": True}) as stream:
                    stream.until_done()
                    result = stream.current_completion_snapshot
                choice = result.choices[0]
                assert choice.message.content == whole.choices[0].message.content
                assert choice.finish_reason == expected
                assert result.usage == whole.usage


if __name__ == "__main__":
    test_chat_stream_finish()

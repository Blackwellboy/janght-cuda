"""Run with the OpenAI Python SDK and the scripted CPU server."""
from cpu_server import EOS, SPECIAL, server


def test_plain_response_stream():
    try:
        from openai import OpenAI
    except ImportError:
        import pytest
        pytest.skip("needs the openai package")

    reply = [*b"plan", SPECIAL["</think>"], *"Hello 雪".encode(), EOS]
    with server(reply, [SPECIAL["</think>"], *b"OK", EOS]) as s:
        with OpenAI(base_url=f"http://localhost:{s.port}/v1", api_key="test", max_retries=0, timeout=5) as client:
            with client.responses.stream(model="test", input="Hi") as stream:
                text = "".join(e.delta for e in stream if e.type == "response.output_text.delta")
                result = stream.get_final_response()
            assert text == result.output_text == "Hello 雪"
            saved = client.responses.retrieve(result.id)
            assert saved.output[0].id == result.output[0].id
            assert saved.output_text == text
            client.responses.create(model="test", input="Again", previous_response_id=result.id)
            assert "<think>plan</think>Hello 雪" in s.prompts()[-1]


if __name__ == "__main__":
    test_plain_response_stream()

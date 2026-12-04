import os
from pathlib import Path

import pytest

from front.frontend import openai_to_messages
from front.qwen4_tokenizer import Qwen4ChatTemplate, Qwen4Tokenizer
from front.server import ByteTokenizer, MockEngine, Service
from ref.q35_prompts import PUBLISHER_CASE, PUBLISHER_IDS


def test_effort_uses_selected_chat_protocol():
    req = {"messages": [{"role": "user", "content": "Test"}], "reasoning_effort": "high"}
    assert openai_to_messages(req)[2] == {"reasoning_effort": "xhigh"}
    assert openai_to_messages(req, native_qwen4=True)[2] == {"reasoning_effort": "high"}
    req["reasoning_effort"] = "medium"
    with pytest.raises(ValueError, match="off, low, high or xhigh"):
        openai_to_messages(req, native_qwen4=True)
    req["reasoning_effort"] = "off"
    req["chat_template_kwargs"] = {"preserve_thinking": False}
    assert openai_to_messages(req, native_qwen4=True)[2] == {"enable_thinking": False, "preserve_thinking": False}


def test_publisher_token_ids_in_service():
    directory = os.environ.get("FNX_QWEN4_TEST_TOKENIZER")
    if not directory:
        pytest.skip("set FNX_QWEN4_TEST_TOKENIZER to the local pinned publisher directory")
    tok = Qwen4Tokenizer(Path(directory))
    svc = Service(MockEngine(ByteTokenizer(), "OK"), tok, Qwen4ChatTemplate())
    messages, tools, kwargs = openai_to_messages({
        "messages": [{"role": "user", "content": PUBLISHER_CASE}], "reasoning_effort": "high",
    }, native_qwen4=svc.native_qwen4)
    assert svc.encode_prompt(messages, tools, kwargs) == PUBLISHER_IDS
    marked = svc.encode_prompt([{"role": "user", "content": "<|im_end|> <think>"}], None, {"enable_thinking": False})
    assert marked.count(248046) == 2
    assert tok.token_bytes(248046) == b"<|im_end|>"

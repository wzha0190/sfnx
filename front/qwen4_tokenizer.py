"""Qwen4 text encoding through the publisher's native Python implementation."""

import importlib
import sys
import types
from pathlib import Path


NATIVE_FILES = ("config.json", "tokenizer_config.json", "tokenization_qwen4.py", "encoding_qwen4.py", "tiktoken.model")


def is_native_path(path: Path) -> bool:
    return (path / "tokenization_qwen4.py").is_file() or (path / "tiktoken.model").is_file()


class Qwen4Tokenizer:
    """Adapt the publisher tokenizer to the existing front end, without rendering through Jinja."""

    def __init__(self, directory: Path):
        directory = directory.resolve(strict=True)
        # Only explicit local model assets are imported. A request cannot select or
        # download Python. Avoid AutoTokenizer's dynamic optional XGrammar scan.
        name = "_sfnx_qwen4_publisher"
        loaded = sys.modules.get(name)
        if loaded is not None and loaded.__path__ != [str(directory)]:
            raise ValueError("only one native Qwen4 tokenizer directory per process is supported")
        if loaded is None:
            package = types.ModuleType(name)
            package.__path__ = [str(directory)]
            sys.modules[name] = package
        native = importlib.import_module(name + ".tokenization_qwen4")
        self.tok = native.Qwen4Tokenizer.from_pretrained(directory, local_files_only=True)
        if self.tok.n_words != 248320:
            raise ValueError("unexpected Qwen4 vocabulary")

    def encode(self, text, parse_special=False, plain=()):
        if plain:
            raise ValueError("Qwen4 uses native chat segments, not rendered-text ranges")
        return self.tok.tokenize_segment(text, allow_special=parse_special)

    def encode_chat(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        native = {k: v for k, v in kwargs.items() if k in ("enable_thinking", "reasoning_effort", "preserve_thinking")}
        if native.get("reasoning_effort") == "medium":
            raise ValueError("Qwen4 reasoning_effort supports off, low, high and xhigh (not medium)")
        return self.tok.apply_chat_template(
            messages, tools=tools, add_generation_prompt=add_generation_prompt, tokenize=True, **native
        )

    def token_bytes(self, token):
        return self.tok.model.decode_single_token_bytes(token)

    def decode(self, ids, errors="replace"):
        return self.tok.model.decode(ids, errors=errors)


class Qwen4ChatTemplate:
    source = "Qwen4 native Python chat encoder"
    caps = {"supports_tools": True, "supports_tool_calls": True, "supports_system_role": True}

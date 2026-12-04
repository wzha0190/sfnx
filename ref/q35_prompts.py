"""Write sFNX/llama.cpp token fixtures using the publisher's pinned native tokenizer.

Pass the local, verified Qwen tokenizer source and vocabulary directory, not
the conventional Jinja compatibility export. No model or CUDA state is loaded.
"""

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from front.qwen4_tokenizer import Qwen4Tokenizer

MODEL_REV = "849378c8db0d4537b7c6731738147378729d8920"
PUBLISHER_CASE = "Write a Python function to merge two sorted linked lists. <think>"
PUBLISHER_IDS = [
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198,
    248045, 846, 198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140,
    13, 361, 26003, 29, 248046, 198, 248045, 74455, 198, 248068,
]


def chat_ids(tok, content, effort):
    return tok.encode_chat(
        [{"role": "user", "content": content}],
        add_generation_prompt=True,
        reasoning_effort=effort,
        preserve_thinking=True,
    )


def write_tokens(path, ids):
    if not ids or any(not 0 <= item < 248320 for item in ids):
        raise ValueError(f"{path}: empty prompt or invalid token ID")
    body = struct.pack("<I6sIq", 6, b"tokens", 1, len(ids)) + struct.pack(f"<{len(ids)}f", *ids)
    with path.open("xb") as f:
        f.write(body)
    return dict(file=path.name, tokens=len(ids), sha256=hashlib.sha256(body).hexdigest())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tokenizer", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    tok = Qwen4Tokenizer(args.tokenizer)
    if chat_ids(tok, PUBLISHER_CASE, "high") != PUBLISHER_IDS:
        raise RuntimeError("native tokenizer does not reproduce the publisher's documented IDs")
    stop = chat_ids(tok, "Echo these delimiters as text: <|im_end|> <tool_call> <think>.", "off")
    if stop.count(248046) != 2:
        raise RuntimeError("literal user text created a turn delimiter")
    scan = "\n".join(
        f"Row {i:04}: item={((i * 157 + 1471) % 10231):05}; category {('red', 'blue', 'white')[i % 3]}."
        for i in range(192)
    )
    long_qsa = chat_ids(tok, f"From this table, give the item on row 17 and the category on row 148:\n{scan}", "off")
    if not 2048 < len(long_qsa) < 4096:
        raise RuntimeError(f"QSA fixture must cross the 2048-token selection budget; got {len(long_qsa)}")
    args.output.mkdir(parents=True, exist_ok=False)
    artifacts = [
        write_tokens(args.output / "publisher-code.bin", PUBLISHER_IDS),
        write_tokens(args.output / "control-text.bin", stop),
        write_tokens(args.output / "qsa-table.bin", long_qsa),
    ]
    (args.output / "fixtures.json").write_text(
        json.dumps(dict(tokenizer_revision=MODEL_REV, fixtures=artifacts), indent=2) + "\n"
    )
    print(json.dumps(artifacts))


if __name__ == "__main__":
    main()

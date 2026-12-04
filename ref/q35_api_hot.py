"""Matched loopback API workload for the 35B trunk, with CPU-only tokenizer checks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import statistics
import sys
import threading
import time
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from front.qwen4_tokenizer import Qwen4Tokenizer

GEN = 128


def prompt(phase, slot, size):
    marker = ("Copper", "Jade")[phase] + (" Forest", " Valley")[slot]
    lines = [f"Record {i:03}: tide={i * 17 % 991:03}; dusk={i * 29 % 307:03}." for i in range(size)]
    return marker + "\n" + "\n".join(lines) + (
        "\nStart a numbered list of one hundred invented village names, followed by a short description for each. "
        "Do not summarize the table or give an introduction."
    )


def fixture(tok, phase, slot, size):
    messages = [{"role": "user", "content": prompt(phase, slot, size)}]
    return messages, tok.encode_chat(messages, enable_thinking=False)


def events(stream):
    for raw in stream:
        if raw.startswith(b"data:"):
            payload = raw[5:].strip()
            if payload == b"[DONE]":
                yield None
                return
            yield json.loads(payload)


def measure(args, messages, ids, ready):
    sfnx = args.backend == "sfnx"
    if sfnx:
        body = dict(model=args.model, messages=messages, max_tokens=GEN, stream=True, temperature=0,
                    stream_options={"include_usage": True}, strata_checkpoint=False, seed=42, repeat_penalty=1,
                    frequency_penalty=0, presence_penalty=0,
                    chat_template_kwargs={"enable_thinking": False})
        endpoint = "/v1/chat/completions"
    else:
        # Native token IDs, not the GGUF's compatibility Jinja rendering.
        body = dict(prompt=ids, n_predict=GEN, temperature=0, stream=True, cache_prompt=False,
                    timings_per_token=False, return_tokens=True, repeat_penalty=1, seed=42)
        endpoint = "/completion"
    req = urllib.request.Request(f"http://127.0.0.1:{args.port}{endpoint}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    ready.wait()
    started = time.perf_counter()
    stamps, text, usage, timings, done, finish = [], [], None, None, False, None
    with urllib.request.urlopen(req, timeout=100) as response:
        for event in events(response):
            now = time.perf_counter()
            if event is None:
                done = True
                break
            if event.get("error"):
                raise RuntimeError(str(event["error"]))
            timings = event.get("timings") or timings
            if sfnx:
                usage = event.get("usage") or usage
                for item in event.get("choices", []):
                    if item.get("finish_reason") is not None:
                        finish = item["finish_reason"]
                    chunk = item.get("delta", {}).get("content")
                    if chunk:
                        stamps.append(now)
                        text.append(chunk)
            else:
                if event.get("content"):
                    stamps.append(now)
                    text.append(event["content"])
                if event.get("stop"):
                    done = True
                    finish = "length" if event.get("stop_type") == "limit" else event.get("stop_type")
                    break
    if not done or not timings or len(stamps) < 2 or finish != "length":
        raise RuntimeError(f"incomplete stream: done={done}, details={timings}, finish={finish}, chunks={len(stamps)}")
    prompt_n = timings["prompt_n"] + timings.get("cache_n", 0)
    completion_n = timings["predicted_n"]
    if prompt_n != len(ids) or completion_n != GEN:
        raise RuntimeError(f"wrong token counts: prompt {prompt_n} != {len(ids)} or decode {completion_n} != {GEN}")
    if sfnx:
        if not usage or usage["completion_tokens"] != GEN or usage["prompt_tokens"] != len(ids):
            raise RuntimeError("usage and timings disagree")
        if usage.get("prompt_tokens_details", {}).get("cached_tokens", 0) != timings.get("cache_n", 0):
            raise RuntimeError("usage and timings disagree on cache")
    return dict(prompt_n=prompt_n, cache_n=timings.get("cache_n", 0), generated=completion_n,
                server_prefill_tok_s=timings["prompt_per_second"], server_decode_tok_s=timings["predicted_per_second"],
                ttft_s=stamps[0]-started, decode_start_s=stamps[0], decode_last_s=stamps[-1],
                request_window_s=stamps[-1]-started, chunk_times_s=[s-stamps[0] for s in stamps],
                output_sha256=hashlib.sha256("".join(text).encode()).hexdigest())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("backend", choices=("sfnx", "llama", "fixtures"))
    p.add_argument("tokenizer", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--model", default="qwen4-35b-native")
    p.add_argument("--port", type=int, default=18195)
    args = p.parse_args()
    if args.output.exists() or not 1024 <= args.port <= 65535:
        p.error("need new evidence output and a valid loopback port")
    tok = Qwen4Tokenizer(args.tokenizer)
    rows = {}
    for label, count, size in (("solo-short", 1, 16), ("solo-long", 1, 175), ("two-users", 2, 42)):
        results = []
        for phase in range(2):
            samples = [fixture(tok, phase, slot, size) for slot in range(count)]
            if any(len(ids) + GEN > 4096 for _, ids in samples):
                raise RuntimeError("fixture exceeded the matched context")
            if args.backend == "fixtures":
                results.append([{"prompt_n": len(ids), "ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest()}
                                for _, ids in samples])
                continue
            ready = threading.Barrier(count, timeout=5)
            with ThreadPoolExecutor(count) as pool:
                runs = [pool.submit(measure, args, messages, ids, ready) for messages, ids in samples]
                runs = [f.result() for f in runs]
            if any(r["cache_n"] for r in runs):
                raise RuntimeError(f"{label}: unexpected prefix reuse; cannot accept as an uncached trial")
            overlap = min(r["decode_last_s"] for r in runs) - max(r["decode_start_s"] for r in runs)
            if count > 1 and overlap <= 0:
                raise RuntimeError(f"{label}: the two requests did not overlap")
            total = max(r["decode_last_s"] for r in runs) - min(r["decode_start_s"] for r in runs)
            results.append(dict(requests=runs, median_ttft_s=statistics.median(r["ttft_s"] for r in runs),
                                decode_span_tok_s=sum(r["generated"]-1 for r in runs)/total, overlap_s=overlap))
        rows[label] = dict(warmup=results[0], recorded=results[1])
    with args.output.open("x") as out:
        json.dump(rows, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()

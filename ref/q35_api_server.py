"""Supervise one loopback 35B API trial inside an exclusive GPU window."""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request


PORT = 18195
ALIAS = "qwen4-35b-native"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("backend", choices=("sfnx", "llama-none", "llama-layer", "llama-tensor", "vision"))
    p.add_argument("stage", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("evidence", type=Path)
    p.add_argument("--work", type=Path, help="isolated native source and binaries")
    p.add_argument("--projector", type=Path)
    p.add_argument("--mtp", type=Path, help="native 35B MTP sidecar GGUF")
    p.add_argument("--spec", type=int, default=0, help="MTP speculative draft chain length")
    p.add_argument("--lookup", type=int, default=0, help="n-gram prompt lookup length")
    p.add_argument("--ring-f32", type=int, default=1, choices=(0, 1), help="FNX_RING_F32 setting")
    p.add_argument("--batch-drafts", default="0", choices=("0", "lookup", "1"), help="FNX_BATCH_DRAFTS setting")
    p.add_argument("--max-context", type=int, default=4096)
    a = p.parse_args()
    # The outer transaction owns this group. The sFNX frontend's engine uses
    # its separate lifeline process group with a kernel parent-death signal.
    work = a.work or a.stage / "src"
    vision = a.backend == "vision"
    native = a.backend in ("sfnx", "vision")
    if vision != (a.projector is not None):
        p.error("--projector is required for vision and unused for text")
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0,1,2",
               PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", FNX_35B_TRIAL="1", FNX_KV8="0",
               FNX_RING_F32=str(a.ring_f32), FNX_NGRAM="ram", FNX_BATCH_DRAFTS=str(a.batch_drafts),
               FNX_PF_ROWS=os.environ.get("FNX_PF_ROWS", "2048"),
               FNX_PF_F16ACC=os.environ.get("FNX_PF_F16ACC", "0"),
               FNX_RM400_MTP_LAST_ROW="1")
    if not native:
        mode = a.backend.removeprefix("llama-")
        control = [str(a.stage / "ref-sm70-cuda129/bin/llama-server"), "-m", str(a.model),
                   "--alias", ALIAS, "--host", "127.0.0.1", "--port", str(PORT), "-c", "8192",
                   "--parallel", "2", "-b", "512", "-ub", "512", "-ngl", "all", "-sm", mode,
                   "-ctk", "f16", "-ctv", "f16", "--no-context-shift", "--spec-type", "none",
                   "--no-warmup"]
        if mode == "none":
            control += ["--override-tensor", r"^per_layer_token_embd\.weight$=CPU"]
            env["CUDA_VISIBLE_DEVICES"] = "0"
        if mode == "tensor":
            control += ["-fa", "on", "--fit", "off"]
    else:
        config = a.evidence / ("sfnx-vision-config.json" if vision else "sfnx-hot-config.json")
        sfnx_args = ["--native", str(a.model), "--max-context", str(a.max_context),
                     "--spec", str(a.spec), "--lookup", str(a.lookup),
                     "--conversation-cache-mib", "1024" if vision else "0"]
        if a.mtp is not None:
            sfnx_args.extend(["--mtp", str(a.mtp)])
        options = dict(exe="bin/sfnx", cwd=str(work), tokenizer=str(a.stage / "q35-tokenizer"),
                       args=sfnx_args,
                       model_name=ALIAS, parallel=3 if vision else 2, api_monitor=False, repeat_stop_tokens=0)
        engine_log = a.evidence / f"{a.backend}.engine.log"
        engine_log.touch(exist_ok=False)
        options["log"] = str(engine_log)
        if vision:
            options["args"].append("--vision")
            options["vision"] = dict(exe="bin/sfnx-vision", mmproj=str(a.projector), model=str(a.model), threads=8)
        with config.open("x") as f:
            json.dump(options, f)
        control = [sys.executable, "-B", "-m", "front.server", "--engine", "sfnx", "--config", str(config),
                   "--host", "127.0.0.1", "--port", str(PORT), "--no-api-key", "--no-fit-max-tokens"]
    def stop(signum, _):
        raise InterruptedError(f"API trial interrupted by signal {signum}")
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, stop)
    with (a.evidence / f"{a.backend}.server.log").open("x") as log:
        proc = subprocess.Popen(control, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 120
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(f"{a.backend} failed to start: exit {proc.returncode}; see server log")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as response:
                        health = json.load(response)
                        if (health.get("status") == "ok" and (not native or health.get("loaded") is True)
                                and (not vision or health.get("images") is True)):
                            break
                except (OSError, urllib.error.HTTPError):
                    pass
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"{a.backend} not ready within 120s")
                time.sleep(1)
            if vision:
                test = [str(work / "serve/image_test.py"), f"http://127.0.0.1:{PORT}/v1", ALIAS]
            else:
                test = [str(work / "ref/q35_api_hot.py"), "sfnx" if native else "llama",
                        str(a.stage / "q35-tokenizer"), str(a.evidence / f"{a.backend}.api.json"),
                        "--port", str(PORT), "--model", ALIAS]
            subprocess.run([sys.executable, "-B", *test], check=True, cwd=work, env=env)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2)


if __name__ == "__main__":
    main()

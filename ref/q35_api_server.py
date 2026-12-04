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
    p.add_argument("backend", choices=("sfnx", "llama-none", "llama-layer", "llama-tensor"))
    p.add_argument("stage", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("evidence", type=Path)
    a = p.parse_args()
    # The outer transaction owns this group. The sFNX frontend's engine uses
    # its separate lifeline process group with a kernel parent-death signal.
    work = a.stage / "src"
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0,1,2",
               PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", FNX_35B_TRIAL="1", FNX_KV8="0",
               FNX_RING_F32="1", FNX_NGRAM="ram", FNX_BATCH_DRAFTS="0", FNX_PF_ROWS="512")
    if a.backend != "sfnx":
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
        config = a.evidence / "sfnx-hot-config.json"
        with config.open("x") as f:
            json.dump(dict(exe="bin/sfnx", cwd=str(work), tokenizer=str(a.stage / "q35-tokenizer"),
                           args=["--native", str(a.model), "--max-context", "4096",
                                 "--spec", "0", "--lookup", "0", "--conversation-cache-mib", "0"],
                           model_name=ALIAS, parallel=2, api_monitor=False, repeat_stop_tokens=0), f)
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
                        if health.get("status") == "ok" and (a.backend != "sfnx" or health.get("loaded") is True):
                            break
                except (OSError, urllib.error.HTTPError):
                    pass
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"{a.backend} not ready within 120s")
                time.sleep(1)
            name = "sfnx" if a.backend == "sfnx" else "llama"
            subprocess.run([sys.executable, "-B", str(work / "ref/q35_api_hot.py"), name,
                            str(a.stage / "q35-tokenizer"), str(a.evidence / f"{a.backend}.api.json"),
                            "--port", str(PORT), "--model", ALIAS], check=True, cwd=work, env=env)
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

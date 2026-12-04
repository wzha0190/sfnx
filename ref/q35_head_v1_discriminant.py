"""Test final projection arithmetic on the saved head input, without a GPU."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from gguf import GGUFReader

from full_lgrcmp import peak_and_lse
from q35_accept import measure, read_frozen
from q35_cpu_dot_replay import CpuDot
from q35_head_replay import first_logits
from q35_layer_cmp import grouped, score
from q35_mmq_replay import project
from refio import records, tokens


def compare(model, prompt, cpu_tap, native_tap, evidence, lib):
    ids = tokens(prompt)
    if ids != tokens(cpu_tap):
        raise ValueError("CPU tap uses other token IDs")
    t = next(t for t in GGUFReader(model).tensors if t.name == "output.weight")
    name = Path(prompt).stem
    cpu = first_logits(evidence / f"{name}.cpu.lgr", ids)
    native = first_logits(evidence / f"{name}.window.1.lgr", ids)
    cpu_hidden = [a[-1:] for label, a in records(cpu_tap) if label == "result_norm"]
    if not cpu_hidden:
        raise ValueError("CPU tap is missing the final norm output")
    x = np.concatenate((cpu_hidden[-1], grouped(native_tap)["result_norm"][-1:]))
    dot = CpuDot(lib)
    ctl = read_frozen(evidence)[name][0]

    def row(logits):
        logits = logits.ravel().tolist()
        top, lse = peak_and_lse(logits)
        return 0, top, lse, logits

    ref = row(cpu)
    out = {"head_input": score(x[:1], x[1:]), "bounds": ctl, "projections": {}}
    alt = np.concatenate([project(SimpleNamespace(data=t.data[i:i + 2048], tensor_type=t.tensor_type),
                                  x, "q8_1") for i in range(0, len(t.data), 2048)], axis=1)
    for key, pred in (("q8_k", dot(t, x)), ("q8_1", alt)):
        out["projections"][key] = {
            tag: dict(score=score(target, act[None, :]), versus_cpu=measure(ref, row(act)),
                      greedy=int(act.argmax()))
            for tag, target, act in zip(("cpu", "native"), (cpu, native), pred, strict=True)
        }
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "prompt", "cpu_tap", "native_tap", "evidence", "lib"):
        ap.add_argument(name, type=Path)
    a = ap.parse_args()
    print(json.dumps(compare(a.model, a.prompt, a.cpu_tap, a.native_tap, a.evidence, a.lib),
                     indent=2, allow_nan=False))

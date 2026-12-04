"""Replay layer 0 on the host and vary only projection input precision.

Uses the pinned llama.cpp gguf-py decoder for the original weights. Host
matmul/reductions are an oracle, not a bitwise CUDA or ggml kernel emulator.
"""

import argparse
import json

import numpy as np
from gguf import GGUFReader, dequantize

from q35_layer_cmp import grouped, score


def cast(x, mode):
    if mode == "f32":
        return x
    if mode == "f16":
        return x.astype(np.float16).astype(np.float32)
    if mode == "bf16":
        bits = x.view(np.uint32)
        rounded = bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)
        return (rounded & np.uint32(0xFFFF0000)).view(np.float32)
    width = 32 if mode == "q8_1" else 256
    a = x.reshape(-1, width)
    peak = np.take_along_axis(a, np.argmax(np.abs(a), axis=1)[:, None], axis=1)
    if mode == "q8_1":
        d = np.abs(peak) / np.float32(127)
        z = np.divide(a, d, out=np.zeros_like(a), where=d != 0)
        # CUDA roundf rounds halfway cases away from zero.
        q = np.copysign(np.floor(np.abs(z) + np.float32(.5)), z)
        rounded_scale = d.astype(np.float16).astype(np.float32)
    elif mode == "q8_K":
        inv = np.divide(np.float32(-127), peak, out=np.zeros_like(peak), where=peak != 0)
        q = np.minimum(np.rint(a * inv), np.float32(127))
        rounded_scale = np.divide(np.float32(1), inv, out=np.zeros_like(inv), where=inv != 0)
    else:
        raise ValueError(mode)
    return (q * rounded_scale).reshape(x.shape)


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -80, 80)))


def norm(x, eps, rms=False):
    power = np.mean if rms else np.sum
    return x / np.sqrt(power(x * x, axis=-1, keepdims=True) + eps)


def cpu_rms_norm(x, eps):
    """Pinned ggml CPU RMSNorm, before its optional gamma multiplication."""
    mean = (np.sum(x * x, axis=-1, dtype=np.float64, keepdims=True) / x.shape[-1]).astype("f4")
    return x * (np.float32(1) / np.sqrt(mean + eps))


def gdn_first_layer(qkvz, ab, tensors, eps, rms=None):
    if rms is None:
        rms = lambda x, e: norm(x, e, rms=True)
    rows, hs, nk, nv = len(qkvz), 128, 16, 32
    boundary = (2 * nk + nv) * hs
    qkv, z = qkvz[:, :boundary], qkvz[:, boundary:].reshape(rows, nv, hs)
    convw = tensors["ssm_conv1d.weight"]
    pad = np.pad(qkv, ((len(convw[0]) - 1, 0), (0, 0)))
    conv = sum(pad[i:i + rows] * convw[:, i] for i in range(len(convw[0])))
    conv *= sigmoid(conv)
    q, k, v = np.split(conv, [nk * hs, 2 * nk * hs], axis=1)
    q = norm(q.reshape(rows, nk, hs), eps) * np.float32(hs ** -.5)
    k = norm(k.reshape(rows, nk, hs), eps)
    v = v.reshape(rows, nv, hs)
    beta = sigmoid(ab[:, :nv])
    decay = np.exp(np.logaddexp(np.float32(0), ab[:, nv:] + tensors["ssm_dt.bias"]) * tensors["ssm_a"])
    state = np.zeros((nv, hs, hs), np.float32)
    out = []
    for i in range(rows):
        # GGUF value heads repeat the complete key-head list.
        kt, qt = np.tile(k[i], (nv // nk, 1)), np.tile(q[i], (nv // nk, 1))
        state *= decay[i, :, None, None]
        delta = (v[i] - np.einsum("hk,hkv->hv", kt, state)) * beta[i, :, None]
        state += kt[:, :, None] * delta[:, None, :]
        y = np.einsum("hk,hkv->hv", qt, state)
        out.append(rms(y, eps) * tensors["ssm_norm.weight"] * sigmoid(z[i]))
    return np.asarray(out).reshape(rows, nv * hs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("native", help="width-1 native layer dump")
    p.add_argument("reference", help="upstream layer dump of the same prompt")
    args = p.parse_args()
    reader = GGUFReader(args.model)
    names = ("attn_qkv_gate.weight", "ssm_beta_alpha.weight", "ssm_conv1d.weight",
             "ssm_dt.bias", "ssm_a", "ssm_norm.weight", "ssm_out.weight")
    tensors = {t.name.removeprefix("blk.0."): dequantize(t.data, t.tensor_type)
               for t in reader.tensors if t.name in {f"blk.0.{name}" for name in names}}
    if set(tensors) != set(names):
        raise ValueError("missing fused 35B GDN weights")
    meta = reader.fields["qwen4exp.attention.layer_norm_rms_epsilon"]
    eps = np.float32(meta.parts[meta.data[0]][0])
    native, ref = grouped(args.native), grouped(args.reference)
    x = native["hc_mixed-0"]
    if ref["hc_init"].size != native["R0"].size or not np.array_equal(
            ref["hc_init"].reshape(-1, 4 * x.shape[1]), native["R0"]):
        raise ValueError("reference and candidate did not start from the same residual")
    ab = x @ tensors["ssm_beta_alpha.weight"].T
    output = {}
    for mode in ("f32", "q8_1", "q8_K", "f16"):
        qkvz = cast(x, mode) @ tensors["attn_qkv_gate.weight"].T
        y = gdn_first_layer(qkvz, ab, tensors, eps)
        layer = cast(y, mode) @ tensors["ssm_out.weight"].T
        output[mode] = {
            "native_mixer": score(native["mixer_out-0"], layer),
            "reference_mixer": score(ref["linear_attn_out-0"], layer),
        }
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

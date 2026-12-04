"""Localize which captured operation changes the FFN router's cutoff."""

import argparse
import json
from pathlib import Path

import numpy as np
from gguf import GGUFReader, dequantize

from q35_control_layers import read_ref
from q35_gdn_precision import cast, norm, sigmoid
from q35_layer_cmp import grouped, score
from refio import tokens


def cutoff(a, b):
    """Project the same reference boundary pair through both router inputs."""
    ia, ib = (np.argsort(-x, axis=1, kind="stable") for x in (a, b))
    i, o = ia[:, 7:8], ia[:, 8:9]

    def pair(x):
        return (np.take_along_axis(x, i, 1) - np.take_along_axis(x, o, 1)).ravel()

    ma, mb = pair(a), pair(b)
    changed = np.any(np.sort(ia[:, :8], axis=1) != np.sort(ib[:, :8], axis=1), axis=1)
    rows, ordered = [], list(np.argsort(ma, kind="stable"))
    interested = set(ordered[:5]) | set(np.flatnonzero(changed))
    for r in range(len(a)):
        if r in interested:
            rows.append(dict(row=r, reference_top8=ia[r, :8].tolist(), candidate_top8=ib[r, :8].tolist(),
                             reference_rank8=int(i[r, 0]), reference_rank9=int(o[r, 0]),
                             reference_margin=float(ma[r]), candidate_same_pair=float(mb[r]),
                             projected_margin_drift=float(mb[r] - ma[r]), route_changed=bool(changed[r])))
    return dict(rows=rows, changed=int(changed.sum()), margin_drift_max=float(np.abs(mb - ma).max()))


def hc(input_, weights, prefix, eps, mode):
    def activation(x):
        if mode != "bf16":
            return cast(x, mode)
        bits = x.view(np.uint32)
        rounded = bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)
        return (rounded & np.uint32(0xFFFF0000)).view(np.float32)

    x = (norm(input_.reshape(-1, 4, 2048), eps, rms=True) *
         weights(f"{prefix}_norm.weight").reshape(1, 4, 2048)).reshape(-1, 8192)
    down = weights(f"{prefix}_down_inject.weight")
    lo = (activation(x) @ down.T) / np.float32(4)
    inject = lo[:, -4:]
    lo = lo[:, :-4]
    gate = activation(lo * sigmoid(lo)) @ weights(f"{prefix}_up.weight").T
    return (x * sigmoid(gate)).reshape(-1, 4, 2048).mean(axis=1), inject


def scatter(x, bo, inj):
    return x.reshape(-1, 4, 2048) + bo[:, None, :] * (2 * sigmoid(inj))[:, :, None]


def ple(x, emb, weights, prefix, eps, mode, projection=None):
    x = x.reshape(-1, 4, 2048)
    if projection is None:
        xq = cast(emb, mode)
        k = xq @ weights(f"{prefix}_key.weight").T
        v = xq @ weights(f"{prefix}_value.weight").T
    else:
        k = projection(f"{prefix}_key.weight", emb, mode)
        v = projection(f"{prefix}_value.weight", emb, mode)
    k = k.reshape(x.shape)

    def weighted_norm(a, kind):
        return norm(a, eps, rms=True) * weights(f"{prefix}_norm_{kind}.weight").reshape(1, 4, 2048)

    s = (weighted_norm(k, "key") * weighted_norm(x, "query")).sum(-1) / np.float32(2048 ** .5)
    gated = v[:, None, :] * sigmoid(np.sign(s) * np.sqrt(np.maximum(np.abs(s), 1.e-6)))[:, :, None]
    z = weighted_norm(gated, "conv").reshape(-1, 8192)
    taps = weights(f"{prefix}_conv1d.weight").reshape(8192, 4)
    padded = np.pad(z, ((9, 0), (0, 0)))
    conv = sum(taps[:, i] * padded[i * 3:i * 3 + len(z)] for i in range(4))
    conv = conv * sigmoid(conv)
    return x + gated + conv.reshape(x.shape), gated.reshape(-1, 8192), conv


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("prompt")
    p.add_argument("volta", type=Path)
    p.add_argument("native", type=Path)
    p.add_argument("--volta-width", type=int, choices=(1, 512), required=True)
    args = p.parse_args()
    ids = tokens(args.prompt)
    ref = read_ref(args.volta, ids, args.volta_width)
    n = grouped(args.native)
    x0 = ref["hc_init"]
    if not np.array_equal(x0, n["R0"]):
        raise ValueError("unmatched native and Volta residuals")
    reader = GGUFReader(args.model)
    t = {t.name: t for t in reader.tensors}
    meta = reader.fields["qwen4exp.attention.layer_norm_rms_epsilon"]
    eps = np.float32(meta.parts[meta.data[0]][0])

    def w(name):
        tensor = t[name]
        return dequantize(tensor.data, tensor.tensor_type)

    out = {}
    for layer in range(4):
        base = f"blk.{layer}."
        router = w(base + "ffn_gate_inp.weight").astype(np.float64)
        route = lambda x: x.astype(np.float64) @ router.T
        ffn_ref, ffn_native = ref[f"hc_mixed-{layer}.ffn"], n[f"ffn_mixed-{layer}"]
        out[layer] = {"actual": cutoff(route(ffn_ref), route(ffn_native))}
        ref_in = x0 if layer == 0 else ref[f"l_last-{layer - 1}"]
        if layer == 0:
            native_in = x0
        else:
            prev = layer - 1
            native_in = scatter(n[f"R_pending-{prev}"], n[f"ffn_out-{prev}"], n[f"inj_ffn-{prev}"] / 4)
        if layer == 1:
            # The short native dump does not tap PLE's gather. Use the
            # logged Volta PLE input for matched-operation counterfactuals.
            emb = ref["ple_embd"]
            live_ref_in = (ref_in + ref["ple_gated_value-1"] + ref["ple_conv_out-1"]).reshape(-1, 4, 2048)
            out[layer]["ple"] = {}
            for fmt in ("q8_1", "f16", "f32"):
                repaired, gated, conv = ple(ref_in, emb, w, base + "ple", eps, fmt)
                out[layer]["ple"][fmt] = dict(
                    gated=score(ref["ple_gated_value-1"], gated),
                    conv=score(ref["ple_conv_out-1"], conv),
                    residual=score(live_ref_in.reshape(-1, 8192), repaired.reshape(-1, 8192)),
                )
            ref_in = live_ref_in
            native_in, _, _ = ple(native_in, emb, w, base + "ple", eps, "q8_1")
        ref_bo = ref[f"{'linear_attn_out' if layer < 3 else 'attn_output'}-{layer}"]
        native_bo = n[f"mixer_out-{layer}"]
        h0, h1 = base + "hc_attn", base + "hc_ffn"
        for mode in ("f32", "f16", "bf16"):
            a_ref, inj_ref = hc(ref_in, w, h0, eps, mode)
            a_native, inj_native = hc(native_in, w, h0, eps, mode)
            f_ref, _ = hc(scatter(ref_in, ref_bo, inj_ref), w, h1, eps, mode)
            f_swap, _ = hc(scatter(ref_in, native_bo, inj_ref), w, h1, eps, mode)
            f_native, _ = hc(scatter(native_in, native_bo, inj_native), w, h1, eps, mode)
            out[layer][mode] = dict(
                attention_replay_reference=score(ref[f"hc_mixed-{layer}.attn"], a_ref),
                attention_replay_native=score(n[f"hc_mixed-{layer}"], a_native),
                ffn_replay_reference=score(ffn_ref, f_ref),
                ffn_replay_native=score(ffn_native, f_native),
                mixer_delta=cutoff(route(f_ref), route(f_swap)),
                upstream_residual_delta=cutoff(route(f_swap), route(f_native)),
            )
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

"""Compare pinned CPU GDN output and state across actual chunk boundaries."""

import argparse
import ctypes as ct
import json
from pathlib import Path

import numpy as np
from gguf import GGUFReader, dequantize

from q35_control_layers import read_ref
from q35_cpu_dot_replay import CpuDot
from q35_gdn_precision import gdn_first_layer
from q35_layer_cmp import score
from refio import tokens


class CpuGdn:
    def __init__(self, library):
        self.lib = ct.CDLL(str(library))
        self.fn = self.lib.q35_cpu_gdn
        self.fn.argtypes = (ct.c_int, ct.c_float) + (ct.c_void_p,) * 10
        self.fn.restype = ct.c_int

    def __call__(self, q, ab, w, eps, cuts=(), keep_state=False, prior=None, history=None):
        n = len(q)
        if q.shape != (n, 12288) or ab.shape != (n, 64) or not 0 < n <= 512:
            raise ValueError("incorrect GDN input shapes")
        if tuple(sorted(set(cuts))) != tuple(cuts) or any(not 0 < cut < n for cut in cuts):
            raise ValueError("cuts must be strictly increasing within the prompt")
        w_shapes = {"ssm_conv1d.weight": (8192, 4), "ssm_dt.bias": (32,), "ssm_a": (32,), "ssm_norm.weight": (128,)}
        weights = []
        for key, shape in w_shapes.items():
            array = np.ascontiguousarray(w[key], dtype="f4").reshape(shape)
            weights.append(array)
        out = np.empty((n, 4096), dtype="f4")
        if prior is not None and (prior.shape != (32, 128, 128) or prior.dtype != "f4" or not prior.flags.c_contiguous):
            raise ValueError("incorrect GDN initial state")
        if history is not None and (history.shape != (3, 8192) or history.dtype != "f4" or not history.flags.c_contiguous):
            raise ValueError("incorrect GDN conv history")
        state = np.empty((32, 128, 128), dtype="f4") if cuts or keep_state else None
        prev = prior
        initial = history
        q, ab = (np.ascontiguousarray(x, dtype="f4") for x in (q, ab))
        for start, end in zip((0, *cuts), (*cuts, n), strict=True):
            if start:
                history = np.zeros((3, 8192), dtype="f4")
                available = min(start, 3)
                history[-available:] = q[start - available:start, :8192]
                if available < 3 and initial is not None:
                    history[:3 - available] = initial[available:]
            args = (q[start:end], ab[start:end], *weights, history, prev, out[start:end], state)
            rc = self.fn(end - start, eps, *(a.ctypes.data if a is not None else None for a in args))
            if rc:
                raise RuntimeError(f"CPU GGML GDN failed ({rc})")
            prev = state
        return (out, state) if keep_state else out


class CpuHc:
    def __init__(self, library, exact=False):
        self.lib = ct.CDLL(str(library))
        self.fn = self.lib.q35_hc_exact if exact else self.lib.q35_cpu_hc
        self.fn.argtypes = (ct.c_int, ct.c_float, *(ct.c_void_p,) * 4, ct.c_bool, ct.c_void_p, ct.c_void_p)
        self.fn.restype = ct.c_int

    def __call__(self, residual, weights, name, eps, head=False):
        n = len(residual)
        if not 0 < n <= 512 or residual.size != n * 8192:
            raise ValueError("incorrect HC residual shape")
        data = np.ascontiguousarray(residual, dtype="f4")
        norm, down, up = [weights[name + suffix + ".weight"] for suffix in (
            "_norm", "_down" if head else "_down_inject", "_up")]
        if (norm.tensor_type.name != "F32" or norm.data.nbytes != 8192 * 4 or
                down.tensor_type.name != "BF16" or down.data.nbytes != 8192 * (256 if head else 260) * 2 or
                up.tensor_type.name != "BF16" or up.data.nbytes != 8192 * 256 * 2):
            raise ValueError("incorrect HC tensor geometry or type")
        gamma, wd, wu = (np.ascontiguousarray(w.data) for w in (norm, down, up))
        out = np.empty((n, 2048), dtype="f4")
        inj = None if head else np.empty((n, 4), dtype="f4")
        rc = self.fn(n, eps, data.ctypes.data, gamma.ctypes.data, wd.ctypes.data, wu.ctypes.data,
                     head, out.ctypes.data, inj.ctypes.data if inj is not None else None)
        if rc:
            raise RuntimeError(f"CPU GGML HC failed ({rc})")
        return out, inj


class CpuFfn:
    names = ("gate_inp", "gate_exps", "up_exps", "down_exps",
             "gate_shexp", "up_shexp", "down_shexp", "gate_inp_shexp")

    def __init__(self, library, repack=False, exact=False, independent_q6=False):
        self.lib = ct.CDLL(str(library))
        if independent_q6 and not exact:
            raise ValueError("independent Q6_K dispatch needs the scalar FFN replica")
        if independent_q6:
            self.fn = self.lib.q35_ffn_independent_q6
        else:
            self.fn = self.lib.q35_ffn_exact if exact else self.lib.q35_cpu_ffn
        self.fn.argtypes = (ct.c_int, ct.c_void_p, ct.POINTER(ct.c_void_p),
                            ct.POINTER(ct.c_int), ct.c_void_p, ct.c_void_p)
        if exact and not repack:
            raise ValueError("the exact FFN replica requires repacked dispatch")
        self.dispatch = () if exact else (repack,)
        if not exact:
            self.fn.argtypes += (ct.c_bool,)
        self.fn.restype = ct.c_int

    def __call__(self, x, matrices):
        n = len(x)
        if not 0 < n <= 512 or x.shape != (n, 2048):
            raise ValueError("incorrect FFN input geometry")
        x = np.ascontiguousarray(x, dtype="f4")
        weight = [matrices[k] for k in self.names]
        read_shapes = [(256,), (256, 512), (256, 512), (256, 2048), (512,), (512,), (2048,), (1,)]
        want_inputs = [2048, 2048, 2048, 512, 2048, 2048, 512, 2048]
        bufs = [np.ascontiguousarray(w.data) for w in weight]
        for a, shape, d, w in zip(bufs, read_shapes, want_inputs, weight, strict=True):
            bits = {"F32": d * 4, "Q4_K": d // 256 * 144, "Q6_K": d // 256 * 210}
            size = bits.get(w.tensor_type.name)
            if size is None or a.nbytes != int(np.prod(shape)) * size:
                raise ValueError(f"unsupported FFN tensor {w.name}")
        ptr = (ct.c_void_p * 8)(*(a.ctypes.data for a in bufs))
        types = (ct.c_int * 8)(*(w.tensor_type.value for w in weight))
        routed, shared = (np.empty_like(x) for _ in range(2))
        rc = self.fn(n, x.ctypes.data, ptr, types, routed.ctypes.data, shared.ctypes.data, *self.dispatch)
        if rc:
            raise RuntimeError(f"CPU GGML FFN failed ({rc})")
        return routed, shared


class CpuGraph:
    def __init__(self, library, repack=False):
        self.lib = ct.CDLL(str(library))
        self.project = self.lib.q35_cpu_project
        self.project.argtypes = (ct.c_int,) * 4 + (ct.c_void_p,) * 3 + (ct.c_bool,)
        self.project.restype = ct.c_int
        self.combine = self.lib.q35_cpu_scatter
        self.combine.argtypes = (ct.c_int,) + (ct.c_void_p,) * 4
        self.combine.restype = ct.c_int
        self.repack = repack

    def __call__(self, tensor, x):
        if x.ndim != 2 or not 0 < len(x) <= 512:
            raise ValueError("incorrect projection input shape")
        rows, d = x.shape
        w = np.ascontiguousarray(tensor.data)
        if w.ndim == 1 and tensor.tensor_type.name == "F32":
            w = w.reshape(1, -1)
        fmt = tensor.tensor_type.name
        block, blockbytes = {"F32": (1, 4), "BF16": (1, 2), "Q4_K": (256, 144), "Q6_K": (256, 210)}[fmt]
        if w.ndim != 2 or d % block or w.strides[0] != d // block * blockbytes:
            raise ValueError("incorrect projection weight layout")
        x = np.ascontiguousarray(x, dtype="f4")
        y = np.empty((rows, len(w)), dtype="f4")
        rc = self.project(d, len(w), rows, tensor.tensor_type.value, w.ctypes.data, x.ctypes.data, y.ctypes.data,
                          self.repack)
        if rc:
            raise RuntimeError(f"CPU GGML project failed ({rc})")
        return y

    def scatter(self, r, y, i):
        n = len(r)
        if not 0 < n <= 512 or r.size != n * 8192 or y.shape != (n, 2048) or i.shape != (n, 4):
            raise ValueError("incorrect scatter input shape")
        r, y, i = (np.ascontiguousarray(z, dtype="f4") for z in (r, y, i))
        output = np.empty((n, 4, 2048), dtype="f4")
        rc = self.combine(n, r.ctypes.data, y.ctypes.data, i.ctypes.data, output.ctypes.data)
        if rc:
            raise RuntimeError(f"CPU GGML scatter failed ({rc})")
        return output


class CpuPle:
    def __init__(self, library):
        self.lib = ct.CDLL(str(library))
        self.fn = self.lib.q35_cpu_ple
        self.fn.argtypes = (ct.c_int, ct.c_float) + (ct.c_void_p,) * 11
        self.fn.restype = ct.c_int

    def __call__(self, x, emb, weights, prefix, eps, history=None, keep_history=False):
        n = len(x)
        if not 0 < n <= 512 or x.size != n * 8192 or emb.shape != (n, 2048):
            raise ValueError("incorrect PLE input geometry")
        spec = (("key", "Q4_K", 8192 * 8 * 144), ("value", "Q4_K", 2048 * 8 * 144),
                ("conv1d", "BF16", 8192 * 4 * 2),
                *((f"norm_{n}", "F32", 8192 * 4) for n in ("key", "query", "conv")))
        values = [np.ascontiguousarray(x, dtype="f4"), np.ascontiguousarray(emb, dtype="f4")]
        for name, fmt, size in spec:
            w = weights[f"{prefix}_{name}.weight"]
            if w.tensor_type.name != fmt or w.data.nbytes != size:
                raise ValueError(f"unexpected PLE tensor {w.name}")
            values.append(np.ascontiguousarray(w.data))
        out = np.empty((n, 4, 2048), "f4")
        if history is not None and (history.shape != (8192, 9) or history.dtype != "f4" or not history.flags.c_contiguous):
            raise ValueError("incorrect PLE conv history")
        tail = np.empty((8192, 9), "f4") if keep_history else None
        rc = self.fn(n, eps, *(a.ctypes.data if a is not None else None for a in (*values, history, out, tail)))
        if rc:
            raise RuntimeError(f"CPU GGML PLE failed ({rc})")
        return (out, tail) if keep_history else out


class CpuAttention:
    def __init__(self, library):
        self.lib = ct.CDLL(str(library))
        self.fn = self.lib.q35_cpu_attn
        self.fn.argtypes = (ct.c_int,) * 2 + (ct.c_float,) * 3 + (ct.c_void_p,) * 6
        self.fn.restype = ct.c_int

    def __call__(self, qg, k, v, qn, kn, eps, base, scale):
        n = len(qg)
        kv = len(k)
        shapes = ((n, 8192), (kv, 512), (kv, 512), (256,), (256,))
        args = (qg, k, v, qn, kn)
        if not 0 < n <= kv <= 512 or any(a.shape != shape for a, shape in zip(args, shapes, strict=True)):
            raise ValueError("incorrect QSA shape")
        qg, k, v, qn, kn = (np.ascontiguousarray(a, dtype="f4") for a in args)
        out = np.empty((n, 4096), "f4")
        rc = self.fn(n, kv, eps, base, scale, *(a.ctypes.data for a in (qg, k, v, qn, kn, out)))
        if rc:
            raise RuntimeError(f"CPU GGML attention failed ({rc})")
        return out


def replay(model, capture, ids, cpu, library):
    ref = read_ref(capture, tokens(ids), 512)
    gdn, dot = CpuGdn(library), CpuDot(cpu)
    reader = GGUFReader(model)
    tensors = {t.name: t for t in reader.tensors}
    ep = reader.fields["qwen4exp.attention.layer_norm_rms_epsilon"]
    eps = np.float32(ep.parts[ep.data[0]][0])
    result = {}
    for layer in (0, 1, 2):
        p = f"blk.{layer}."
        q, ab, expected, bo = (ref[f"{k}-{layer}"] for k in
                               ("linear_attn_qkvz", "beta_alpha", "final_output", "linear_attn_out"))
        w = {k: dequantize(tensors[p + k].data, tensors[p + k].tensor_type)
             for k in ("ssm_conv1d.weight", "ssm_dt.bias", "ssm_a", "ssm_norm.weight")}
        seq, state = gdn(q, ab, w, eps, keep_state=True)
        split, split_state = gdn(q, ab, w, eps, (1, len(q) // 2), keep_state=True)
        result[layer] = {
            "dot_of_capture": score(bo, dot(tensors[p + "ssm_out.weight"], expected)),
            "numpy_projection": score(bo, dot(tensors[p + "ssm_out.weight"], gdn_first_layer(q, ab, w, eps))),
            "ggml_gdn": score(expected, seq),
            "ggml_projection": score(bo, dot(tensors[p + "ssm_out.weight"], seq)),
            "split_gdn": score(seq, split),
            "split_state": score(state.reshape(32, -1), split_state.reshape(32, -1)),
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("model", "capture", "ids", "cpu", "library"):
        p.add_argument(n, type=Path)
    a = p.parse_args()
    print(json.dumps(replay(a.model, a.capture, a.ids, a.cpu, a.library), indent=2, allow_nan=False))

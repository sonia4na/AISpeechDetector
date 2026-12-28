"""Quantize UTMOS22-strong (fp32 ONNX) to int8 weights for the browser.

Only MatMul/Gemm weights are quantized (dynamic activation quantization). Convolutions,
LSTM and LayerNorm stay fp32 compute, but their large weights are stored as fp16 and cast back
to fp32 at load time (Cast nodes), which roughly halves the remaining fp32 payload.

  python tools/quantize_utmos.py [--src build/src/utmos22_strong.fp32.onnx] [--out ...] [--per-channel] [--no-fp16-weights]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization import QuantType, quantize_dynamic


def store_weights_as_fp16(path: Path, min_elements: int = 1024) -> int:
    model = onnx.load(str(path))
    graph = model.graph
    casts, kept, converted = [], [], 0
    for init in graph.initializer:
        arr = numpy_helper.to_array(init) if init.data_type == TensorProto.FLOAT else None
        if arr is None or arr.size < min_elements:
            kept.append(init)
            continue
        half = numpy_helper.from_array(arr.astype(np.float16), init.name + "__fp16")
        kept.append(half)
        casts.append(helper.make_node("Cast", [half.name], [init.name], to=TensorProto.FLOAT, name=init.name + "__cast"))
        converted += 1
    del graph.initializer[:]
    graph.initializer.extend(kept)
    nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend(casts + nodes)
    onnx.save(model, str(path))
    return converted


def quantize(src: Path, out: Path, per_channel: bool = False, fp16_weights: bool = True,
             ops: tuple[str, ...] = ("MatMul", "Gemm")) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(
        str(src),
        str(out),
        weight_type=QuantType.QInt8,
        per_channel=per_channel,
        op_types_to_quantize=list(ops),
    )
    if fp16_weights:
        print("fp16-stored initializers:", store_weights_as_fp16(out))
    print(f"{src.stat().st_size / 1e6:.1f} MB -> {out.stat().st_size / 1e6:.1f} MB ({out})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("build/src/utmos22_strong.fp32.onnx"))
    ap.add_argument("--out", type=Path, default=Path("build/models/utmos22_strong.int8h.onnx"))
    ap.add_argument("--per-channel", action="store_true")
    ap.add_argument("--no-fp16-weights", action="store_true")
    ap.add_argument("--ops", nargs="+", default=["MatMul", "Gemm"])
    args = ap.parse_args()
    quantize(args.src, args.out, args.per_channel, not args.no_fp16_weights, tuple(args.ops))


if __name__ == "__main__":
    main()

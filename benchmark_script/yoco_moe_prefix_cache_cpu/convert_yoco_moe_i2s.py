#!/usr/bin/env python3
"""Convert the generated YOCO-MoE F16 GGUF to native row-scaled I2_S.

Run with python3 -I. Only the 184 matrix roles selected by the original YOCO
I2_S conversion are quantized; all other tensors, including embeddings, retain
exact input bytes/dtypes. The input is read-only and the output must be new.

Numerics match the original BITNET_I2S_PER_ROW=1 native converter:
  alpha = max(max(abs(row)), 1e-5)
  t = C_round(clip(float64(row) * (1 / alpha), -0.99, 0.99) * 1.5)
  decoded_weight = t * float32(alpha)
C_round rounds half away from zero. This is NOT Qwen absmean quantization, nor
the generator's weight_quant_ternary helper (which emits alpha / 1.5). Already
ternary shared YOCO K/V rows retain their stored nonzero amplitude.

Packing follows utils/convert-qwen36-to-gguf-bitnet.py at BitNet 518bfec:
128-element interleaved lanes, then M little-endian F32 scales, then padding
to 32 bytes PER EXPERT. No ggml_row_size-based tensor or expert strides.
"""
from __future__ import annotations

import argparse
import importlib
import logging
import mmap
import os
from pathlib import Path
import re
import sys
import tempfile

sys.dont_write_bytecode = True
import numpy as np

ROOT = Path("/data2/huangxin/yoco_moe_cache_experiments")
LLAMA_COMMIT = "373971d12e8bf094fac91667e42d732b5051f3bd"
LAYOUT = "i2_s_row_scale_v1"
METHOD = "ternaryseq_row_absmax_floor_1e-5_c_round_clip_0.99_mul_1.5_store_alpha_v1"
CHUNK_ELEMENTS = 1 << 20
MATRIX_ROLES = {
    "attn_q", "attn_k", "attn_v", "attn_output", "attn_gate",
    "ffn_gate_up_exps", "ffn_down_exps",
    "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp",
}
GLOBAL_MATRICES = {
    "emb_proj_in.weight", "emb_proj_out.weight",
    "yoco_cross_k.weight", "yoco_cross_v.weight",
}
UPDATES = {
    "general.file_type": 41,
    "general.quantization_version": 2,
    "bitnet.tensor_data_layout": LAYOUT,
    "bitnet.weight_quantization_method": METHOD,
}
logger = logging.getLogger("yoco-moe-i2s")


def load_gguf(gguf_py: Path | None = None):
    """Use the archived runtime, never an ambient or original-checkout gguf."""
    if gguf_py is None:
        runtime = dict(line.split("\t", 1) for line in
                       (ROOT / "bin/runtime.tsv").read_text().splitlines() if "\t" in line)
        if runtime.get("llama_commit") != LLAMA_COMMIT:
            raise ValueError("Rebuild the corrected 373971d CPU runtime first, or pass --gguf-py")
        gguf_py = Path(runtime["source_dir"]) / "3rdparty/llama.cpp/gguf-py"
    gguf_py = gguf_py.resolve(strict=True)
    if not (gguf_py / "gguf/__init__.py").is_file():
        raise ValueError(f"Not a gguf-py directory: {gguf_py}")
    sys.path.insert(0, str(gguf_py))
    gguf = importlib.import_module("gguf")
    if Path(gguf.__file__).resolve().parent != gguf_py / "gguf":
        raise ValueError("A different gguf module is already imported")
    return gguf


def selected(name: str) -> bool:
    match = re.fullmatch(r"blk\.\d+\.(.+)\.weight", name)
    return name in GLOBAL_MATRICES or (match is not None and match[1] in MATRIX_ROLES)


def packed_extent(shape: tuple[int, ...]) -> tuple[int, int, int]:
    if len(shape) not in (2, 3) or any(n <= 0 for n in shape) or shape[-1] % 128:
        raise ValueError(f"I2_S requires [M,K] or [E,M,K], K divisible by 128: {shape}")
    rows, cols = shape[-2:]
    packed = rows * cols // 4
    stride = (packed + rows * 4 + 31) // 32 * 32
    experts = shape[0] if len(shape) == 3 else 1
    return packed, stride, experts * stride


def quantize_to_i2_s(weight: np.ndarray) -> np.ndarray:
    """One packed tensor in memory; float/code temporaries are bounded row chunks."""
    packed_size, stride, nbytes = packed_extent(weight.shape)
    if not np.issubdtype(weight.dtype, np.floating):
        raise ValueError("I2_S requires floating-point input")
    matrices = weight[None, ...] if weight.ndim == 2 else weight
    result = np.zeros(nbytes, dtype=np.uint8).reshape(len(matrices), stride)
    rows, cols = weight.shape[-2:]
    rows_per_chunk = max(1, CHUNK_ELEMENTS // cols)
    for expert, matrix in enumerate(matrices):
        scales_out = result[expert, packed_size:packed_size + 4 * rows].view("<f4")
        for first in range(0, rows, rows_per_chunk):
            block = np.array(matrix[first:first + rows_per_chunk], dtype=np.float64, copy=True)
            if not np.isfinite(block).all():
                raise ValueError("I2_S cannot quantize non-finite weights")
            alpha = np.maximum(np.abs(block).max(axis=1), 1e-5)
            scales = alpha.astype("<f4")
            if not np.isfinite(scales).all():
                raise ValueError("I2_S row scale overflow")
            scales_out[first:first + len(block)] = scales
            block *= (1.0 / alpha)[:, None]
            np.clip(block, -0.99, 0.99, out=block)
            block *= 1.5
            # In [-1.485, 1.485], these thresholds are exactly C round(),
            # including ties. np.rint() would incorrectly use ties-to-even.
            codes = np.ones(block.shape, dtype=np.uint8)
            codes[block >= 0.5] = 2
            codes[block <= -0.5] = 0
            codes = codes.reshape(-1, 4, 32)
            packed = ((codes[:, 0] << 6) | (codes[:, 1] << 4)
                      | (codes[:, 2] << 2) | codes[:, 3])
            start = first * cols // 4
            result[expert, start:start + packed.size] = packed.reshape(-1)
        if isinstance(weight, np.memmap):
            # Read-only pages can be faulted back in; do not retain all 63 GB in RSS.
            weight._mmap.madvise(mmap.MADV_DONTNEED)
    return result.reshape(-1)


def check_extents(reader) -> None:
    """Check every payload, including unquantized ones, without touching weights."""
    end = reader.data_offset
    for tensor in sorted(reader.tensors, key=lambda t: t.data_offset):
        if (tensor.data_offset < end or tensor.data_offset % reader.alignment
                or tensor.data_offset + tensor.n_bytes > reader.data.size
                or tensor.data.nbytes != tensor.n_bytes):
            raise ValueError(f"Truncated, overlapping or misaligned tensor: {tensor.name}")
        end = tensor.data_offset + tensor.n_bytes


def copy_metadata(reader, writer, gguf) -> None:
    for name, field in reader.fields.items():
        if name.startswith("GGUF.") or name == "general.architecture" or name in UPDATES:
            continue
        # Preserve string bytes (including vocabulary), scalar types and array subtypes.
        if field.types == [gguf.GGUFValueType.STRING]:
            value = field.parts[field.data[0]].tobytes()
        elif field.types == [gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.STRING]:
            value = [field.parts[i].tobytes() for i in field.data]
        else:
            value = field.contents()
        writer.add_key_value(name, value, field.types[0],
                             sub_type=field.types[1] if len(field.types) == 2 else None)
    for name, value in UPDATES.items():
        writer.add_key_value(name, value, gguf.GGUFValueType.STRING if isinstance(value, str)
                             else gguf.GGUFValueType.UINT32)


def source_identity(path: Path) -> tuple[int, ...]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def verify_output(reader, source, gguf) -> None:
    check_extents(reader)
    if len(reader.tensors) != len(source.tensors):
        raise ValueError("Output tensor count changed")
    end = reader.data_offset
    for tensor, original in zip(reader.tensors, source.tensors):
        shape = tuple(int(n) for n in original.shape[::-1])
        quantized = selected(original.name)
        expected_type = gguf.GGMLQuantizationType.I2_S if quantized else original.tensor_type
        if (tensor.name != original.name or tuple(tensor.shape[::-1]) != shape
                or tensor.tensor_type != expected_type or tensor.data_offset != end):
            raise ValueError(f"Output tensor descriptor mismatch: {original.name}")
        if quantized:
            packed, stride, nbytes = packed_extent(shape)
            if tensor.n_bytes != nbytes:
                raise ValueError(f"Wrong packed expert stride: {tensor.name}")
            experts = tensor.data.reshape(-1, stride)
            scales = experts[:, packed:packed + shape[-2] * 4].view("<f4")
            if (not np.isfinite(scales).all() or (scales <= 0).any()
                    or experts[:, packed + shape[-2] * 4:].any()):
                raise ValueError(f"Invalid I2_S scales or expert padding: {tensor.name}")
        elif tensor.n_bytes != original.n_bytes:
            raise ValueError(f"Unquantized extent changed: {tensor.name}")
        end += (tensor.n_bytes + reader.alignment - 1) // reader.alignment * reader.alignment
    if end != reader.data.size:
        raise ValueError("Output file extent does not match padded tensor extents")


def convert(f16_model: Path, output: Path, gguf) -> None:
    if f16_model.resolve() == output.resolve():
        raise ValueError("Input and output must differ")
    if os.path.lexists(output):
        raise FileExistsError(f"Refusing existing output or symlink: {output}")
    identity = source_identity(f16_model)
    reader = gguf.GGUFReader(f16_model, mode="r")
    if (reader.endianess != gguf.GGUFEndian.LITTLE
            or reader.fields["general.architecture"].contents() != "bitnet"
            or reader.fields["general.file_type"].contents() != 1):
        raise ValueError("Expected the little-endian bitnet F16 GGUF")
    check_extents(reader)
    plans = []
    for tensor in reader.tensors:
        if tensor.tensor_type not in (gguf.GGMLQuantizationType.F16, gguf.GGMLQuantizationType.F32):
            raise ValueError(f"Input must contain only F16/F32 tensors: {tensor.name}")
        shape = tuple(int(n) for n in tensor.shape[::-1])
        quantized = selected(tensor.name)
        nbytes = packed_extent(shape)[2] if quantized else tensor.n_bytes
        plans.append((tensor, shape, quantized, nbytes))
    if not any(plan[2] for plan in plans):
        raise ValueError("No YOCO I2_S matrix roles found")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".yoco-i2s-", dir=output.parent) as staging:
        staged = Path(staging) / "model.gguf"
        writer = gguf.GGUFWriter(staged, "bitnet")
        writer.data_alignment = int(reader.alignment)
        try:
            copy_metadata(reader, writer, gguf)
            for tensor, shape, quantized, nbytes in plans:
                qtype = gguf.GGMLQuantizationType.I2_S if quantized else tensor.tensor_type
                writer.add_tensor_info(tensor.name, shape, tensor.data.dtype, nbytes, raw_dtype=qtype)
            writer.write_header_to_file()
            os.chmod(staged, 0o600)
            writer.write_kv_data_to_file()
            writer.write_ti_data_to_file()
            for index, (tensor, _, quantized, nbytes) in enumerate(plans, 1):
                if quantized:
                    data = quantize_to_i2_s(tensor.data)
                else:
                    data = tensor.data
                    flat = data.reshape(-1)
                    for start in range(0, flat.size, CHUNK_ELEMENTS):
                        if not np.isfinite(flat[start:start + CHUNK_ELEMENTS]).all():
                            raise ValueError(f"Non-finite input: {tensor.name}")
                # Exactly one call per descriptor, NOT per expert or row chunk.
                writer.write_tensor_data(data)
                del data
                reader.data._mmap.madvise(mmap.MADV_DONTNEED)
                logger.info("[%d/%d] %s: %s, %d bytes", index, len(plans), tensor.name,
                            "I2_S" if quantized else tensor.tensor_type.name, nbytes)
            writer.flush()
            os.fsync(writer.fout[0].fileno())
        finally:
            writer.close()
        verified = gguf.GGUFReader(staged, mode="r")
        verify_output(verified, reader, gguf)
        if source_identity(f16_model) != identity:
            raise ValueError("Input changed during conversion; refusing publication")
        # Atomic no-replace publication on the same filesystem, including races.
        os.link(staged, output)
    logger.info("Published new model: %s", output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--f16-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gguf-py", type=Path,
                        help="Corrected archived gguf-py directory; default: ROOT/bin/runtime.tsv")
    args = parser.parse_args()
    if not sys.flags.isolated:
        parser.error("Run this script with python3 -I")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    convert(args.f16_model, args.output, load_gguf(args.gguf_py))


if __name__ == "__main__":
    main()

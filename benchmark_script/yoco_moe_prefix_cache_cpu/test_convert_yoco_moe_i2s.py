#!/usr/bin/env python3
"""Focused fixtures only: python3 -I test_convert_yoco_moe_i2s.py [-v] [--gguf-py PATH]."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.dont_write_bytecode = True
import numpy as np

SPEC = importlib.util.spec_from_file_location(
    "convert_yoco_moe_i2s", Path(__file__).with_name("convert_yoco_moe_i2s.py"))
converter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(converter)
gguf = None


def setUpModule():
    global gguf
    if gguf is None:
        gguf = converter.load_gguf()


def reference_row(row):
    """Scalar reference for the c7 native per-row numeric rule, not the packer."""
    alpha = max(1e-5, *(abs(float(value)) for value in row))
    codes = []
    for value in row:
        value = min(0.99, max(-0.99, float(value) * (1.0 / alpha))) * 1.5
        magnitude = abs(value)
        rounded = math.floor(magnitude) + (magnitude - math.floor(magnitude) >= 0.5)
        codes.append(-rounded if value < 0 else rounded)
    return np.array(codes, dtype=np.int8), np.float32(alpha)


def unpack_row(payload, shape, expert, row):
    """Decode by scalar canonical CPU indices, independently of NumPy reshape packing."""
    rows, cols = shape[-2:]
    weight_bytes = rows * cols // 4
    stride = ((weight_bytes + 4 * rows + 31) // 32) * 32
    base = expert * stride
    codes = []
    for col in range(cols):
        index = row * cols + col
        block, position = divmod(index, 128)
        lane, byte = divmod(position, 32)
        code = (int(payload[base + block * 32 + byte]) >> (6 - 2 * lane)) & 3
        if code == 3:
            raise AssertionError("Reserved I2_S code 3")
        codes.append(code - 1)
    scale = struct.unpack_from("<f", payload, base + weight_bytes + row * 4)[0]
    return np.array(codes, dtype=np.int8), np.float32(scale)


class PackingTests(unittest.TestCase):
    def test_lanes_expert_stride_and_roundtrip(self):
        shape = (128, 3, 256)  # Each expert needs 20 bytes of end padding.
        weight = np.random.default_rng(13).normal(size=shape).astype(np.float16)
        weight *= np.arange(1, 129, dtype=np.float16)[:, None, None]
        with mock.patch.object(converter, "CHUNK_ELEMENTS", 256):
            payload = converter.quantize_to_i2_s(weight)
        packed, stride, total = converter.packed_extent(shape)
        self.assertEqual((packed, stride, total), (192, 224, 128 * 224))
        self.assertEqual(payload.nbytes, total)
        for expert in (0, 1, 31, 32, 33, 127):
            for row in (0, shape[1] - 1):
                got, scale = unpack_row(payload, shape, expert, row)
                expected, expected_scale = reference_row(weight[expert, row])
                np.testing.assert_array_equal(got, expected)
                self.assertEqual(scale, expected_scale)
                np.testing.assert_array_equal(got * scale, expected * expected_scale)
            self.assertFalse(payload[expert * stride + packed + shape[1] * 4:(expert + 1) * stride].any())

    def test_c_round_ties_zero_tiny_and_preternary(self):
        weight = np.zeros((5, 128), dtype=np.float32)
        weight[0, :7] = [3, 1, -1, np.nextafter(np.float32(1), np.float32(0)),
                         np.nextafter(np.float32(-1), np.float32(0)), -3, 0]
        weight[2, :3] = [1e-7, -1e-7, 0]
        weight[3] = np.resize(np.array([-2.705078125, 0, 2.705078125]), 128)
        weight[4, :3] = [-65504, 65504, 0]
        payload = converter.quantize_to_i2_s(weight)
        for row in range(len(weight)):
            got, scale = unpack_row(payload, weight.shape, 0, row)
            expected, expected_scale = reference_row(weight[row])
            np.testing.assert_array_equal(got, expected)
            self.assertEqual(scale, expected_scale)
        ties, scale = unpack_row(payload, weight.shape, 0, 0)
        np.testing.assert_array_equal(ties[:7], [1, 1, -1, 0, 0, -1, 0])
        self.assertEqual(scale, 3)  # NOT alpha / 1.5 and NOT absmean.
        codes, scale = unpack_row(payload, weight.shape, 0, 3)
        np.testing.assert_array_equal(codes * scale, weight[3])
        _, zero_scale = unpack_row(payload, weight.shape, 0, 1)
        self.assertEqual(zero_scale, np.float32(1e-5))

    def test_known_lane_bytes(self):
        weight = np.concatenate([np.full(32, -1), np.zeros(32), np.ones(32), np.zeros(32)])
        payload = converter.quantize_to_i2_s(weight.astype(np.float16)[None, :])
        np.testing.assert_array_equal(payload[:32], np.full(32, 0b00011001, dtype=np.uint8))

    def test_bad_shapes_types_and_nonfinite(self):
        for shape in ((128,), (0, 128), (2, 64), (1, 1, 1, 128)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                converter.quantize_to_i2_s(np.zeros(shape, dtype=np.float16))
        with self.assertRaises(ValueError):
            converter.quantize_to_i2_s(np.zeros((2, 128), dtype=np.int32))
        for value in (np.nan, np.inf, -np.inf):
            weight = np.zeros((2, 128), dtype=np.float32)
            weight[-1, -1] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "non-finite"):
                converter.quantize_to_i2_s(weight)


class ConversionTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="test-yoco-i2s-")
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.source = self.root / "f16.gguf"
        self.output = self.root / "new.gguf"
        rng = np.random.default_rng(7)
        self.tensors = {
            "token_embd.weight": rng.normal(size=(4, 128)).astype(np.float16),
            "blk.0.ffn_gate_up_exps.weight": rng.normal(size=(128, 3, 128)).astype(np.float16),
            "blk.0.attn_q.weight": rng.normal(size=(3, 128)).astype(np.float16),
            "yoco_cross_k.weight": np.resize(np.array([-2.5, 0, 2.5], dtype=np.float16), (3, 128)),
            "blk.0.ffn_gate_inp.weight": rng.normal(size=(3, 128)).astype(np.float16),
            "blk.0.ffn_gate_inp_shexp.weight": rng.normal(size=(1, 128)).astype(np.float16),
            "blk.0.ffn_gate_up_exps_act_scale.weight": np.ones((128, 128), dtype=np.float32),
            "output_norm.weight": np.array([-0.0, 1, 2], dtype=np.float16),
        }

    def write_source(self):
        writer = gguf.GGUFWriter(self.source, "bitnet")
        writer.add_file_type(1)
        writer.add_name("YOCO fixture")
        writer.add_uint32("general.alignment", 64)
        writer.data_alignment = 64
        writer.add_uint32("bitnet.expert_count", 128)
        writer.add_key_value("tokenizer.ggml.tokens", [b"zero", b"\xff", b"three"],
                             gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.STRING)
        writer.add_key_value("tokenizer.ggml.scores", [-1.25, -0.0, 3.5],
                             gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.FLOAT32)
        writer.add_key_value("fixture.uint16", [0, 65535], gguf.GGUFValueType.ARRAY,
                             gguf.GGUFValueType.UINT16)
        writer.add_bool("fixture.bool", True)
        writer.add_key_value("fixture.empty_string", b"", gguf.GGUFValueType.STRING)
        for name, data in self.tensors.items():
            writer.add_tensor(name, data)
        try:
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
        finally:
            writer.close()

    def test_fixture_conversion_preserves_source_metadata_and_unquantized(self):
        self.write_source()
        before = self.source.read_bytes()
        identity = converter.source_identity(self.source)
        converter.convert(self.source, self.output, gguf)
        self.assertEqual(hashlib.sha256(before).digest(), hashlib.sha256(self.source.read_bytes()).digest())
        self.assertEqual(identity, converter.source_identity(self.source))
        src = gguf.GGUFReader(self.source, mode="r")
        dst = gguf.GGUFReader(self.output, mode="r")
        self.assertFalse(src.data.flags.writeable)
        converter.verify_output(dst, src, gguf)
        for name, field in src.fields.items():
            if name.startswith("GGUF.") or name in converter.UPDATES:
                continue
            other = dst.fields[name]
            self.assertEqual(field.types, other.types)
            self.assertEqual(b"".join(p.tobytes() for p in field.parts),
                             b"".join(p.tobytes() for p in other.parts), name)
        for key, value in converter.UPDATES.items():
            self.assertEqual(dst.fields[key].contents(), value)
        for original, converted in zip(src.tensors, dst.tensors):
            if converter.selected(original.name):
                self.assertEqual(converted.tensor_type, gguf.GGMLQuantizationType.I2_S)
                matrices = original.data[None, ...] if original.data.ndim == 2 else original.data
                for expert in sorted({0, min(1, len(matrices) - 1), min(32, len(matrices) - 1), len(matrices) - 1}):
                    for row in (0, matrices.shape[1] - 1):
                        got, scale = unpack_row(converted.data, original.data.shape, expert, row)
                        expected, expected_scale = reference_row(matrices[expert, row])
                        np.testing.assert_array_equal(got, expected)
                        self.assertEqual(scale, expected_scale)
            else:
                self.assertEqual(original.tensor_type, converted.tensor_type)
                self.assertEqual(original.data.tobytes(), converted.data.tobytes(), original.name)
        self.assertEqual(list(self.root.glob(".yoco-i2s-*")), [])

    def test_isolated_cli_does_not_write_archived_bytecode(self):
        self.write_source()
        gguf_py = Path(gguf.__file__).parent.parent
        before = set(gguf_py.rglob("*.pyc"))
        command = [sys.executable, "-I", str(Path(converter.__file__)),
                   "--f16-model", str(self.source), "--output", str(self.output),
                   "--gguf-py", str(gguf_py)]
        result = subprocess.run(command, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(self.output.is_file())
        self.assertEqual(before, set(gguf_py.rglob("*.pyc")))
        result = subprocess.run(command, capture_output=True, text=True, timeout=30)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Refusing existing output", result.stderr)
        with self.assertRaisesRegex(ValueError, "F16 GGUF"):
            converter.convert(self.output, self.root / "requantized.gguf", gguf)

    def test_role_selection(self):
        for role in converter.MATRIX_ROLES:
            self.assertTrue(converter.selected(f"blk.19.{role}.weight"))
        for name in converter.GLOBAL_MATRICES:
            self.assertTrue(converter.selected(name))
        for name in ("token_embd.weight", "output.weight", "blk.0.attn_norm.weight",
                     "blk.0.ffn_gate_inp.weight", "blk.0.ffn_gate_inp_shexp.weight",
                     "blk.0.ffn_gate_up_exps_act_scale.weight", "blk.0.attn_q.bias"):
            self.assertFalse(converter.selected(name), name)

    def test_existing_output_input_alias_and_symlinks(self):
        self.write_source()
        self.output.write_bytes(b"original output")
        with self.assertRaises(FileExistsError):
            converter.convert(self.source, self.output, gguf)
        self.assertEqual(self.output.read_bytes(), b"original output")
        with self.assertRaisesRegex(ValueError, "must differ"):
            converter.convert(self.source, self.source, gguf)
        self.output.unlink()
        self.output.symlink_to(self.root / "missing")
        with self.assertRaises(FileExistsError):
            converter.convert(self.source, self.output, gguf)
        self.output.unlink()
        os.link(self.source, self.output)
        with self.assertRaises(FileExistsError):
            converter.convert(self.source, self.output, gguf)

    def test_publication_race_never_overwrites(self):
        self.write_source()
        original_link = os.link

        def race(source, output):
            Path(output).write_bytes(b"racing writer")
            original_link(source, output)

        with mock.patch.object(converter.os, "link", side_effect=race), self.assertRaises(FileExistsError):
            converter.convert(self.source, self.output, gguf)
        self.assertEqual(self.output.read_bytes(), b"racing writer")
        self.assertEqual(list(self.root.glob(".yoco-i2s-*")), [])

    def test_nonfinite_quantized_and_unquantized_fail_without_publication(self):
        for name in ("blk.0.ffn_gate_up_exps.weight", "output_norm.weight"):
            with self.subTest(name=name):
                saved = self.tensors[name].copy()
                self.tensors[name].flat[-1] = np.nan
                self.write_source()
                before = self.source.read_bytes()
                with self.assertRaisesRegex(ValueError, "[Nn]on-finite"):
                    converter.convert(self.source, self.output, gguf)
                self.assertFalse(self.output.exists())
                self.assertEqual(before, self.source.read_bytes())
                self.assertEqual(list(self.root.glob(".yoco-i2s-*")), [])
                self.tensors[name] = saved

    def test_source_change_refuses_publication(self):
        self.write_source()
        identity = converter.source_identity(self.source)
        with mock.patch.object(converter, "source_identity", side_effect=[identity, (*identity[:-1], 0)]):
            with self.assertRaisesRegex(ValueError, "Input changed"):
                converter.convert(self.source, self.output, gguf)
        self.assertFalse(self.output.exists())

    def test_output_rejects_bad_padding_and_truncated_expert_extent(self):
        self.write_source()
        converter.convert(self.source, self.output, gguf)
        src = gguf.GGUFReader(self.source, mode="r")
        dst = gguf.GGUFReader(self.output, mode="r+")
        tensor = next(t for t in dst.tensors if t.name == "blk.0.ffn_gate_up_exps.weight")
        packed, stride, _ = converter.packed_extent((128, 3, 128))
        tensor.data[127 * stride + packed + 12] = 1
        with self.assertRaisesRegex(ValueError, "padding"):
            converter.verify_output(dst, src, gguf)
        tensor.data[127 * stride + packed + 12] = 0
        dst.data.flush()
        truncated = self.root / "truncated.gguf"
        truncated.write_bytes(self.output.read_bytes()[:tensor.data_offset + 32 * stride])
        with self.assertRaisesRegex(ValueError, "[Tt]runcated|reshape"):
            gguf.GGUFReader(truncated, mode="r")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--gguf-py", type=Path)
    args, remaining = parser.parse_known_args()
    if not sys.flags.isolated:
        raise SystemExit("Run tests with python3 -I")
    gguf = converter.load_gguf(args.gguf_py)
    unittest.main(argv=[sys.argv[0], *remaining])

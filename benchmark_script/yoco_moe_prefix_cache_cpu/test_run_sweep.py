#!/usr/bin/env python3
"""Host-only runner tests; every model, source snapshot, probe and result is a fixture."""
import contextlib
import csv
import hashlib
import importlib.util
import io
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.dont_write_bytecode = True
SPEC = importlib.util.spec_from_file_location("yoco_prefix_sweep_runner", Path(__file__).with_name("run_sweep.py"))
runner = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = runner
SPEC.loader.exec_module(runner)
ARTIFACT_ROOT = Path("/data2/huangxin/yoco_moe_cache_experiments")
FIXTURE_PARENT = ARTIFACT_ROOT / "tests"
PP = [128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131077, 262144,
      128, 256, 512, 1024, 2048]
REAL_RUN = subprocess.run


def tsv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.reader(handle, delimiter="\t"))


def write_tsv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle, delimiter="\t", lineterminator="\n").writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class RunnerTests(unittest.TestCase):
    def setUp(self):
        FIXTURE_PARENT.mkdir(parents=True, exist_ok=True)
        self.fixture = Path(tempfile.mkdtemp(prefix="sweep-runner.", dir=FIXTURE_PARENT))
        self.root = self.fixture / "artifacts"
        (self.root / "bin").mkdir(parents=True)
        self.probe = self.root / "bin/yoco-moe-prefix-snapshot"
        self.probe.write_text("fixture probe, not a real model executable\n")
        self.probe.chmod(0o700)
        self.source_dir = self.root / "sources/BitNet"
        self.source = self.source_dir / "3rdparty/llama.cpp/src/models/bitnet.cpp"
        self.source.parent.mkdir(parents=True)
        self.source.write_text("fixture archived llama source\n")
        self.outer_kernel = self.source_dir / "include/bitnet-lut.h"
        self.outer_kernel.parent.mkdir()
        self.outer_kernel.write_text("fixture archived outer CPU kernel\n")
        self.source_manifest = self.root / "bin/source.sha256"
        self.source_manifest.write_text("".join(f"{digest(path)}  {path.relative_to(self.source_dir)}\n"
                                                  for path in (self.source, self.outer_kernel)))
        self.core = self.fixture / "mock-snapshot_store.hpp"
        self.core.write_text("fixture probe core source\n")
        self.library = self.root / "builds/cpu/bin/libggml-cpu.so"
        self.library.parent.mkdir(parents=True)
        self.library.write_text("fixture CPU library, not executable code\n")
        self.wrapper = self.fixture / "benchmark_yoco_moe_prefix_cache_cpu.sh"
        self.wrapper.write_text('Prefill_PROMPTS="128,256"\n')
        self.runtime_info = self.root / "bin/runtime.tsv"
        write_tsv(self.runtime_info, [
            ["key", "value"], ["source_dir", str(self.source_dir)],
            ["source_manifest", str(self.source_manifest)], ["lib_dir", str(self.library.parent)],
            ["bitnet_commit", runner.EXPECTED_BITNET_COMMIT], ["llama_commit", runner.EXPECTED_LLAMA_COMMIT],
            ["patch_sha256", "a" * 64],
        ])
        self.manifest = self.root / "bin/runtime.sha256"
        self.runtime_files = (self.probe, self.runtime_info, self.source_manifest, self.core, self.library)
        self.refresh_runtime_manifest()
        self.f16, self.i2s = self.fixture / "mock F16.gguf", self.fixture / "mock I2_S.gguf"
        self.f16.write_text("NOT WEIGHTS: F16 fixture\n")
        self.i2s.write_text("NOT WEIGHTS: I2_S fixture\n")
        self.commands, self.calls, self.hashes, self.bindings = [], [], [], []
        self.runtime_checks = self.source_checks = 0
        self.after_probe = self.on_check = self.mutate_native = None
        self.fail_at = self.hash_change = self.spawn_error = None
        self.extra_context = self.real_noise = False
        for key, value in (("ROOT", self.root), ("MANIFEST", self.manifest), ("RUNTIME_INFO", self.runtime_info)):
            patcher = mock.patch.object(runner, key, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = mock.patch.object(runner.subprocess, "run", side_effect=self.fake_process)
        patcher.start()
        self.addCleanup(patcher.stop)

    def refresh_runtime_manifest(self):
        self.manifest.write_text("".join(f"{digest(path)}  {path}\n" for path in self.runtime_files))

    def argv(self, lengths=PP, performance_only=False, **updates):
        values = {"probe": str(self.probe), "f16-model": str(self.f16), "i2s-model": str(self.i2s),
                  "threads": "4", "numa-node": "none", "pp-lengths": ",".join(map(str, lengths)),
                  "repetitions": "3", "warmup": "1"}
        values.update(updates)
        args = [item for key, value in values.items() if value is not None for item in ("--" + key, str(value))]
        return args + (["--performance-only"] if performance_only else [])

    def invoke(self, lengths=PP, **updates):
        stdout, stderr = io.StringIO(), io.StringIO()
        before = set((self.root / "runs").glob("sweep.*"))
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = runner.main(self.argv(lengths, **updates))
        sweeps = list(set((self.root / "runs").glob("sweep.*")) - before)
        return code, stdout.getvalue(), stderr.getvalue(), sweeps[0] if len(sweeps) == 1 else None

    def native_files(self, options):
        directory = Path(options["--output-dir"])
        pp = int(options["--prefix-tokens"]) + 1
        repetitions = options["--repetitions"]
        performance_only = "--performance-only" in options
        metric_units = runner.PERFORMANCE_METRICS if performance_only else runner.METRICS
        na_metrics = runner.PERFORMANCE_NA_METRICS if performance_only else runner.NA_METRICS
        rows = [list(runner.NATIVE_FIELDS)]
        for mode_index, mode in enumerate(runner.MODES):
            for metric_index, (metric, unit) in enumerate(metric_units.items()):
                na = metric in na_metrics
                mean = "NA" if na else str(10 * (mode_index + 1) + metric_index + 0.125)
                if performance_only and metric == "host_validation_ms":
                    mean = "0"
                deviation = "NA" if na else ("0" if repetitions == "1" else "0.25")
                rows.append([mode, metric, unit, repetitions, repetitions,
                             "not_applicable" if na else "pass", mean, deviation])
        write_tsv(directory / "summary.tsv", rows)
        ctx = min(262144, int(options["--ctx-size"]) + (256 if self.extra_context else 0))
        metadata = {
            "benchmark_status": "complete",
            "model_parity": "not_checked_performance_only" if performance_only else "passed_for_this_case_and_recorded_trials_only",
            "validation_mode": "performance_only" if performance_only else "logits_and_tokens",
            "test": f"pp{pp}", "workload": "prefill-timing-only" if performance_only else "prefill-only",
            "prompt_tokens": str(pp), "sampled_outputs_per_request": "0" if performance_only else "1",
            "decode_forwards_per_request": "0",
            "repetitions_per_mode": repetitions, "warmup_per_mode": options["--warmup"],
            "threads": options["--threads"], "backend": "cpu", "numa_node": options["--numa-node"],
            "n_gpu_layers": "0", "offload_kqv": "false", "op_offload": "false",
            "model": options["--model"], "model_sha256": options["--model-sha256"],
            "io_mode": "io_uring+O_DIRECT", "storage_backend": "ssd",
            "runtime_id": options["--runtime-id"], "context_actual": str(ctx),
        }
        write_tsv(directory / "metadata.tsv", [["key", "value"], *metadata.items()])
        for name in ("results.tsv", "continuations.tsv"):
            (directory / name).write_text("MOCK ONLY\n")
        (directory / "cache").mkdir()

    def fake_process(self, command, **kwargs):
        command = list(map(str, command))
        self.commands.append(command)
        if command[0] == "sha256sum":
            if command[1] == "--":
                path = Path(command[2])
                self.assertTrue(path.is_relative_to(self.fixture), "never hash real model weights")
                self.hashes.append(path)
                value = digest(path)
                if self.hash_change == path:
                    path.write_bytes(path.read_bytes() + b"changed during hash")
                return subprocess.CompletedProcess(command, 0, f"{value}  {path}\n", "")
            self.assertEqual(command[1:4], ["--check", "--strict", "--quiet"])
            path = Path(command[-1])
            self.assertIn(path, (self.manifest, self.source_manifest))
            if path == self.manifest:
                self.runtime_checks += 1
                if self.on_check:
                    self.on_check(self.runtime_checks)
            else:
                self.source_checks += 1
                self.assertEqual(kwargs["cwd"], self.source_dir)
                self.assertFalse((self.source_dir / ".git").exists())
            # Real checksum validation, restricted to tiny test fixtures (including relative source paths).
            return REAL_RUN(command, **kwargs)
        self.assertIn(command[0], (str(self.probe), "numactl"), "no Git or GPU command is allowed")
        if self.spawn_error:
            raise self.spawn_error
        probe_index = command.index(str(self.probe))
        arguments = command[probe_index + 1:]
        performance_only = "--performance-only" in arguments
        if performance_only:
            self.assertEqual(arguments[-1], "--performance-only", "performance flag is valueless")
            self.assertEqual(arguments.count("--performance-only"), 1)
            arguments = arguments[:-1]
        self.assertEqual(len(arguments) % 2, 0)
        options = dict(zip(arguments[::2], arguments[1::2]))
        if performance_only:
            options["--performance-only"] = True
        self.bindings.append(command[:probe_index])
        self.calls.append(options)
        directory = Path(options["--output-dir"])
        self.assertEqual(list(directory.iterdir()), [], "case must be empty before probe")
        self.assertEqual(stat.S_IMODE(directory.stat().st_mode), 0o700)
        self.assertEqual(directory.stat().st_uid, os.getuid())
        self.assertFalse(directory.is_symlink())
        self.assertNotIsInstance(kwargs["stdout"].name, str)  # exclusive fdopen, not a case-local file.
        self.assertEqual(kwargs["stderr"], subprocess.STDOUT)
        self.assertEqual(kwargs["env"].get("CUDA_VISIBLE_DEVICES"), os.environ.get("CUDA_VISIBLE_DEVICES"))
        inherited = ":" + os.environ["LD_LIBRARY_PATH"] if os.environ.get("LD_LIBRARY_PATH") else ""
        self.assertEqual(kwargs["env"]["LD_LIBRARY_PATH"], str(self.library.parent) + inherited)
        self.assertEqual(tsv(directory.parents[1] / "index.tsv")[-1][0], "started", "index was flushed")
        self.native_files(options)
        if self.mutate_native:
            self.mutate_native(directory, len(self.calls))
        if self.real_noise:
            result = REAL_RUN([sys.executable, "-I", "-B", "-c",
                               "import sys; print('NATIVE TABLE stdout'); print('NATIVE stderr', file=sys.stderr)"],
                              stdout=kwargs["stdout"], stderr=kwargs["stderr"], env=kwargs["env"], cwd=kwargs["cwd"])
            self.assertEqual(result.returncode, 0)
        else:
            kwargs["stdout"].write("NATIVE TABLE stdout\nNATIVE stderr\n")
            kwargs["stdout"].flush()
        if self.after_probe:
            self.after_probe(len(self.calls), options)
        return subprocess.CompletedProcess(command, 7 if self.fail_at == len(self.calls) else 0)

    def case_fixture(self, repetitions="3", performance_only=False):
        args = runner.parse_args(self.argv([128], repetitions=repetitions, performance_only=performance_only))
        directory = Path(tempfile.mkdtemp(prefix="native.", dir=self.fixture))
        model = runner.Model("F16", self.f16.resolve(), "a" * 64, runner.file_identity(self.f16))
        options = {"--output-dir": str(directory), "--prefix-tokens": "127", "--ctx-size": "256",
                   "--threads": str(args.threads), "--numa-node": args.numa_node,
                   "--repetitions": repetitions, "--warmup": "1", "--model": str(model.path),
                   "--model-sha256": model.digest, "--runtime-id": "b" * 64}
        if performance_only:
            options["--performance-only"] = True
        self.native_files(options)
        return directory, model, args

    def read_case(self, fixture):
        directory, model, args = fixture
        return runner.read_case(directory, model, 128, args, "b" * 64)

    def test_wrapper_tuning_keeps_runtime_and_records_parameters(self):
        original_manifest = self.manifest.read_bytes()
        runtime_id = hashlib.sha256(original_manifest).hexdigest()
        code, _, err, first = self.invoke([256, 128], **{"i2s-model": None})
        self.assertEqual((code, err), (0, ""))
        first_metadata = (first / "metadata.tsv").read_bytes()
        self.wrapper.write_text('Prefill_PROMPTS="131077,262144"\nTHREADS=16\n# F16 disabled\n')
        code, _, err, second = self.invoke([131077, 262144], threads="16", repetitions="2", warmup="2",
                                           **{"f16-model": None})
        self.assertEqual((code, err), (0, ""))
        self.assertNotEqual(first, second)
        self.assertEqual(self.manifest.read_bytes(), original_manifest)
        self.assertEqual((first / "metadata.tsv").read_bytes(), first_metadata)
        for sweep, pp, threads, repetitions, warmup, model in (
            (first, "256,128", "4", "3", "1", "F16"),
            (second, "131077,262144", "16", "2", "2", "I2_S"),
        ):
            rows = tsv(sweep / "metadata.tsv")
            self.assertEqual(rows[0], ["key", "value"])
            self.assertEqual(dict(rows[1:]), {
                "pp_lengths": pp, "threads": threads, "backend": "cpu", "numa_node": "none",
                "repetitions_per_mode": repetitions, "warmup_per_mode": warmup,
                "model_groups": model, "runtime_id": runtime_id, "validation_mode": "logits_and_tokens",
            })
            self.assertEqual(len(rows), 10)
            self.assertEqual(stat.S_IMODE((sweep / "metadata.tsv").stat().st_mode), 0o600)
            self.assertEqual((sweep / "runtime-id").read_text().strip(), runtime_id)
            for case in (sweep / "cases").iterdir():
                self.assertEqual(dict(tsv(case / "metadata.tsv")[1:])["threads"], threads)

    def test_wrapper_change_during_case_does_not_invalidate_runtime(self):
        original_manifest = self.manifest.read_bytes()
        def change(count, options):
            self.wrapper.write_text(f'Prefill_PROMPTS="{count}"\n# edited during a fixture case\n')
        self.after_probe = change
        code, _, err, sweep = self.invoke([128, 256], **{"f16-model": None})
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(self.manifest.read_bytes(), original_manifest)
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(len(tsv(sweep / "summary.tsv")), 7)
        self.assertEqual(dict(tsv(sweep / "metadata.tsv")[1:])["pp_lengths"], "128,256")

    def test_failed_run_records_full_intended_parameters(self):
        self.fail_at = 1
        code, _, _, sweep = self.invoke([262144, 128, 65536, 128], threads="12", repetitions="2", warmup="3",
                                         **{"f16-model": None, "numa-node": "all"})
        self.assertNotEqual(code, 0)
        self.assertEqual(len(self.calls), 1)
        self.assertFalse((sweep / "summary.tsv").exists())
        metadata = dict(tsv(sweep / "metadata.tsv")[1:])
        self.assertEqual(metadata["pp_lengths"], "262144,128,65536,128")
        self.assertEqual(metadata["threads"], "12")
        self.assertEqual(metadata["backend"], "cpu")
        self.assertEqual(metadata["numa_node"], "all")
        self.assertEqual(metadata["repetitions_per_mode"], "2")
        self.assertEqual(metadata["warmup_per_mode"], "3")
        self.assertEqual(metadata["model_groups"], "I2_S")

    def check_single_model(self, name, selected, unused, omitted):
        unused.unlink()
        with mock.patch.object(runner, "file_identity", wraps=runner.file_identity) as identity:
            code, out, err, sweep = self.invoke(**{omitted: None})
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(out.count(runner.TABLE_HEADER), 1)
        self.assertNotIn("both model hashes", out)
        self.assertEqual(len(self.calls), 17)
        self.assertEqual([call["--model"] for call in self.calls], [str(selected.resolve())] * len(PP))
        self.assertEqual([int(call["--prefix-tokens"]) + 1 for call in self.calls], PP)
        self.assertEqual(self.hashes.count(selected), 1)
        self.assertNotIn(unused, self.hashes)
        self.assertEqual({Path(call.args[0]) for call in identity.call_args_list}, {selected.resolve()})
        self.assertEqual(self.runtime_checks, 2 + 2 * len(PP))
        self.assertEqual(self.source_checks, self.runtime_checks)
        wide = tsv(sweep / "summary.tsv")
        self.assertEqual(wide[0], list(runner.WIDE_FIELDS))
        self.assertEqual(len(wide), 52, "exactly 51 result rows per enabled model")
        self.assertEqual({row[0] for row in wide[1:]}, {name})
        self.assertEqual(len(list((sweep / "logs").iterdir())), len(PP))
        self.assertEqual(len(list((sweep / "cases").iterdir())), len(PP))
        self.assertEqual(len({row[-1] for row in wide[1:]}), len(PP))
        self.assertEqual({row[1] for row in tsv(sweep / "index.tsv")[1:]}, {name})
        metadata = dict(tsv(sweep / "metadata.tsv")[1:])
        self.assertEqual(metadata["model_groups"], name)
        self.assertEqual(metadata["pp_lengths"], ",".join(map(str, PP)))

    def test_f16_only_without_i2s_file(self):
        self.check_single_model("F16", self.f16, self.i2s, "i2s-model")

    def test_i2s_only_without_f16_file(self):
        self.check_single_model("I2_S", self.i2s, self.f16, "f16-model")

    def test_separate_model_invocations_have_independent_outputs(self):
        code, out, err, f16_sweep = self.invoke(**{"i2s-model": None})
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(out.count(runner.TABLE_HEADER), 1)
        first = (f16_sweep / "summary.tsv").read_bytes()
        code, out, err, i2s_sweep = self.invoke(**{"f16-model": None})
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(out.count(runner.TABLE_HEADER), 1)
        self.assertNotEqual(f16_sweep, i2s_sweep)
        self.assertEqual((f16_sweep / "summary.tsv").read_bytes(), first)
        for sweep, name in ((f16_sweep, "F16"), (i2s_sweep, "I2_S")):
            rows = tsv(sweep / "summary.tsv")
            self.assertEqual(len(rows), 52)
            self.assertEqual({row[0] for row in rows[1:]}, {name})

    def test_missing_or_empty_model_arguments_fail_before_work(self):
        invalid = [{"f16-model": None, "i2s-model": None}]
        for flag in ("f16-model", "i2s-model"):
            for value in ("", "bad\tpath", "bad\npath", "bad\rpath"):
                invalid.append({"f16-model": None, "i2s-model": None, flag: value})
                invalid.append({flag: value})
        for options in invalid:
            with self.subTest(options=options), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                runner.main(self.argv(**options))
        self.assertEqual(self.commands, [])
        self.assertFalse((self.root / "runs").exists())

    def test_selected_model_must_exist(self):
        for flag, model in (("f16-model", self.f16), ("i2s-model", self.i2s)):
            model.unlink()
            options = {"f16-model": None, "i2s-model": None, flag: str(model)}
            with self.subTest(model=flag):
                code, _, err, _ = self.invoke([128], **options)
                self.assertNotEqual(code, 0)
                self.assertIn(str(model), err)
        self.assertEqual(self.hashes, [])
        self.assertEqual(self.calls, [])
        self.assertFalse((self.root / "runs").exists())

    def test_exact_sweep_table_and_capture(self):
        self.assertEqual(runner.MODES, ("recompute", "dram", "io-uring-direct"))
        self.extra_context = True
        code, out, err, sweep = self.invoke()
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(out.count(runner.TABLE_HEADER), 1)
        self.assertNotIn("NATIVE", out + err)
        self.assertNotIn("Done", out)
        body = [line for line in out.splitlines() if line.split("|", 1)[0].strip() in {"F16", "I2_S"}]
        self.assertEqual(len(body), 102)
        self.assertEqual([cell.strip() for cell in runner.TABLE_HEADER.split("|")],
                         ["model", "test", "cache", "n", "TTFT ms", "prefill eval t/s", "effective prompt t/s"])
        separators = [i for i, char in enumerate(runner.TABLE_HEADER) if char == "|"]
        for line in body:
            self.assertEqual([i for i, char in enumerate(line) if char == "|"], separators)
            for cell in line.split("|")[4:]:
                self.assertRegex(cell.strip(), r"^\d+\.\d{2} \+/- \d+\.\d{2}$")
        self.assertEqual(body[0].split("|")[4].strip(), "10.12 +/- 0.25")
        self.assertEqual(len(self.calls), 34)
        self.assertEqual(self.hashes.count(self.f16), 1)
        self.assertEqual(self.hashes.count(self.i2s), 1)
        self.assertEqual(self.runtime_checks, 2 + 2 * 34)
        self.assertEqual(self.source_checks, self.runtime_checks)
        metadata = dict(tsv(sweep / "metadata.tsv")[1:])
        self.assertEqual(metadata["model_groups"], "F16,I2_S")
        self.assertEqual(metadata["pp_lengths"], ",".join(map(str, PP)))
        wide = tsv(sweep / "summary.tsv")
        self.assertEqual(wide[0], list(runner.WIDE_FIELDS))
        self.assertEqual(len(wide), 103)
        for i, options in enumerate(self.calls):
            pp = PP[i % len(PP)]
            name, model = ("F16", self.f16) if i < len(PP) else ("I2_S", self.i2s)
            self.assertEqual(options["--model"], str(model.resolve()))
            self.assertEqual([options[k] for k in ("--prefix-tokens", "--suffix-tokens", "--decode-tokens", "--ctx-size")],
                             list(map(str, (pp - 1, 1, 0, (pp + 255) // 256 * 256))))
            self.assertEqual([options[k] for k in ("--threads", "--numa-node", "--repetitions", "--warmup", "--batch-size", "--ubatch-size", "--seed", "--max-blob-mib", "--max-store-mib", "--disk-reserve-mib")],
                             ["4", "none", "3", "1", "2048", "512", "1", "8192", "16384", "16384"])
            case_name = f"{i % len(PP) + 1:03d}-{name}-pp{pp}"
            case = sweep / "cases" / case_name
            self.assertEqual(options["--output-dir"], str(case))
            self.assertEqual(options["--model-sha256"], digest(model))
            log = sweep / "logs" / (case_name + ".log")
            self.assertEqual(stat.S_IMODE(log.stat().st_mode), 0o600)
            self.assertIn("NATIVE stderr", log.read_text())
            for j, mode in enumerate(runner.MODES):
                row = dict(zip(wide[0], wide[1 + i * 3 + j]))
                self.assertEqual((row["model"], row["test"], row["cache"], row["n"]), (name, f"pp{pp}", mode, "3"))
                self.assertEqual(row["ttft_mean_ms"], str(10 * (j + 1) + 0.125))
                self.assertEqual(row["actual_prefill_mean_tps"], str(10 * (j + 1) + 1.125))
                self.assertEqual(row["effective_prefill_mean_tps"], str(10 * (j + 1) + 2.125))
                self.assertEqual(row["ctx"], str(min(262144, int(options["--ctx-size"]) + 256)))
                self.assertEqual(row["run_dir"], str(case))
        events = tsv(sweep / "index.tsv")
        self.assertEqual([row[0] for row in events[1:]], ["started", "pass"] * 34)
        self.assertEqual(stat.S_IMODE(sweep.stat().st_mode), 0o700)
        self.assertFalse(list(sweep.glob(".summary.*")))

    def test_arbitrary_order_and_repeats_keep_distinct_cases(self):
        lengths = [2048, 128, 128, 256, 128]
        code, _, err, sweep = self.invoke(lengths, **{"f16-model": None})
        self.assertEqual((code, err), (0, ""))
        self.assertEqual([int(call["--prefix-tokens"]) + 1 for call in self.calls], lengths)
        expected = [f"{i:03d}-I2_S-pp{pp}" for i, pp in enumerate(lengths, 1)]
        self.assertEqual([Path(call["--output-dir"]).name for call in self.calls], expected)
        self.assertEqual(sorted(path.name for path in (sweep / "cases").iterdir()), expected)
        self.assertEqual(sorted(path.stem for path in (sweep / "logs").iterdir()), expected)
        wide = tsv(sweep / "summary.tsv")
        self.assertEqual([row[1] for row in wide[1::3]], [f"pp{pp}" for pp in lengths])
        self.assertEqual(len(wide), 16)

    def test_long_context_boundaries_preserve_pp_labels(self):
        code, _, err, sweep = self.invoke([131077, 262144], **{"f16-model": None})
        self.assertEqual((code, err), (0, ""))
        self.assertEqual([call["--prefix-tokens"] for call in self.calls], ["131076", "262143"])
        self.assertEqual([call["--ctx-size"] for call in self.calls], ["131328", "262144"])
        wide = tsv(sweep / "summary.tsv")
        self.assertEqual([row[1] for row in wide[1::3]], ["pp131077", "pp262144"])
        self.assertEqual([row[-2] for row in wide[1::3]], ["131328", "262144"])

    def test_cpu_defaults_and_required_reference_flags(self):
        args = runner.parse_args(self.argv([128], threads=None, repetitions=None, warmup=None, **{"numa-node": None}))
        self.assertEqual((args.threads, args.numa_node, args.repetitions, args.warmup), (4, "none", 3, 1))
        self.assertFalse(hasattr(args, "gpu_id"))
        self.assertFalse(args.performance_only)
        self.assertTrue(runner.parse_args(self.argv(performance_only=True)).performance_only)
        self.assertEqual(runner.EXPECTED_BITNET_COMMIT, "4af06fe908d772c2f7b2d74acee94f448a7c9ed9")
        self.assertEqual(runner.EXPECTED_LLAMA_COMMIT, "c7a218c6eef1ead0c4b456887d26df7b4b59ba8e")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            runner.parse_args(self.argv() + ["--performance-only", "true"])
        for flag in ("probe", "pp-lengths"):
            with self.subTest(flag=flag), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                runner.parse_args(self.argv(**{flag: None}))
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            runner.parse_args(self.argv() + ["--gpu-id", "0"])

    def test_performance_only_sweeps_have_unverified_latency_tables(self):
        sweeps = []
        for name, model, omitted in (("F16", self.f16, "i2s-model"), ("I2_S", self.i2s, "f16-model")):
            with self.subTest(model=name):
                before = len(self.calls)
                code, out, err, sweep = self.invoke(performance_only=True, **{omitted: None, "numa-node": "all"})
                self.assertEqual((code, err), (0, ""))
                sweeps.append(sweep)
                self.assertEqual(out.count(runner.PERFORMANCE_TABLE_HEADER), 1)
                self.assertIn("prefill latency(ms)", out)
                self.assertIn("Performance-only: unverified", out)
                self.assertLess(out.index("unverified"), out.index(runner.PERFORMANCE_TABLE_HEADER))
                self.assertNotIn("TTFT", out)
                self.assertNotIn("passed_for_this_case", out)
                self.assertNotIn("NATIVE", out)
                metadata = dict(tsv(sweep / "metadata.tsv")[1:])
                self.assertEqual(metadata["validation_mode"], "performance_only")
                self.assertEqual(metadata["pp_lengths"], ",".join(map(str, PP)))
                wide = tsv(sweep / "summary.tsv")
                self.assertEqual(wide[0], [*runner.WIDE_FIELDS[:4], "prefill_latency_mean_ms",
                                           "prefill_latency_stddev_ms", *runner.WIDE_FIELDS[6:]])
                self.assertEqual(len(wide), 52)
                self.assertEqual({row[0] for row in wide[1:]}, {name})
                self.assertEqual([row[1] for row in wide[1::3]], [f"pp{pp}" for pp in PP])
                self.assertEqual(len({row[-1] for row in wide[1:]}), 17)
                self.assertEqual(self.hashes.count(model), 1)
                self.assertEqual(len(self.calls) - before, 17)
                for index, (options, pp) in enumerate(zip(self.calls[before:], PP), 1):
                    self.assertIs(options["--performance-only"], True)
                    self.assertEqual(options["--model"], str(model))
                    self.assertEqual(options["--decode-tokens"], "0")
                    self.assertEqual(options["--prefix-tokens"], str(pp - 1))
                    self.assertEqual(options["--ctx-size"], str((pp + 255) // 256 * 256))
                    self.assertEqual(self.bindings[before + index - 1], ["numactl", "--interleave=all"])
                    case = Path(options["--output-dir"])
                    self.assertEqual(case.name, f"{index:03d}-{name}-pp{pp}")
                    native = dict(tsv(case / "metadata.tsv")[1:])
                    self.assertEqual(native["workload"], "prefill-timing-only")
                    self.assertEqual(native["sampled_outputs_per_request"], "0")
                    self.assertEqual(native["model_parity"], "not_checked_performance_only")
                    self.assertEqual(native["validation_mode"], "performance_only")
                    self.assertEqual(wide[1 + (index - 1) * 3][4:6], ["10.125", "0.25"])
        self.assertNotEqual(*sweeps)
        self.assertEqual(self.runtime_checks, 2 * (2 + 2 * len(PP)))
        self.assertEqual(self.source_checks, self.runtime_checks)

    def test_strict_and_performance_metadata_cannot_mix(self):
        for performance_only in (False, True):
            fixture = self.case_fixture(performance_only=performance_only)
            fixture[2].performance_only = not performance_only
            with self.subTest(native_performance_only=performance_only), self.assertRaisesRegex(ValueError, "Metadata mismatch"):
                self.read_case(fixture)

    def test_performance_metadata_requires_no_sampling_or_parity_claim(self):
        values = (("model_parity", "passed_for_this_case_and_recorded_trials_only"),
                  ("model_parity", None), ("validation_mode", "logits_and_tokens"), ("validation_mode", None),
                  ("sampled_outputs_per_request", "1"), ("decode_forwards_per_request", "1"),
                  ("workload", "prefill-only"), ("benchmark_status", "failed"))
        for key, value in values:
            fixture = self.case_fixture(performance_only=True)
            path = fixture[0] / "metadata.tsv"
            data = [row for row in tsv(path) if row[0] != key]
            if value is not None:
                data.append([key, value])
            write_tsv(path, data)
            with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, f"Metadata mismatch: {key}"):
                self.read_case(fixture)

    def test_performance_only_na_metrics_are_enforced(self):
        required_na = {"conditioned_decode_forward_tps", "generation_after_first_tps", "last_sample_ms",
                       "end_to_end_output_tps", "parity_ms"}
        self.assertEqual(runner.PERFORMANCE_NA_METRICS, required_na)
        fixture = self.case_fixture(performance_only=True)
        data = tsv(fixture[0] / "summary.tsv")
        self.assertEqual(len(data), 34)
        self.assertEqual({row[1] for row in data[1:]}, {"prefill_latency_ms", *runner.METRICS.keys()} - {"ttft_ms"})
        for row in data[1:]:
            if row[1] in required_na:
                self.assertEqual(row[5:], ["not_applicable", "NA", "NA"])
        self.assertEqual(len(self.read_case(fixture)), 3)
        for metric in required_na:
            for column, value in ((5, "pass"), (6, "0"), (7, "0")):
                fixture = self.case_fixture(performance_only=True)
                path = fixture[0] / "summary.tsv"
                data = tsv(path)
                next(row for row in data[1:] if row[1] == metric)[column] = value
                write_tsv(path, data)
                with self.subTest(metric=metric, column=column), self.assertRaisesRegex(ValueError, "not_applicable/NA"):
                    self.read_case(fixture)

    def test_ttft_and_prefill_latency_native_metrics_cannot_mix(self):
        for performance_only, wrong_metric in ((False, "prefill_latency_ms"), (True, "ttft_ms")):
            fixture = self.case_fixture(performance_only=performance_only)
            path = fixture[0] / "summary.tsv"
            data = tsv(path); data[1][1] = wrong_metric; write_tsv(path, data)
            with self.subTest(performance_only=performance_only), self.assertRaisesRegex(ValueError, "Unknown/duplicate summary key"):
                self.read_case(fixture)

    def test_numa_commands_and_metadata(self):
        cases = (("", "none", []), ("none", "none", []), ("all", "all", ["numactl", "--interleave=all"]),
                 ("0", "0", ["numactl", "--cpunodebind=0", "--membind=0"]),
                 ("02", "2", ["numactl", "--cpunodebind=2", "--membind=2"]))
        for supplied, normalized, binding in cases:
            with self.subTest(numa=supplied):
                code, _, err, sweep = self.invoke([128], **{"f16-model": None, "numa-node": supplied})
                self.assertEqual((code, err), (0, ""))
                self.assertEqual(self.bindings[-1], binding)
                self.assertEqual(self.calls[-1]["--numa-node"], normalized)
                self.assertEqual(dict(tsv(sweep / "metadata.tsv")[1:])["numa_node"], normalized)
                metadata = dict(tsv(Path(self.calls[-1]["--output-dir"]) / "metadata.tsv")[1:])
                self.assertEqual([metadata[key] for key in ("backend", "numa_node", "n_gpu_layers", "offload_kqv", "op_offload")],
                                 ["cpu", normalized, "0", "false", "false"])
                self.assertNotIn("cuda_visible_devices", metadata)

    def test_cpu_library_directory_comes_from_verified_runtime(self):
        with mock.patch.dict(os.environ, {"LD_LIBRARY_PATH": "/fixture/inherited", "CUDA_VISIBLE_DEVICES": "not-a-device"}):
            code, _, err, _ = self.invoke([128], **{"f16-model": None})
        self.assertEqual((code, err), (0, ""))
        self.assertNotEqual(self.library.parent, self.root / "bin")
        self.assertEqual(self.bindings, [[]])
        self.assertTrue(all(command[0] in ("sha256sum", str(self.probe)) for command in self.commands))

    def test_real_child_noise_is_captured(self):
        self.real_noise = True
        code, out, err, sweep = self.invoke([128])
        self.assertEqual((code, err), (0, ""))
        self.assertNotIn("NATIVE", out)
        self.assertEqual(len(tsv(sweep / "summary.tsv")), 7)
        for path in (sweep / "logs").iterdir():
            self.assertIn("NATIVE TABLE stdout", path.read_text())
            self.assertIn("NATIVE stderr", path.read_text())

    def test_cli_rejects_before_work(self):
        invalid = [("threads", value) for value in ("0", "-1", "", "01", "2147483648", "999999999999999999999")]
        invalid += [("numa-node", value) for value in ("-1", "0,1", "2147483648", "1.0", "ALL", " ", "+1")]
        invalid += [(key, value) for key in ("repetitions", "warmup") for value in ("0", "1001", "-1", "1.5")]
        invalid += [("pp-lengths", value) for value in ("", "1", "262145", "128,", "128,,256", "-2", "1e3")]
        for key, value in invalid:
            with self.subTest(key=key, value=value), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                runner.main(self.argv(**{key: value}))
        for flag in ("--old-model", "--bf16-model", "--q4-model", "--dry-run"):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                runner.main(self.argv() + [flag, "unused"])
        self.assertEqual(self.commands, [])
        self.assertFalse((self.root / "runs").exists())
        valid = runner.parse_args(self.argv([2, 262144, 2], repetitions="1000", warmup="1000", **{"numa-node": "0"}))
        self.assertEqual((valid.pp_lengths, valid.repetitions, valid.warmup, valid.numa_node), ([2, 262144, 2], 1000, 1000, "0"))

    def test_fixed_probe_and_manifest_coverage(self):
        other = self.fixture / "other-probe"
        other.write_text("not fingerprinted"); other.chmod(0o700)
        code, _, _, _ = self.invoke([128], probe=str(other))
        self.assertNotEqual(code, 0)
        self.manifest.write_text(f"{digest(self.core)}  {self.core}\n")
        code, _, _, _ = self.invoke([128])
        self.assertNotEqual(code, 0)
        self.assertEqual(self.hashes, [])
        self.assertFalse((self.root / "runs").exists())

    def test_required_runtime_manifest_coverage(self):
        original = self.manifest.read_text()
        for path in (self.probe, self.runtime_info, self.source_manifest):
            self.manifest.write_text("".join(line + "\n" for line in original.splitlines() if not line.endswith("  " + str(path))))
            with self.subTest(path=path):
                code, _, err, _ = self.invoke([128])
                self.assertNotEqual(code, 0)
                self.assertIn("absent from runtime manifest", err)
        self.assertEqual(self.calls, [])
        self.assertEqual(self.source_checks, 0)
        self.assertNotIn(self.f16, self.hashes)
        self.assertFalse((self.root / "runs").exists())

    def test_unverified_runtime_info_is_not_read(self):
        self.runtime_info.write_text("malformed and changed runtime metadata\n")
        with mock.patch.object(runner, "read_tsv", wraps=runner.read_tsv) as read:
            code, _, _, _ = self.invoke([128])
        self.assertNotEqual(code, 0)
        read.assert_not_called()
        self.assertEqual(self.calls, [])
        self.assertNotIn(self.f16, self.hashes)

    def test_runtime_metadata_rejection_matrix(self):
        original = tsv(self.runtime_info)
        mutations = {
            "header": lambda rows: rows[0].__setitem__(0, "name"),
            "duplicate": lambda rows: rows.append(rows[1][:]),
            "empty key": lambda rows: rows[1].__setitem__(0, ""),
            "empty value": lambda rows: rows[1].__setitem__(1, ""),
            "missing source": lambda rows: rows.pop(1),
            "relative source": lambda rows: rows[1].__setitem__(1, "relative-source"),
            "relative manifest": lambda rows: rows[2].__setitem__(1, "relative.sha256"),
            "relative library": lambda rows: rows[3].__setitem__(1, "relative-bin"),
            "missing library": lambda rows: rows[3].__setitem__(1, str(self.fixture / "missing")),
            "wrong bitnet": lambda rows: rows[4].__setitem__(1, "0" * 40),
            "wrong llama": lambda rows: rows[5].__setitem__(1, "0" * 40),
            "invalid patch": lambda rows: rows[6].__setitem__(1, "invalid"),
            "extra column": lambda rows: rows[1].append("extra"),
        }
        for name, change in mutations.items():
            rows = [row[:] for row in original]
            change(rows); write_tsv(self.runtime_info, rows)
            self.refresh_runtime_manifest()
            with self.subTest(name=name):
                code, _, _, _ = self.invoke([128])
                self.assertNotEqual(code, 0)
        self.assertEqual(self.calls, [])
        self.assertNotIn(self.f16, self.hashes)

    def test_source_manifest_requires_relative_snapshot_paths(self):
        for text in ("", f"{digest(self.source)}  {self.source}\n",
                     f"{digest(self.source)}  ../outside.cpp\n", "not a checksum\n"):
            self.source_manifest.write_text(text)
            self.refresh_runtime_manifest()
            with self.subTest(text=text):
                code, _, err, _ = self.invoke([128])
                self.assertNotEqual(code, 0)
                self.assertIn("source manifest", err)
        self.assertEqual(self.calls, [])
        self.assertEqual(self.source_checks, 0)

    def test_missing_model_and_hash_mutation(self):
        self.i2s.write_bytes(b"")
        code, _, _, _ = self.invoke([128])
        self.assertNotEqual(code, 0)
        self.assertEqual(self.hashes, [])
        self.i2s.write_text("restored tiny fixture")
        self.hash_change = self.f16
        code, out, err, _ = self.invoke([128])
        self.assertNotEqual(code, 0)
        self.assertIn("changed while hashing", err)
        self.assertNotIn(runner.TABLE_HEADER, out)
        self.assertFalse((self.root / "runs").exists())

    def test_stale_runtime_and_archived_sources_rejected_before_hashing_models(self):
        for path in (*self.runtime_files, self.source, self.outer_kernel):
            original = path.read_bytes()
            path.write_bytes(original + b"stale")
            for performance_only in (False, True):
                with self.subTest(file=path.name, performance_only=performance_only):
                    code, out, _, _ = self.invoke([128], performance_only=performance_only)
                    self.assertNotEqual(code, 0)
                    header = runner.PERFORMANCE_TABLE_HEADER if performance_only else runner.TABLE_HEADER
                    self.assertNotIn(header, out)
            path.write_bytes(original)
        self.assertEqual(self.calls, [])
        self.assertNotIn(self.f16, self.hashes)
        self.assertFalse((self.root / "runs").exists())

    def test_native_summary_rejection_matrix(self):
        mutations = {
            "missing": lambda rows: rows.pop(),
            "duplicate": lambda rows: rows.append(rows[1][:]),
            "unknown mode": lambda rows: rows[1].__setitem__(0, "other"),
            "old buffered mode": lambda rows: rows[1].__setitem__(0, "buffered-file"),
            "unknown metric": lambda rows: rows[1].__setitem__(1, "other"),
            "wrong unit": lambda rows: rows[1].__setitem__(2, "s"),
            "expected count": lambda rows: rows[1].__setitem__(3, "2"),
            "observed count": lambda rows: rows[1].__setitem__(4, "2"),
            "failed": lambda rows: rows[1].__setitem__(5, "failed"),
            "nan": lambda rows: rows[1].__setitem__(6, "nan"),
            "infinity": lambda rows: rows[1].__setitem__(6, "inf"),
            "zero latency": lambda rows: rows[1].__setitem__(6, "0"),
            "negative mean": lambda rows: rows[1].__setitem__(6, "-1"),
            "negative std": lambda rows: rows[1].__setitem__(7, "-1"),
            "nonfinite std": lambda rows: rows[1].__setitem__(7, "nan"),
            "bad hidden metric": lambda rows: rows[-1].__setitem__(6, "inf"),
            "extra column": lambda rows: rows[1].append("extra"),
            "wrong header": lambda rows: rows[0].__setitem__(3, "expected"),
            "NA wrong status": lambda rows: rows[4].__setitem__(5, "pass"),
            "NA numeric mean": lambda rows: rows[4].__setitem__(6, "0"),
            "NA numeric std": lambda rows: rows[5].__setitem__(7, "0"),
        }
        for name, change in mutations.items():
            for performance_only in (False, True):
                fixture = self.case_fixture(performance_only=performance_only)
                path = fixture[0] / "summary.tsv"
                data = tsv(path); change(data); write_tsv(path, data)
                with self.subTest(name=name, performance_only=performance_only), self.assertRaises(ValueError):
                    self.read_case(fixture)
        for performance_only in (False, True):
            fixture = self.case_fixture("1", performance_only=performance_only)
            path = fixture[0] / "summary.tsv"
            data = tsv(path); data[1][7] = "1"; write_tsv(path, data)
            with self.assertRaises(ValueError):
                self.read_case(fixture)

    def test_metadata_rejection_matrix(self):
        fixture = self.case_fixture()
        keys = [row[0] for row in tsv(fixture[0] / "metadata.tsv")[1:]]
        for key in keys:
            fixture = self.case_fixture()
            path = fixture[0] / "metadata.tsv"
            data = tsv(path)
            for row in data[1:]:
                if row[0] == key:
                    row[1] = "wrong"
            write_tsv(path, data)
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.read_case(fixture)
        for kind in ("duplicate", "missing", "header", "columns", "small-context", "large-context"):
            fixture = self.case_fixture()
            path = fixture[0] / "metadata.tsv"; data = tsv(path)
            if kind == "duplicate": data.append(data[1][:])
            elif kind == "missing": data.pop(1)
            elif kind == "header": data[0] = ["name", "value"]
            elif kind == "columns": data[1].append("extra")
            else: data[-1][1] = "127" if kind == "small-context" else "262145"
            write_tsv(path, data)
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                self.read_case(fixture)

    def test_rejects_invalid_cpu_io_or_thread_metadata(self):
        values = (("io_mode", "buffered"), ("io_mode", None), ("storage_backend", None),
                  ("threads", None), ("threads", "16"), ("backend", "cuda"), ("backend", None),
                  ("numa_node", "1"), ("numa_node", None), ("n_gpu_layers", "1"), ("n_gpu_layers", None),
                  ("offload_kqv", "true"), ("offload_kqv", None), ("op_offload", "true"), ("op_offload", None))
        for key, value in values:
            for performance_only in (False, True):
                fixture = self.case_fixture(performance_only=performance_only)
                path = fixture[0] / "metadata.tsv"
                data = [row for row in tsv(path) if row[0] != key]
                if value is not None:
                    data.append([key, value])
                write_tsv(path, data)
                with self.subTest(key=key, value=value, performance_only=performance_only), self.assertRaisesRegex(ValueError, f"Metadata mismatch: {key}"):
                    self.read_case(fixture)

    def test_zero_optional_host_times_and_actual_context(self):
        fixture = self.case_fixture()
        path = fixture[0] / "summary.tsv"; data = tsv(path)
        for row in data[1:]:
            if row[1] in ("host_validation_ms", "parity_ms"): row[6] = "0"
        write_tsv(path, data)
        path = fixture[0] / "metadata.tsv"; data = tsv(path); data[-1][1] = "512"; write_tsv(path, data)
        self.assertEqual([row["ctx"] for row in self.read_case(fixture)], ["512"] * 3)

    def assert_partial_failure(self, result, completed, performance_only=False):
        code, out, err, sweep = result
        self.assertNotEqual(code, 0)
        self.assertIn("FAILED", err)
        self.assertIn("log:", err)
        header = runner.PERFORMANCE_TABLE_HEADER if performance_only else runner.TABLE_HEADER
        self.assertEqual(out.count(header), 1)
        events = tsv(sweep / "index.tsv")
        self.assertEqual([row[0] for row in events[1:]], ["started", "pass"] * completed + ["started", "failed"])
        summary = sweep / "summary.tsv"
        if completed:
            self.assertEqual(len(tsv(summary)), 1 + completed * 3)
        else:
            self.assertFalse(summary.exists())
        self.assertEqual(len([line for line in out.splitlines() if line.split("|", 1)[0].strip() in {"F16", "I2_S"}]), completed * 3)

    def test_probe_failure_retains_verified_cases(self):
        self.fail_at = 4
        result = self.invoke()
        self.assert_partial_failure(result, 3)
        self.assertEqual(len(self.calls), 4)
        self.assertIn("F16 pp1024", result[2])
        self.assertTrue((result[3] / "cases/004-F16-pp1024/summary.tsv").exists())

    def test_performance_probe_failure_retains_only_completed_rows(self):
        self.fail_at = 2
        result = self.invoke([128, 128, 256], performance_only=True, **{"f16-model": None})
        self.assert_partial_failure(result, 1, performance_only=True)
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(tsv(result[3] / "summary.tsv")[0], list(runner.PERFORMANCE_WIDE_FIELDS))
        self.assertTrue((result[3] / "logs/002-I2_S-pp128.log").exists())

    def test_performance_mixed_metadata_not_published(self):
        def corrupt(directory, count):
            if count == 2:
                path = directory / "metadata.tsv"
                data = tsv(path)
                next(row for row in data if row[0] == "validation_mode")[1] = "logits_and_tokens"
                write_tsv(path, data)
        self.mutate_native = corrupt
        result = self.invoke([128, 256], performance_only=True, **{"f16-model": None})
        self.assert_partial_failure(result, 1, performance_only=True)
        self.assertIn("Metadata mismatch: validation_mode", result[2])

    def test_performance_model_identity_is_still_frozen(self):
        def change(count, options):
            if count == 2:
                self.i2s.write_bytes(self.i2s.read_bytes() + b"changed")
        self.after_probe = change
        result = self.invoke([128, 256], performance_only=True, **{"f16-model": None})
        self.assert_partial_failure(result, 1, performance_only=True)
        self.assertIn("Model changed during sweep", result[2])
        self.assertEqual(self.hashes.count(self.i2s), 1)

    def test_missing_numactl_records_failure(self):
        self.spawn_error = FileNotFoundError("fixture numactl is unavailable")
        result = self.invoke([128], **{"f16-model": None, "numa-node": "all"})
        self.assert_partial_failure(result, 0)
        self.assertIn("numactl", result[2])
        self.assertEqual(self.calls, [])
        self.assertTrue((result[3] / "logs/001-I2_S-pp128.log").exists())

    def test_parity_failure_not_published(self):
        def corrupt(directory, count):
            if count == 2:
                path = directory / "metadata.tsv"; data = tsv(path)
                for row in data:
                    if row[0] == "model_parity": row[1] = "failed"
                write_tsv(path, data)
        self.mutate_native = corrupt
        result = self.invoke()
        self.assert_partial_failure(result, 1)
        self.assertEqual(len(self.calls), 2)

    def test_first_incomplete_summary_has_no_wide_rows(self):
        def corrupt(directory, count):
            path = directory / "summary.tsv"; data = tsv(path); data.pop(); write_tsv(path, data)
        self.mutate_native = corrupt
        self.assert_partial_failure(self.invoke(), 0)
        self.assertEqual(len(self.calls), 1)

    def test_pre_case_identity_check(self):
        def change(check):
            if check == 5:  # prep twice, case0 before/after, then case1 before.
                self.i2s.write_bytes(self.i2s.read_bytes() + b"changed")
        self.on_check = change
        result = self.invoke()
        self.assert_partial_failure(result, 1)
        self.assertEqual(len(self.calls), 1)

    def test_pre_case_source_check(self):
        def change(check):
            if check == 5:
                self.outer_kernel.write_bytes(self.outer_kernel.read_bytes() + b"changed")
        self.on_check = change
        self.assert_partial_failure(self.invoke(), 1)
        self.assertEqual(len(self.calls), 1)

    def test_after_last_manifest_change_blocks_last_rows(self):
        def change(count, options):
            if count == 34: self.manifest.write_bytes(self.manifest.read_bytes() + b"\n")
        self.after_probe = change
        result = self.invoke()
        self.assert_partial_failure(result, 33)
        self.assertEqual(len(self.calls), 34)
        self.assertIn("Runtime manifest changed", result[2])
        self.assertIn("I2_S pp2048", result[2])

    def test_after_last_model_change_blocks_last_rows(self):
        def change(count, options):
            if count == 34: self.f16.write_bytes(self.f16.read_bytes() + b"changed")
        self.after_probe = change
        result = self.invoke()
        self.assert_partial_failure(result, 33)
        self.assertEqual(len(self.calls), 34)
        self.assertIn("Model changed during sweep", result[2])

    def test_missing_case_summary_retains_prior_rows(self):
        def hide(directory, count):
            if count == 2:
                (directory / "summary.tsv").rename(directory / "summary.fixture-saved.tsv")
        self.mutate_native = hide
        self.assert_partial_failure(self.invoke(), 1)
        self.assertEqual(len(self.calls), 2)

    def test_runtime_and_source_tampering_after_case_blocks_new_rows(self):
        for path in (*self.runtime_files, self.source, self.outer_kernel):
            original = path.read_bytes()
            for performance_only in (False, True):
                last = len(self.calls) + 2
                def change(count, options):
                    if count == last:
                        path.write_bytes(original + b"changed")
                self.after_probe = change
                with self.subTest(file=path.name, performance_only=performance_only):
                    result = self.invoke([128, 256], performance_only=performance_only, **{"i2s-model": None})
                    self.assert_partial_failure(result, 1, performance_only=performance_only)
                    self.assertEqual(len(self.calls), last)
                    self.assertIn("F16 pp256", result[2])
                path.write_bytes(original)

    def test_rewritten_source_and_runtime_manifests_cannot_mix_builds(self):
        def change(count, options):
            self.outer_kernel.write_bytes(self.outer_kernel.read_bytes() + b"changed")
            self.source_manifest.write_text("".join(f"{digest(path)}  {path.relative_to(self.source_dir)}\n"
                                                      for path in (self.source, self.outer_kernel)))
            self.refresh_runtime_manifest()
        self.after_probe = change
        result = self.invoke([128], **{"f16-model": None})
        self.assert_partial_failure(result, 0)
        self.assertIn("Runtime manifest changed", result[2])

    def test_after_last_archived_source_checksum_change(self):
        def change(count, options):
            if count == 34: self.source.write_bytes(self.source.read_bytes() + b"changed")
        self.after_probe = change
        self.assert_partial_failure(self.invoke(), 33)
        self.assertEqual(len(self.calls), 34)

    def test_historical_long_table_is_untouched(self):
        historical = self.root / "runs/sweep.historical"
        historical.mkdir(parents=True)
        path = historical / "summary.tsv"
        old = "model\tpp\tmetric\tmean\nold\t128\tttft_ms\t1\n"
        path.write_text(old)
        code, _, err, sweep = self.invoke([128])
        self.assertEqual((code, err), (0, ""))
        self.assertNotEqual(sweep, historical)
        self.assertEqual(path.read_text(), old)
        self.assertEqual(tsv(sweep / "summary.tsv")[0], list(runner.WIDE_FIELDS))

    def test_atomic_publication_failure_preserves_previous_table(self):
        replace = os.replace
        replacements = []
        def fail_second(source, target):
            replacements.append((source, target))
            self.assertEqual(Path(source).parent, Path(target).parent)
            self.assertEqual(stat.S_IMODE(Path(source).stat().st_mode), 0o600)
            if len(replacements) == 2: raise OSError("mock atomic publication failure")
            replace(source, target)
        with mock.patch.object(runner.os, "replace", side_effect=fail_second):
            self.assert_partial_failure(self.invoke(), 1)
        self.assertEqual(len(replacements), 2)


if __name__ == "__main__":
    if len(sys.argv) > 2:
        raise SystemExit("Usage: python3 -I -B test_run_sweep.py [fixture_parent]")
    FIXTURE_PARENT = Path(sys.argv[1]) if len(sys.argv) == 2 else FIXTURE_PARENT
    FIXTURE_PARENT = FIXTURE_PARENT.resolve()
    if not FIXTURE_PARENT.is_relative_to((ARTIFACT_ROOT / "tests").resolve()):
        raise SystemExit("Fixture parent must be under /data2/huangxin/yoco_moe_cache_experiments/tests")
    print(f"Host-only runner fixtures: {FIXTURE_PARENT}", flush=True)
    unittest.main(argv=[sys.argv[0]], verbosity=2)

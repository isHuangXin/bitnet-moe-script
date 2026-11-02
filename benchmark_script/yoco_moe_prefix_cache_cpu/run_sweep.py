#!/usr/bin/env python3
"""Run the CPU pure-PP protocol, with an explicit unverified performance-only option."""
import argparse
import csv
from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile

ROOT = Path("/data2/huangxin/yoco_moe_cache_experiments")
MANIFEST = ROOT / "bin/runtime.sha256"
RUNTIME_INFO = ROOT / "bin/runtime.tsv"
EXPECTED_BITNET_COMMIT = "4af06fe908d772c2f7b2d74acee94f448a7c9ed9"
EXPECTED_LLAMA_COMMIT = "c7a218c6eef1ead0c4b456887d26df7b4b59ba8e"
MODES = ("recompute", "dram", "io-uring-direct")
METRICS = {
    "ttft_ms": "ms", "actual_prefill_eval_tps": "tokens/s", "effective_prompt_tps": "tokens/s",
    "conditioned_decode_forward_tps": "tokens/s", "generation_after_first_tps": "tokens/s",
    "end_to_end_output_tps": "tokens/s", "prompt_ready_ms": "ms", "last_sample_ms": "ms",
    "request_ms": "ms", "host_validation_ms": "ms", "parity_ms": "ms",
}
NA_METRICS = {"conditioned_decode_forward_tps", "generation_after_first_tps"}
PERFORMANCE_METRICS = {("prefill_latency_ms" if metric == "ttft_ms" else metric): unit
                       for metric, unit in METRICS.items()}
PERFORMANCE_NA_METRICS = NA_METRICS | {"last_sample_ms", "end_to_end_output_tps", "parity_ms"}
NATIVE_FIELDS = ("mode", "metric", "unit", "n_expected", "n_observed", "status", "mean", "stddev")
WIDE_FIELDS = (
    "model", "test", "cache", "n", "ttft_mean_ms", "ttft_stddev_ms",
    "actual_prefill_mean_tps", "actual_prefill_stddev_tps",
    "effective_prefill_mean_tps", "effective_prefill_stddev_tps", "ctx", "run_dir",
)
PERFORMANCE_WIDE_FIELDS = (*WIDE_FIELDS[:4], "prefill_latency_mean_ms", "prefill_latency_stddev_ms", *WIDE_FIELDS[6:])
TABLE_FORMAT = "{:<6} | {:<9} | {:<15} | {:>4} | {:>23} | {:>23} | {:>26}"
TABLE_HEADER = TABLE_FORMAT.format("model", "test", "cache", "n", "TTFT ms", "prefill eval t/s", "effective prompt t/s")
PERFORMANCE_TABLE_HEADER = TABLE_FORMAT.format("model", "test", "cache", "n", "prefill latency(ms)", "prefill eval t/s", "effective prompt t/s")


def decimal(text, low, high):
    if not re.fullmatch(r"0|[1-9][0-9]*", text) or len(text) > 10 or not low <= int(text) <= high:
        raise ValueError(f"Expected decimal integer in [{low}, {high}]: {text!r}")
    return int(text)


def numa_node(text):
    if text in ("", "none", "all"):
        return text or "none"
    if not re.fullmatch(r"[0-9]+", text):
        raise ValueError(f"Expected NUMA node none, all or a nonnegative decimal integer: {text!r}")
    return str(decimal(text.lstrip("0") or "0", 0, 2147483647))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("probe", "pp-lengths"):
        parser.add_argument("--" + name, required=True)
    for name in ("f16-model", "i2s-model"):
        parser.add_argument("--" + name)
    for name, default in (("threads", "4"), ("numa-node", "none"), ("repetitions", "3"), ("warmup", "1")):
        parser.add_argument("--" + name, default=default)
    parser.add_argument("--performance-only", action="store_true",
                        help="measure prefill timing without logits, sampling or parity validation")
    args = parser.parse_args(argv)
    try:
        if args.f16_model is None and args.i2s_model is None:
            raise ValueError("Specify at least one of --f16-model or --i2s-model")
        args.threads = decimal(args.threads, 1, 2147483647)
        args.numa_node = numa_node(args.numa_node)
        args.repetitions = decimal(args.repetitions, 1, 1000)
        args.warmup = decimal(args.warmup, 1, 1000)
        args.pp_lengths = [decimal(value, 2, 262144) for value in args.pp_lengths.split(",")]
        for path in (args.probe, args.f16_model, args.i2s_model):
            if path is None:
                continue
            if not path:
                raise ValueError("Paths cannot be empty")
            if any(char in path for char in "\t\r\n"):
                raise ValueError("Paths cannot contain TSV control characters")
    except ValueError as error:
        parser.error(str(error))
    return args


def sha256(path):
    result = subprocess.run(["sha256sum", "--", str(path)], check=True, capture_output=True, text=True)
    fields = result.stdout.split()
    if not fields or not re.fullmatch(r"[0-9a-f]{64}", fields[0]):
        raise ValueError(f"Invalid SHA-256 for {path}")
    return fields[0]


def file_identity(path):
    info = path.stat()
    if not stat.S_ISREG(info.st_mode) or info.st_size == 0:
        raise ValueError(f"Model missing, empty or not regular: {path}")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@dataclass(frozen=True)
class Model:
    name: str
    path: Path
    digest: str
    identity: tuple


@dataclass(frozen=True)
class Runtime:
    digest: str
    source_dir: Path
    source_manifest: Path
    lib_dir: Path


def require_manifest_paths(*paths):
    lines = MANIFEST.read_text(encoding="utf-8").splitlines()
    for path in paths:
        if not any(re.fullmatch(r"[0-9a-f]{64} [ *]" + re.escape(str(path)), line) for line in lines):
            raise ValueError(f"Required file is absent from runtime manifest: {path}")


def check_runtime_manifest(runtime_id):
    if sha256(MANIFEST) != runtime_id:
        raise ValueError("Runtime manifest changed; refusing to mix builds")
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", str(MANIFEST)],
                   check=True, capture_output=True, text=True)


def check_source(runtime):
    lines = runtime.source_manifest.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ValueError("Empty archived source manifest")
    for line in lines:
        entry = re.fullmatch(r"[0-9a-f]{64} [ *](.+)", line)
        if not entry or Path(entry[1]).is_absolute() or ".." in Path(entry[1]).parts:
            raise ValueError("Archived source manifest must use relative paths within source_dir")
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", str(runtime.source_manifest)],
                   cwd=runtime.source_dir, check=True, capture_output=True, text=True)


def read_tsv(path, header):
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t", strict=True)
        if next(reader, None) != list(header):
            raise ValueError(f"Unexpected TSV header: {path}")
        rows = list(reader)
    if any(len(row) != len(header) for row in rows):
        raise ValueError(f"Malformed TSV row: {path}")
    return rows


def load_runtime(probe):
    require_manifest_paths(probe, RUNTIME_INFO)
    runtime_id = sha256(MANIFEST)
    check_runtime_manifest(runtime_id)
    info = {}
    for key, value in read_tsv(RUNTIME_INFO, ("key", "value")):
        if not key or key in info or not value:
            raise ValueError(f"Duplicate/empty runtime field: {key}")
        info[key] = value
    if (info.get("bitnet_commit") != EXPECTED_BITNET_COMMIT
            or info.get("llama_commit") != EXPECTED_LLAMA_COMMIT
            or not re.fullmatch(r"[0-9a-f]{64}", info.get("patch_sha256", ""))):
        raise ValueError("Archived runtime revision/patch metadata mismatch")
    paths = {}
    for key in ("source_dir", "source_manifest", "lib_dir"):
        value = info.get(key, "")
        if not Path(value).is_absolute() or any(char in value for char in "\t\r\n"):
            raise ValueError(f"Runtime {key} must be an absolute path")
        paths[key] = Path(value)
    require_manifest_paths(paths["source_manifest"])
    if not paths["source_dir"].is_dir() or not paths["lib_dir"].is_dir():
        raise ValueError("Archived source_dir/lib_dir is missing or not a directory")
    runtime = Runtime(runtime_id, **paths)
    check_source(runtime)
    return runtime


def check_runtime(runtime):
    check_runtime_manifest(runtime.digest)
    check_source(runtime)


def check_frozen(runtime, models):
    check_runtime(runtime)
    for model in models:
        if file_identity(model.path) != model.identity:
            raise ValueError(f"Model changed during sweep: {model.path}")


def read_case(run_dir, model, pp, args, runtime_id):
    metadata = {}
    for key, value in read_tsv(run_dir / "metadata.tsv", ("key", "value")):
        if not key or key in metadata:
            raise ValueError(f"Duplicate/empty metadata key: {key}")
        metadata[key] = value
    required = {
        "benchmark_status": "complete",
        "model_parity": "not_checked_performance_only" if args.performance_only else "passed_for_this_case_and_recorded_trials_only",
        "validation_mode": "performance_only" if args.performance_only else "logits_and_tokens",
        "test": f"pp{pp}", "workload": "prefill-timing-only" if args.performance_only else "prefill-only",
        "prompt_tokens": str(pp), "sampled_outputs_per_request": "0" if args.performance_only else "1",
        "decode_forwards_per_request": "0",
        "repetitions_per_mode": str(args.repetitions), "warmup_per_mode": str(args.warmup),
        "model": str(model.path), "model_sha256": model.digest, "runtime_id": runtime_id,
        "threads": str(args.threads), "backend": "cpu", "numa_node": args.numa_node,
        "n_gpu_layers": "0", "offload_kqv": "false", "op_offload": "false",
        "io_mode": "io_uring+O_DIRECT", "storage_backend": "ssd",
    }
    for key, value in required.items():
        if metadata.get(key) != value:
            raise ValueError(f"Metadata mismatch: {key}")
    actual_ctx = decimal(metadata.get("context_actual", ""), pp, 262144)
    metric_units = PERFORMANCE_METRICS if args.performance_only else METRICS
    na_metrics = PERFORMANCE_NA_METRICS if args.performance_only else NA_METRICS
    metrics = {}
    for row in read_tsv(run_dir / "summary.tsv", NATIVE_FIELDS):
        mode, metric, unit, expected, observed, status, mean, stddev = row
        key = mode, metric
        if mode not in MODES or metric not in metric_units or key in metrics:
            raise ValueError(f"Unknown/duplicate summary key: {key}")
        if unit != metric_units[metric] or expected != str(args.repetitions) or observed != expected:
            raise ValueError(f"Summary unit/sample count mismatch: {key}")
        if metric in na_metrics:
            if (status, mean, stddev) != ("not_applicable", "NA", "NA"):
                raise ValueError(f"Metric must be not_applicable/NA: {key}")
        else:
            numbers = float(mean), float(stddev)
            allow_zero = metric in {"host_validation_ms", "parity_ms"}
            if (status != "pass" or not all(math.isfinite(value) for value in numbers)
                    or numbers[0] < 0 or (numbers[0] == 0 and not allow_zero) or numbers[1] < 0
                    or (args.repetitions == 1 and numbers[1] != 0)):
                raise ValueError(f"Invalid summary status/value: {key}")
        metrics[key] = mean, stddev
    if set(metrics) != {(mode, metric) for mode in MODES for metric in metric_units}:
        raise ValueError("Missing summary mode/metric rows")
    latency = "prefill_latency_ms" if args.performance_only else "ttft_ms"
    wide_fields = PERFORMANCE_WIDE_FIELDS if args.performance_only else WIDE_FIELDS
    rows = []
    for mode in MODES:
        values = [model.name, f"pp{pp}", mode, str(args.repetitions)]
        for metric in (latency, "actual_prefill_eval_tps", "effective_prompt_tps"):
            values.extend(metrics[mode, metric])
        values.extend((str(actual_ctx), str(run_dir)))
        rows.append(dict(zip(wide_fields, values)))
    return rows


def exclusive_text(path):
    return os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600),
                     "w", encoding="utf-8", newline="")


def publish_summary(sweep, rows, wide_fields=WIDE_FIELDS):
    fd, name = tempfile.mkstemp(prefix=".summary.", suffix=".tsv", dir=sweep)
    with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=wide_fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(name, sweep / "summary.tsv")


def run(args):
    probe = ROOT / "bin/yoco-moe-prefix-snapshot"
    if Path(args.probe).resolve(strict=True) != probe.resolve(strict=True) or not os.access(probe, os.X_OK):
        raise ValueError("--probe must be the fingerprinted ROOT/bin/yoco-moe-prefix-snapshot")
    require_manifest_paths(probe, RUNTIME_INFO)
    inputs = []
    for name, path in (("F16", args.f16_model), ("I2_S", args.i2s_model)):
        if path is None:
            continue
        path = Path(path).resolve(strict=True)
        if any(char in str(path) for char in "\t\r\n"):
            raise ValueError("Canonical model paths cannot contain TSV control characters")
        inputs.append((name, path, file_identity(path)))
    print("Preparing runtime and selected model hashes outside request timings.", flush=True)
    runtime = load_runtime(probe)
    runtime_id = runtime.digest
    models = []
    for name, path, identity in inputs:
        digest = sha256(path)
        if file_identity(path) != identity:
            raise ValueError(f"Model changed while hashing: {path}")
        models.append(Model(name, path, digest, identity))
    check_frozen(runtime, models)
    runs = ROOT / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    sweep = Path(tempfile.mkdtemp(prefix="sweep.", dir=runs))
    for name in ("cases", "logs"):
        (sweep / name).mkdir(mode=0o700)
    with exclusive_text(sweep / "runtime-id") as handle:
        handle.write(runtime_id + "\n")
    with exclusive_text(sweep / "metadata.tsv") as handle:
        csv.writer(handle, delimiter="\t", lineterminator="\n").writerows([
            ("key", "value"),
            ("pp_lengths", ",".join(map(str, args.pp_lengths))),
            ("threads", str(args.threads)),
            ("backend", "cpu"),
            ("validation_mode", "performance_only" if args.performance_only else "logits_and_tokens"),
            ("numa_node", args.numa_node),
            ("repetitions_per_mode", str(args.repetitions)),
            ("warmup_per_mode", str(args.warmup)),
            ("model_groups", ",".join(model.name for model in models)),
            ("runtime_id", runtime_id),
        ])
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(runtime.lib_dir) + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    binding = []
    if args.numa_node == "all":
        binding = ["numactl", "--interleave=all"]
    elif args.numa_node != "none":
        binding = ["numactl", f"--cpunodebind={args.numa_node}", f"--membind={args.numa_node}"]
    wide_fields = PERFORMANCE_WIDE_FIELDS if args.performance_only else WIDE_FIELDS
    latency_mean, latency_stddev = wide_fields[4:6]
    rows = []
    with exclusive_text(sweep / "index.tsv") as index:
        writer = csv.writer(index, delimiter="\t", lineterminator="\n")
        writer.writerow(("status", "model", "pp", "ctx", "run_dir"))
        index.flush()
        print(f"Sweep: {sweep}\nNative logs: {sweep / 'logs'}", flush=True)
        if args.performance_only:
            print("Performance-only: unverified results; no logits, token sampling or parity validation.", flush=True)
        print(PERFORMANCE_TABLE_HEADER if args.performance_only else TABLE_HEADER, flush=True)
        for model in models:
            for case_index, pp in enumerate(args.pp_lengths, 1):
                ctx = (pp + 255) // 256 * 256
                case = f"{case_index:03d}-{model.name}-pp{pp}"
                run_dir, log_path = sweep / "cases" / case, sweep / "logs" / (case + ".log")
                event = (model.name, pp, ctx, str(run_dir))
                writer.writerow(("started", *event))
                index.flush()
                try:
                    run_dir.mkdir(mode=0o700)
                    with exclusive_text(log_path) as log:
                        check_frozen(runtime, models)
                        command = binding + [str(probe), "--model", str(model.path), "--model-sha256", model.digest,
                                   "--runtime-id", runtime_id, "--output-dir", str(run_dir),
                                   "--threads", str(args.threads), "--numa-node", args.numa_node,
                                   "--prefix-tokens", str(pp - 1), "--suffix-tokens", "1", "--decode-tokens", "0",
                                   "--ctx-size", str(ctx), "--repetitions", str(args.repetitions), "--warmup", str(args.warmup),
                                   "--batch-size", "2048", "--ubatch-size", "512", "--seed", "1",
                                   "--max-blob-mib", "8192", "--max-store-mib", "16384", "--disk-reserve-mib", "16384"]
                        if args.performance_only:
                            command.append("--performance-only")
                        completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=sweep)
                        check_frozen(runtime, models)
                        if completed.returncode:
                            raise ValueError(f"Probe exited with status {completed.returncode}")
                    added = read_case(run_dir, model, pp, args, runtime_id)
                    publish_summary(sweep, rows + added, wide_fields)
                    rows.extend(added)
                    writer.writerow(("pass", *event))
                    index.flush()
                except (OSError, ValueError, csv.Error, subprocess.SubprocessError) as error:
                    writer.writerow(("failed", *event))
                    index.flush()
                    raise RuntimeError(f"FAILED {model.name} pp{pp}; log: {log_path}; {error}") from error
                for row in added:
                    print(TABLE_FORMAT.format(row["model"], row["test"], row["cache"], row["n"],
                          f"{float(row[latency_mean]):.2f} +/- {float(row[latency_stddev]):.2f}",
                          f"{float(row['actual_prefill_mean_tps']):.2f} +/- {float(row['actual_prefill_stddev_tps']):.2f}",
                          f"{float(row['effective_prefill_mean_tps']):.2f} +/- {float(row['effective_prefill_stddev_tps']):.2f}"), flush=True)
    print(f"Summary: {sweep / 'summary.tsv'}\nIndex: {sweep / 'index.tsv'}\nLogs: {sweep / 'logs'}", flush=True)
    return sweep


def main(argv=None):
    args = parse_args(argv)
    try:
        run(args)
    except (OSError, ValueError, RuntimeError, csv.Error, subprocess.SubprocessError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Run a repeatable dev/eval comparison with one isolated worker per backend."""

from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import os
import sys
from dataclasses import replace
from importlib import metadata
from pathlib import Path
from time import perf_counter

from config import BenchmarkConfig, load_manifest
from metrics import write_reports
from vlm_verifier import Verification, failure, verify_sample


def serve_backend(connection, name: str, config: BenchmarkConfig, requests) -> None:
    try:
        if config.offline:
            os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        if config.device != "cpu":
            # Keep EasyOCR DataParallel and the VLM on the same visible GPU.
            visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
            os.environ["CUDA_VISIBLE_DEVICES"] = visible.split(",", 1)[0]
        import torch

        torch.set_num_threads(config.cpu_threads)
        cuda_available = torch.cuda.is_available()
        if config.device == "cuda" and not cuda_available:
            raise RuntimeError("CUDA requested but unavailable in this allocation")
        use_cuda = config.device != "cpu" and cuda_available
        device = torch.device("cuda:0" if use_cuda else "cpu")
        if use_cuda:
            torch.cuda.set_device(device)
        if name == "ocr":
            from baseline_ocr import OCRVerifier

            backend = OCRVerifier(config, device)
        else:
            from vlm_verifier import VLMVerifier

            backend = VLMVerifier(config, device)

        connection.send(("ready", {
            **backend.metadata, "device": str(device),
            "gpu_name": torch.cuda.get_device_name(device) if use_cuda else None,
            "torch": torch.__version__, "torch_cuda": torch.version.cuda,
        }))
    except Exception as exc:
        connection.send(("startup_error", f"{type(exc).__name__}: {exc}"[:1500]))
        connection.close()
        return

    with connection:
        while True:
            try:
                task = connection.recv()
            except EOFError:
                return
            if task is None:
                return
            result = verify_sample(backend, requests[task], config.image_size, device, torch)
            connection.send(result)


class BackendWorker:
    def __init__(self, name: str, config: BenchmarkConfig, requests):
        self.name = name
        self.config = config
        self.requests = requests
        self.process = None
        self.connection = None
        self.metadata: dict = {}
        self.startup_error = None
        self.starts = 0

    def start(self) -> bool:
        if self.connection is not None:
            return True
        if self.startup_error is not None:
            return False
        self.starts += 1
        context = mp.get_context("spawn")
        parent, child = context.Pipe()
        process = context.Process(
            target=serve_backend, args=(child, self.name, self.config, self.requests),
            daemon=True,
        )
        self.connection = parent
        try:
            process.start()
            self.process = process
            child.close()
            if not parent.poll(self.config.startup_timeout_s):
                raise TimeoutError(f"startup exceeded {self.config.startup_timeout_s:g}s")
            status, response = parent.recv()
            if status != "ready":
                raise RuntimeError(response)
            if self.metadata and self.metadata != response:
                raise RuntimeError("backend environment or model revision changed after restart")
            self.metadata = response
            print(f"[{self.name}] {response['model']} on {response['device']}", flush=True)
            return True
        except (OSError, RuntimeError, EOFError) as exc:
            self.startup_error = f"{type(exc).__name__}: {exc}"
            print(f"[{self.name}] {self.startup_error}", file=sys.stderr, flush=True)
            self.stop(force=True)
            return False
        finally:
            child.close()

    def run(self, request_index: int) -> Verification:
        if not self.start():
            return failure("backend_unavailable", self.startup_error or "worker unavailable")
        connection = self.connection
        start = perf_counter()
        deadline = start + self.config.timeout_s
        try:
            connection.send(request_index)
            remaining = max(0.0, deadline - perf_counter())
            if not connection.poll(remaining):
                raise TimeoutError(f"request exceeded {self.config.timeout_s:g}s")
            result = connection.recv()
            completed_at = perf_counter()
            if completed_at >= deadline:
                raise TimeoutError(f"response missed the {self.config.timeout_s:g}s deadline")
            if not isinstance(result, Verification):
                raise RuntimeError("invalid worker response")
            result.total_ms = (completed_at - start) * 1000
            return result
        except TimeoutError as exc:
            status, message = "timeout", str(exc)
        except (OSError, RuntimeError, EOFError) as exc:
            status, message = "worker_error", f"{type(exc).__name__}: {exc}"
        elapsed = (perf_counter() - start) * 1000
        self.stop(force=True)
        return failure(status, message, total_ms=elapsed)

    def stop(self, force: bool = False) -> None:
        process, connection = self.process, self.connection
        self.process = self.connection = None
        if connection is not None:
            if not force:
                try:
                    connection.send(None)
                except (OSError, EOFError):
                    pass
            connection.close()
        if process is None:
            return
        if not force:
            process.join(timeout=1)
        if process.is_alive():
            process.terminate()
            process.join(timeout=1)
        if process.is_alive():
            process.kill()
            process.join(timeout=1)
        if process.is_alive():
            self.startup_error = "worker could not be stopped; backend unavailable for remaining samples"
        else:
            process.close()


def read_cli() -> tuple[BenchmarkConfig, bool]:
    defaults = BenchmarkConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=defaults.manifest)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--split", choices=("dev", "eval"), default=defaults.split)
    parser.add_argument("--models", nargs="+", choices=("ocr", "vlm"), default=defaults.models)
    parser.add_argument("--image-size", nargs=2, type=int, metavar=("WIDTH", "HEIGHT"), default=defaults.image_size)
    parser.add_argument("--vlm-model", default=defaults.vlm_model)
    parser.add_argument("--vlm-revision", default=defaults.vlm_revision)
    parser.add_argument("--vlm-dtype", choices=("auto", "float32", "bfloat16", "float16"), default=defaults.vlm_dtype)
    parser.add_argument("--vlm-max-new-tokens", type=int, default=defaults.vlm_max_new_tokens)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default=defaults.device)
    parser.add_argument("--timeout-s", type=float, default=defaults.timeout_s)
    parser.add_argument("--startup-timeout-s", type=float, default=defaults.startup_timeout_s)
    parser.add_argument("--warmup", type=int, default=defaults.warmup)
    parser.add_argument("--cpu-threads", type=int, default=defaults.cpu_threads)
    parser.add_argument("--ocr-languages", nargs="+", default=defaults.ocr_languages)
    parser.add_argument("--ocr-confidence", type=float, default=defaults.ocr_confidence)
    parser.add_argument("--ocr-state-mode", choices=("display", "demo-color"), default=defaults.ocr_state_mode)
    parser.add_argument("--offline", action="store_true", default=defaults.offline)
    parser.add_argument("--create-dummy-data", action="store_true", help="generate data only and exit")
    args = parser.parse_args()
    if not all(32 <= dimension <= 4096 for dimension in args.image_size):
        parser.error("--image-size dimensions must be in [32, 4096]")
    if not 1 <= args.vlm_max_new_tokens <= 48:
        parser.error("--vlm-max-new-tokens must be in [1, 48]")
    if not all(math.isfinite(value) and value > 0 for value in (args.timeout_s, args.startup_timeout_s)):
        parser.error("timeouts must be finite and positive")
    if args.warmup < 0 or args.cpu_threads < 1:
        parser.error("--warmup must be nonnegative and --cpu-threads must be positive")
    if not 0 <= args.ocr_confidence <= 1:
        parser.error("--ocr-confidence must be in [0, 1]")
    if len(set(args.models)) != len(args.models):
        parser.error("--models must not repeat a backend")
    config_values = vars(args).copy()
    create_dummy = config_values.pop("create_dummy_data")
    for option in ("models", "image_size", "ocr_languages"):
        config_values[option] = tuple(config_values[option])
    if args.output_dir is None:
        config_values["output_dir"] = defaults.output_dir / "dev" if args.split == "dev" else defaults.output_dir
    return replace(defaults, **config_values), create_dummy


def package_versions() -> dict:
    versions = {}
    for name in ("torch", "torchvision", "transformers", "accelerate", "easyocr", "Pillow", "numpy", "opencv-python-headless"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def main() -> int:
    config, create_dummy = read_cli()
    if create_dummy:
        from dummy_data import create_dummy_data

        try:
            count = create_dummy_data(config.manifest)
        except OSError as exc:
            print(exc, file=sys.stderr)
            return 2
        print(f"Created {count} mock images, {config.manifest} (dev=6, eval=6).")
        return 0
    try:
        samples, manifest_digest = load_manifest(config.manifest)
    except (OSError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 2
    eval_indices = [index for index, sample in enumerate(samples) if sample.split == config.split]
    if not eval_indices:
        print(f"No samples in split={config.split!r}", file=sys.stderr)
        return 2
    dev_indices = [index for index, sample in enumerate(samples) if sample.split == "dev"]
    requests = [sample.input(config.manifest) for sample in samples]
    reports = {}
    runtime = {}
    startup_errors = False
    for name in config.models:
        worker = BackendWorker(name, config, requests)
        warmup_statuses = []
        try:
            for iteration in range(config.warmup if dev_indices else 0):
                warmed = worker.run(dev_indices[iteration % len(dev_indices)])
                warmup_statuses.append(warmed.status)
                if warmed.status != "ok":
                    print(f"[{name}] warmup {warmed.status}: {warmed.error}", file=sys.stderr, flush=True)
            rows = []
            for index in eval_indices:
                sample = samples[index]
                result = worker.run(index)
                rows.append((sample, result))
                print(f"[{name}] {sample.sample_id}: {result.decision.verdict} / {result.interlock_action} ({result.status})", flush=True)
            reports[name] = rows
        finally:
            worker.stop()
        runtime[name] = {
            **worker.metadata,
            "worker_starts": worker.starts,
            "startup_error": worker.startup_error,
            "warmup_attempts": len(warmup_statuses),
            "warmup_statuses": warmup_statuses,
        }
        startup_errors |= worker.startup_error is not None
    write_reports(config, manifest_digest, reports, runtime, package_versions())
    print(f"Results saved in {config.output_dir.resolve()}")
    return 2 if startup_errors else 0


if __name__ == "__main__":
    raise SystemExit(main())

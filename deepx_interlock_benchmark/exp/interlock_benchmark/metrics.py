"""Compute sample-level metrics and write reproducible benchmark reports."""

from __future__ import annotations

import csv
import json
import platform
import sys
from contextlib import contextmanager
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile

from config import BenchmarkConfig, Sample
from vlm_verifier import SYSTEM_PROMPT, Verification

LATENCY_FIELDS = ("preprocess_ms", "inference_ms", "total_ms")
Row = tuple[Sample, Verification]


def percent(numerator: int, denominator: int) -> float | None:
    return 100.0 * numerator / denominator if denominator else None


def verdict_correct(sample: Sample, result: Verification) -> bool:
    return result.status == "ok" and result.decision.verdict == sample.gt_verdict


def quantile(sorted_values: list[float], p: float) -> float:
    index = p * (len(sorted_values) - 1)
    low = int(index)
    high = min(low + 1, len(sorted_values) - 1)
    return sorted_values[low] + (index - low) * (sorted_values[high] - sorted_values[low])


def summarize(rows: list[Row]) -> dict:
    negative = [result for sample, result in rows if sample.gt_verdict != "MATCH"]
    positive = [result for sample, result in rows if sample.gt_verdict == "MATCH"]
    false_allow = sum(result.interlock_action == "ALLOW" for result in negative)
    false_lock = sum(result.interlock_action == "LOCK" for result in positive)
    memory = [r.peak_gpu_vram_mb for _, r in rows if r.peak_gpu_vram_mb is not None]
    correct = sum(verdict_correct(sample, result) for sample, result in rows)
    summary = {
        "n_samples": len(rows), "n_correct": correct, "overall_acc": percent(correct, len(rows)),
        "n_negative": len(negative), "critical_false_allow_count": false_allow,
        "critical_false_allow_rate": percent(false_allow, len(negative)),
        "n_match": len(positive), "false_lock_count": false_lock,
        "false_lock_rate": percent(false_lock, len(positive)),
        "parse_fail_count": sum(result.status == "parse_failure" for _, result in rows),
        "timeout_count": sum(result.status == "timeout" for _, result in rows),
        "exception_count": sum(result.status in {"exception", "worker_error"} for _, result in rows),
        "backend_unavailable_count": sum(result.status == "backend_unavailable" for _, result in rows),
        "peak_gpu_vram_mb": max(memory, default=None), "gpu_vram_n": len(memory),
    }
    for field in LATENCY_FIELDS:
        values = sorted(
            value for _, result in rows if (value := getattr(result, field)) is not None
        )
        summary[f"{field}_n"] = len(values)
        summary[f"{field}_mean"] = mean(values) if values else None
        summary[f"{field}_p50"] = quantile(values, 0.50) if values else None
        summary[f"{field}_p95"] = quantile(values, 0.95) if values else None
    return summary


@contextmanager
def atomic_text(path: Path):
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as handle:
        temporary = Path(handle.name)
        try:
            yield handle
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def printable(value) -> str:
    if value is None:
        return "N/A"
    return f"{value:.2f}" if isinstance(value, float) else str(value)


def cell(value) -> str:
    return printable(value).replace("|", r"\|").replace("\r", " ").replace("\n", " ")


def format_rate(count: int, total: int, rate: float | None) -> str:
    return f"{count}/{total} ({rate:.2f}%)" if rate is not None else f"{count}/{total} (N/A)"


def write_reports(
    config: BenchmarkConfig, manifest_digest: str, rows_by_model: dict[str, list[Row]],
    runtime: dict, versions: dict,
) -> None:
    output = config.output_dir
    output.mkdir(parents=True, exist_ok=True)
    tags = sorted({sample.scenario_tag for rows in rows_by_model.values() for sample, _ in rows})
    by_model = {name: summarize(rows) for name, rows in rows_by_model.items()}
    scenarios = {
        name: {tag: summarize([row for row in rows if row[0].scenario_tag == tag]) for tag in tags}
        for name, rows in rows_by_model.items()
    }
    with atomic_text(output / "summary.csv") as handle:
        keys = list(next(iter(by_model.values())))
        writer = csv.DictWriter(handle, ["split", "model", "scope", "scenario_tag", *keys])
        writer.writeheader()
        for name, overall in by_model.items():
            writer.writerow(dict(split=config.split, model=name, scope="overall", scenario_tag="", **overall))
            for tag, stats in scenarios[name].items():
                writer.writerow(dict(split=config.split, model=name, scope="scenario", scenario_tag=tag, **stats))

    with atomic_text(output / "predictions.jsonl") as predictions, atomic_text(output / "errors.jsonl") as errors:
        for name, rows in rows_by_model.items():
            for sample, result in rows:
                detail = {
                    **asdict(sample), "model": name, **asdict(result),
                    "pred_verdict": result.decision.verdict,
                    "pred_reason_code": result.decision.reason_code,
                    "interlock_action": result.interlock_action,
                    "correct": verdict_correct(sample, result),
                }
                line = json.dumps(detail, ensure_ascii=False) + "\n"
                predictions.write(line)
                if not detail["correct"] or detail["pred_reason_code"] != sample.gt_reason_code:
                    errors.write(line)

    settings = asdict(config)
    settings["manifest"] = str(config.manifest)
    settings["output_dir"] = str(output)
    sources = {}
    for sample, _ in next(iter(rows_by_model.values())):
        sources[sample.data_source] = sources.get(sample.data_source, 0) + 1
    provenance = {
        "config": settings, "manifest_sha256": manifest_digest, "data_source_counts": sources,
        "python": sys.version.split()[0], "platform": platform.platform(), "packages": versions,
        "system_prompt_sha256": sha256(SYSTEM_PROMPT.encode()).hexdigest(),
        "scored_runs_per_sample": 1, "runtime": runtime,
    }
    with atomic_text(output / "run_info.json") as handle:
        json.dump(provenance, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    shape = "×".join(map(str, config.image_size))
    lines = [
        "# 작업지시서–패널 교차 검증 비교",
        "",
        f"- 평가 분할 `{config.split}`, 공통 입력 {shape} px(비율 유지 패딩), 배치 1, 샘플당 1회.",
        "- 데이터 구성 " + ", ".join(f"`{cell(name)}` {count}건" for name, count in sources.items()) + ".",
        f"- 요청 제한 {config.timeout_s:g}초. VLM은 greedy decoding과 최대 {config.vlm_max_new_tokens} 생성 토큰을 사용.",
    ]
    if config.split == "dev":
        lines.append("- `dev` 튜닝 결과.")
    if "synthetic_demo" in sources:
        lines.append("- 모의 데이터는 실행 흐름과 오류 처리를 확인하는 용도이며, 현장 성능은 실사진 `eval`로 평가해야 합니다.")
    if any(info.get("startup_error") for info in runtime.values()):
        lines.append("- 모델 시작 또는 재시작에 실패한 항목이 있습니다. 해당 행은 미실행 및 LOCK으로 집계했습니다. 상세 원인은 `run_info.json`에 있습니다.")
    lines += [
        "", "## 모델별 결과", "",
        "| 방식 | 모델 | 실행 장치 | 정밀도 | Dev 워밍업 시도 |",
        "|---|---|---|---|---:|",
    ]
    for name, info in runtime.items():
        label = info.get("model", config.vlm_model if name == "vlm" else "EasyOCR/CRAFT + rules")
        lines.append(
            f"| {name} | {cell(label)} | {cell(info.get('gpu_name') or info.get('device'))} | "
            f"{cell(info.get('dtype'))} | {info['warmup_attempts']} |"
        )
    if "ocr" in runtime:
        lines.append("")
        lines.append(f"OCR 상태 규칙 `{config.ocr_state_mode}`, 신뢰도 임계값 {config.ocr_confidence:g}.")
    lines += [
        "",
        "| 방식 | 3클래스 정확도 | 치명적 오허용 | 과차단 | JSON 실패 | 타임아웃 | 예외 | 미실행 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, stats in by_model.items():
        accuracy = format_rate(stats["n_correct"], stats["n_samples"], stats["overall_acc"])
        allow = format_rate(stats["critical_false_allow_count"], stats["n_negative"], stats["critical_false_allow_rate"])
        lock = format_rate(stats["false_lock_count"], stats["n_match"], stats["false_lock_rate"])
        lines.append(
            f"| {name} | {accuracy} | {allow} | {lock} | {stats['parse_fail_count']} | "
            f"{stats['timeout_count']} | {stats['exception_count']} | {stats['backend_unavailable_count']} |"
        )
    lines += [
        "",
        "- 치명적 오허용은 실제 MISMATCH/UNCERTAIN 중 ALLOW, 과차단은 실제 MATCH 중 LOCK 비율입니다.",
        "- 출력 오류와 실행 실패는 정확도에서 오답으로 처리합니다. 정상적으로 출력한 UNCERTAIN은 별도로 채점합니다.",
        "", "## 시나리오별 정확도", "",
    ]
    model_names = list(by_model)
    with_delta = {"ocr", "vlm"}.issubset(by_model)
    labels = [name.upper() for name in model_names] + (["VLM − OCR (%p)"] if with_delta else [])
    lines.extend([
        "| 시나리오 | " + " | ".join(labels) + " |",
        "|---|" + "---:|" * len(labels),
    ])
    for tag in tags:
        values = []
        for name in model_names:
            stats = scenarios[name][tag]
            values.append(format_rate(stats["n_correct"], stats["n_samples"], stats["overall_acc"]))
        if with_delta:
            delta = scenarios["vlm"][tag]["overall_acc"] - scenarios["ocr"][tag]["overall_acc"]
            values.append(f"{delta:+.2f}")
        lines.append(f"| {cell(tag)} | " + " | ".join(values) + " |")

    lines += [
        "", "## 지연과 GPU 메모리", "",
        "| 방식 | 측정 구간 | n | 평균 (ms) | p50 (ms) | p95 (ms) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for name, stats in by_model.items():
        for field in LATENCY_FIELDS:
            fields = (f"{field}_n", f"{field}_mean", f"{field}_p50", f"{field}_p95")
            lines.append(f"| {name} | `{field}` | " + " | ".join(printable(stats[key]) for key in fields) + " |")
    lines += ["", "| 방식 | 메모리 계측 n | Peak GPU VRAM (MB) |", "|---|---:|---:|"]
    for name, stats in by_model.items():
        lines.append(f"| {name} | {stats['gpu_vram_n']} | {printable(stats['peak_gpu_vram_mb'])} |")
    lines += [
        "",
        "- 전처리는 파일 읽기·디코드·리사이즈·모델 입력 준비, 추론은 OCR 호출 또는 VLM 생성, 전체는 응답 판정과 IPC까지 포함합니다.",
        "- CUDA 구간 경계에 동기화를 적용했습니다. 전체 지연은 타임아웃 대기를 포함하며 모델 로딩·워커 재시작·워밍업과 보고서 쓰기를 제외합니다. 완료되지 않은 구간의 수치는 N/A입니다.",
        "- Peak VRAM은 모델이 올라간 상태에서 PyTorch 텐서에 할당된 최대치이며, CUDA 컨텍스트와 예약 메모리를 제외합니다. CPU 경로는 N/A입니다.",
        "",
        "> PC GPU 사전 검증 수치이며 DX-M1 실기 미검증.",
    ]
    if all(info.get("device") != "cuda:0" for info in runtime.values()):
        lines.append("> 이번 실행에는 GPU 계측값이 없습니다.")
    lines.append("> ALLOW/LOCK은 PC 벤치마크의 시뮬레이션 판정입니다.")
    with atomic_text(output / "report.md") as handle:
        handle.write("\n".join(lines) + "\n")

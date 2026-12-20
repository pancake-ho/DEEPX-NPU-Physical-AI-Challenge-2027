"""Benchmark configuration, manifest validation and shared image input."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PIL import Image

REASONS_BY_VERDICT = {
    "MATCH": frozenset({"OK"}),
    "MISMATCH": frozenset({"PANEL_ID_MISMATCH", "STATE_MISMATCH"}),
    "UNCERTAIN": frozenset({"OCCLUDED_OR_BLUR", "PARSE_ERROR"}),
}
DEFAULT_VLM = "Qwen/Qwen3-VL-2B-Instruct"
SERAPH_CONDA_ENV = "lab"


@dataclass(frozen=True)
class BenchmarkConfig:
    manifest: Path = Path("data/manifest.jsonl")
    output_dir: Path = Path("outputs")
    split: str = "eval"
    models: tuple[str, ...] = ("ocr", "vlm")
    image_size: tuple[int, int] = (512, 288)
    vlm_model: str = DEFAULT_VLM
    vlm_revision: str = "main"
    vlm_dtype: str = "auto"
    vlm_max_new_tokens: int = 48
    device: str = "auto"
    timeout_s: float = 60.0
    startup_timeout_s: float = 900.0
    warmup: int = 1
    cpu_threads: int = 4
    offline: bool = False
    ocr_languages: tuple[str, ...] = ("en",)
    ocr_confidence: float = 0.55
    ocr_state_mode: str = "display"


@dataclass(frozen=True)
class InferenceInput:
    image_path: Path
    work_order_text: str


@dataclass(frozen=True)
class Sample:
    sample_id: str
    split: str
    image_path: str
    work_order_text: str
    expected_panel_id: str
    gt_verdict: str
    gt_reason_code: str
    scenario_tag: str
    data_source: str = "custom"
    scene_group: str | None = None

    def input(self, manifest: Path) -> InferenceInput:
        return InferenceInput(
            (manifest.parent / self.image_path).resolve(), self.work_order_text
        )


def load_manifest(path: Path) -> tuple[list[Sample], str]:
    samples: list[Sample] = []
    sample_ids: set[str] = set()
    splits_by_image: dict[Path, str] = {}
    splits_by_digest: dict[str, str] = {}
    splits_by_group: dict[str, str] = {}
    fields = (
        "sample_id", "split", "image_path", "work_order_text", "expected_panel_id",
        "gt_verdict", "gt_reason_code", "scenario_tag",
    )
    manifest_bytes = path.read_bytes()
    for number, line in enumerate(manifest_bytes.decode("utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("expected a JSON object")
            for field in (*fields, "data_source", "scene_group"):
                if field not in fields and field not in row:
                    continue
                if not isinstance(row.get(field), str) or not row[field].strip():
                    raise ValueError(f"{field} must be a nonempty string")
            sample = Sample(
                **{field: row[field] for field in fields},
                data_source=row.get("data_source", "custom"),
                scene_group=row.get("scene_group"),
            )
            if sample.split not in {"dev", "eval"}:
                raise ValueError("split must be dev or eval")
            if sample.gt_reason_code not in REASONS_BY_VERDICT.get(sample.gt_verdict, ()):
                raise ValueError("ground-truth verdict and reason are inconsistent")
            if sample.sample_id in sample_ids:
                raise ValueError(f"duplicate sample_id {sample.sample_id!r}")
            if sample.scene_group is not None:
                group_split = splits_by_group.setdefault(sample.scene_group, sample.split)
                if group_split != sample.split:
                    raise ValueError("scene_group appears in both dev and eval")
            image = sample.input(path).image_path
            if splits_by_image.setdefault(image, sample.split) != sample.split:
                raise ValueError("image path appears in both dev and eval")
            try:
                with image.open("rb") as handle:
                    digest = hashlib.sha256()
                    for block in iter(lambda: handle.read(1024 * 1024), b""):
                        digest.update(block)
                    image_digest = digest.hexdigest()
            except OSError:
                # The worker records missing/unreadable images as sample failures.
                image_digest = None
            if image_digest is not None:
                if splits_by_digest.setdefault(image_digest, sample.split) != sample.split:
                    raise ValueError("identical image bytes appear in both dev and eval")
            samples.append(sample)
            sample_ids.add(sample.sample_id)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{path}:{number}: {exc}") from exc
    if not samples:
        raise ValueError(f"{path}: empty manifest")
    return samples, hashlib.sha256(manifest_bytes).hexdigest()


def load_image(path: Path, size: tuple[int, int]) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Letterbox with no stretching. Return the content rectangle for fixture calibration."""
    from PIL import Image, ImageOps

    with Image.open(path) as source:
        rgb = ImageOps.exif_transpose(source).convert("RGB")
    content = ImageOps.contain(rgb, size, Image.Resampling.LANCZOS)
    offset_x = (size[0] - content.width) // 2
    offset_y = (size[1] - content.height) // 2
    canvas = Image.new("RGB", size, (20, 20, 20))
    canvas.paste(content, (offset_x, offset_y))
    return canvas, (offset_x, offset_y, content.width, content.height)

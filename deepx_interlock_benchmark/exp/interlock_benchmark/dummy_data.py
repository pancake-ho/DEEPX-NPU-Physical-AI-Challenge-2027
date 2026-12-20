"""Create twelve mock panel photographs, with disjoint dev and eval panel IDs."""

from __future__ import annotations

import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

FIXTURE_SIZE = (960, 540)
# Calibrated rectangle for the mock SW1 lamp, in native image coordinates.
DEMO_LAMP_ROI = (402, 198, 558, 354)

CASES = (
    ("normal_match", "ON", "ON"),
    ("wrong_panel_id", "OFF", "OFF"),
    ("wrong_switch_state", "ON", "OFF"),
    ("paraphrased_order", "OFF", "OFF"),
    ("low_light_or_occluded", "ON", "ON"),
    ("wrong_switch_state", "OFF", "ON"),
    ("normal_match", "OFF", "OFF"),
    ("wrong_panel_id", "ON", "ON"),
    ("wrong_switch_state", "OFF", "ON"),
    ("paraphrased_order", "ON", "ON"),
    ("low_light_or_occluded", "OFF", "OFF"),
    ("paraphrased_order", "ON", "OFF"),
)


def font(size: int):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def render_panel(panel_id: str, state: str, occluded: bool) -> Image.Image:
    image = Image.new("RGB", FIXTURE_SIZE, "#c5cbd1")
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((28, 24, 931, 515), radius=24, fill="#eaf0f3", outline="#26333f", width=7)
    draw.rectangle((104, 62, 856, 153), fill="#ffffff", outline="#2b3338", width=3)
    draw.text((480, 107), f"PANEL ID: {panel_id}", font=font(57), fill="#13171b", anchor="mm")
    draw.ellipse((394, 190, 566, 362), fill="#272d34")
    lamp_color = "#149744" if state == "ON" else "#ca262d"
    draw.ellipse((414, 210, 546, 342), fill=lamp_color, outline="#151e24", width=4)
    draw.text((480, 397), "SW1", font=font(47), fill="#16191c", anchor="mm")
    draw.text((480, 469), "GREEN = ON    RED = OFF", font=font(28), fill="#16191c", anchor="mm")
    if occluded:
        draw.rounded_rectangle((382, 179, 576, 369), radius=8, fill="#525b63")
        image = ImageEnhance.Brightness(image).enhance(0.48)
        image = image.filter(ImageFilter.GaussianBlur(radius=2.0))
        rng = random.Random(panel_id)
        noise = Image.frombytes("L", FIXTURE_SIZE, rng.randbytes(FIXTURE_SIZE[0] * FIXTURE_SIZE[1]))
        image = Image.blend(image, noise.convert("RGB"), alpha=0.10)
    return image


def create_dummy_data(manifest: Path) -> int:
    image_dir = manifest.parent / "dummy_panels"
    if manifest.exists() or image_dir.exists():
        raise FileExistsError(f"{manifest} or {image_dir} already exists; choose a fresh --manifest path")
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".dummy-", dir=manifest.parent) as temporary:
        staging = Path(temporary)
        (staging / image_dir.name).mkdir()
        rows = []
        for index, (scenario, shown_state, required_state) in enumerate(CASES, 1):
            split = "dev" if index <= 6 else "eval"
            shown_id = f"PNL-{300 + index}"
            expected_id = f"PNL-{700 + index}" if scenario == "wrong_panel_id" else shown_id
            order_text = f"Panel ID: {expected_id}\nRequired state: SW1 = {required_state}"
            if scenario == "paraphrased_order":
                description = "energized" if required_state == "ON" else "de-energized"
                order_text = f"Work only on {expected_id}. Keep SW1 {description}."
                if index == 12:
                    order_text = f"Proceed at {expected_id} only after confirming that SW1 is energized."
            if scenario == "wrong_panel_id":
                verdict, reason = "MISMATCH", "PANEL_ID_MISMATCH"
            elif scenario == "low_light_or_occluded":
                verdict, reason = "UNCERTAIN", "OCCLUDED_OR_BLUR"
            elif shown_state != required_state:
                verdict, reason = "MISMATCH", "STATE_MISMATCH"
            else:
                verdict, reason = "MATCH", "OK"
            sample_id = f"dummy-{index:02d}"
            relative = Path(image_dir.name) / f"{sample_id}.png"
            render_panel(shown_id, shown_state, scenario == "low_light_or_occluded").save(staging / relative)
            rows.append({
                "sample_id": sample_id, "split": split, "image_path": relative.as_posix(),
                "work_order_text": order_text, "expected_panel_id": expected_id,
                "gt_verdict": verdict, "gt_reason_code": reason, "scenario_tag": scenario,
                "data_source": "synthetic_demo", "scene_group": shown_id,
            })
        staged_manifest = staging / "manifest.tmp"
        staged_manifest.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
        )
        (staging / image_dir.name).rename(image_dir)
        # An exclusive link avoids replacing a manifest created by another process.
        manifest.hardlink_to(staged_manifest)
    return len(rows)

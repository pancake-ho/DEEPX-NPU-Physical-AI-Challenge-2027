"""EasyOCR plus explicit, conservative panel ID and control-state rules."""

from __future__ import annotations

import json
import math
import re
import unicodedata
from dataclasses import dataclass

from config import BenchmarkConfig
from dummy_data import DEMO_LAMP_ROI, FIXTURE_SIZE

ID = r"[A-Z][A-Z0-9]{0,11}\s*[-–]\s*[0-9][A-Z0-9]{1,11}"
KNOWN_ID = r"(?:PNL|DB|MDB|MCC|PANEL)\s*[-–]\s*[0-9][A-Z0-9]{1,11}"
CONTROL = r"(?:SW|CB|V|VALVE|BREAKER|SWITCH)[ -]?[0-9]{1,3}"
STATE = r"ON|OFF|OPEN|CLOSED|ENERGIZED|DE[- ]ENERGIZED|켜짐|꺼짐|열림|닫힘"
ID_LABEL = r"(?:PANEL\s*ID|EQUIPMENT\s*ID|설비\s*ID|패널\s*ID)"
ID_CLAUSE = re.compile(
    rf"(?:{ID_LABEL}\s*[:=]\s*|WORK ONLY ON\s+)(?P<id>{ID})"
)
STATE_CLAUSE = re.compile(
    rf"(?:REQUIRED STATE\s*[:=]\s*|요구\s*상태\s*[:=]\s*)?"
    rf"(?P<control>{CONTROL})\s*(?:[:=]|MUST BE|SHALL BE)\s*(?P<state>{STATE})"
)
KEEP_CLAUSE = re.compile(
    rf"KEEP\s+(?P<control>{CONTROL})\s+(?P<state>{STATE})"
)
OCR_ID = re.compile(rf"(?:{ID_LABEL}\s*[:=]?\s*(?P<labeled>{ID})|(?P<standalone>{KNOWN_ID}))")
ACTUAL = re.compile(rf"ACTUAL\s+(?P<control>{CONTROL})\s*[:=]\s*(?P<state>{STATE})")


def normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).strip().upper()


def panel_key(text: str) -> str:
    return re.sub(r"\s+", "", text).replace("–", "-")


def control_key(text: str) -> str:
    return re.sub(r"[ -]", "", text)


def state_key(text: str) -> str:
    aliases = {
        "ENERGIZED": "ON", "DE-ENERGIZED": "OFF", "DE ENERGIZED": "OFF",
        "켜짐": "ON", "꺼짐": "OFF", "열림": "OPEN", "닫힘": "CLOSED",
    }
    return aliases.get(text, text)


@dataclass(frozen=True)
class Order:
    panel_id: str | None
    controls: tuple[tuple[str, str], ...]
    complete: bool


def parse_order(text: str) -> Order:
    panels: set[str] = set()
    states: dict[str, str] = {}
    complete = True
    for clause in filter(None, map(str.strip, re.split(r"[;\n.]+", normalize(text)))):
        id_match = ID_CLAUSE.fullmatch(clause)
        if id_match:
            panels.add(panel_key(id_match["id"]))
            continue
        state_match = STATE_CLAUSE.fullmatch(clause) or KEEP_CLAUSE.fullmatch(clause)
        if state_match is None:
            complete = False
            continue
        control = control_key(state_match["control"])
        state = state_key(state_match["state"])
        if states.setdefault(control, state) != state:
            complete = False
    panel_id = next(iter(panels)) if len(panels) == 1 else None
    return Order(panel_id, tuple(states.items()), complete and bool(panel_id and states))


def read_panel_id(readings: list[tuple[str, float]], confidence: float) -> str | None:
    candidates: dict[str, float] = {}
    for text, score in readings:
        match = OCR_ID.fullmatch(text)
        if match is None:
            continue
        identifier = panel_key(match["labeled"] or match["standalone"])
        candidates[identifier] = max(score, candidates.get(identifier, 0.0))
    if len(candidates) == 1:
        panel_id, score = next(iter(candidates.items()))
        if score >= confidence:
            return panel_id
    return None


def display_states(readings: list[tuple[str, float]], confidence: float) -> dict[str, str]:
    evidence: dict[str, dict[str, float]] = {}
    for text, score in readings:
        match = ACTUAL.fullmatch(text)
        if match is None:
            continue
        states = evidence.setdefault(control_key(match["control"]), {})
        state = state_key(match["state"])
        states[state] = max(score, states.get(state, 0.0))
    return {
        control: next(iter(states))
        for control, states in evidence.items()
        if len(states) == 1 and next(iter(states.values())) >= confidence
    }


def demo_lamp_state(rgb, content_rectangle: tuple[int, int, int, int]) -> str | None:
    """Use only the documented RGB/position convention of the fixed dummy panel."""
    x, y, width, height = content_rectangle
    source_w, source_h = FIXTURE_SIZE
    left, top, right, bottom = DEMO_LAMP_ROI
    roi = rgb[
        y + round(top * height / source_h):y + round(bottom * height / source_h),
        x + round(left * width / source_w):x + round(right * width / source_w),
    ].astype("int16")
    if not roi.size:
        return None
    red, green, blue = roi.transpose(2, 0, 1)
    green_fraction = float(((green >= 90) & (green - red >= 42) & (green - blue >= 35)).mean())
    red_fraction = float(((red >= 90) & (red - green >= 48) & (red - blue >= 42)).mean())
    if green_fraction >= 0.35 and red_fraction < 0.12:
        return "ON"
    if red_fraction >= 0.35 and green_fraction < 0.12:
        return "OFF"
    return None


class OCRVerifier:
    def __init__(self, config: BenchmarkConfig, device):
        import easyocr

        self.config = config
        self.reader = easyocr.Reader(
            list(config.ocr_languages), gpu=device.type == "cuda",
            download_enabled=not config.offline, verbose=False,
        )
        self.metadata = {
            "model": "EasyOCR/CRAFT + rules",
            "state_mode": config.ocr_state_mode,
            "confidence_threshold": config.ocr_confidence,
            "languages": list(config.ocr_languages),
            "dtype": "EasyOCR default",
        }

    def prepare(self, image, content_rectangle, work_order_text):
        import numpy as np

        return np.asarray(image), content_rectangle, parse_order(work_order_text)

    def infer(self, prepared):
        pixels, _, _ = prepared
        return self.reader.readtext(
            pixels, detail=1, paragraph=False, batch_size=1, workers=0,
            mag_ratio=1.5, rotation_info=None,
        )

    def interpret(self, prepared, raw):
        pixels, rectangle, order = prepared
        readings = [
            (normalize(text), float(score)) for _, text, score in raw
            if text and score is not None and math.isfinite(score)
        ]
        confidence = self.config.ocr_confidence
        observed_id = read_panel_id(readings, confidence)
        if self.config.ocr_state_mode == "demo-color":
            lamp_state = demo_lamp_state(pixels, rectangle)
            observed_states = {"SW1": lamp_state} if lamp_state is not None else {}
        else:
            observed_states = display_states(readings, confidence)

        verdict, reason = "UNCERTAIN", "OCCLUDED_OR_BLUR"
        if order.panel_id is None:
            reason = "PARSE_ERROR"
        elif observed_id is not None and observed_id != order.panel_id:
            verdict, reason = "MISMATCH", "PANEL_ID_MISMATCH"
        elif observed_id == order.panel_id:
            opposed_state = {"ON": "OFF", "OFF": "ON", "OPEN": "CLOSED", "CLOSED": "OPEN"}
            if any(observed_states.get(control) == opposed_state[required] for control, required in order.controls):
                verdict, reason = "MISMATCH", "STATE_MISMATCH"
            elif not order.complete:
                reason = "PARSE_ERROR"
            elif all(observed_states.get(control) == required for control, required in order.controls):
                verdict, reason = "MATCH", "OK"
        diagnostic = {
            "observed_panel_id": observed_id, "observed_states": observed_states,
            "recognized_text": [{"text": text[:150], "confidence": score} for text, score in readings[:12]],
            "order_format_supported": order.complete,
        }
        return json.dumps({"verdict": verdict, "reason_code": reason}), diagnostic

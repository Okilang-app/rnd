"""Static checks that labeling configs match the names our importers parse."""

import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "infrastructure/label-studio"


def names(file):
    return {e.get("name") for e in ET.parse(ROOT / file).iter() if e.get("name")}


def test_learning_behavior_config():
    from learning_behavior.schemas import ErrorCategory, ObservableBehavior

    tree = ET.parse(ROOT / "learning_behavior.xml")
    assert {"behavior", "errors", "skills", "evidence", "uncertainty", "response"} <= names(
        "learning_behavior.xml"
    )
    values = {e.get("value") for e in tree.iter("Choice")}
    assert {c.value for c in ErrorCategory} <= values
    assert {b.value for b in ObservableBehavior} <= values


def test_speech_configs():
    assert {"audio", "language", "transcription", "quality"} <= names("speech_transcription.xml")
    assert {"audio", "phone_error", "observed"} <= names("speech_phonemes.xml")

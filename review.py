"""Inspect saved predictions without ML dependencies."""
import json
from pathlib import Path

for sample in json.loads(Path(__file__).with_name("examples.json").read_text(encoding="utf8")):
    predictions = sample.get("top3", sample.get("detections", []))
    labels = [f"{item['class']} ({item['confidence']:.1%})" for item in predictions]
    print(sample["image"], ", ".join(labels) or "no detections")

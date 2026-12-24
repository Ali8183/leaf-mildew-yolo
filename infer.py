import argparse
import json
from pathlib import Path
import os

from PIL import Image, ImageOps


def load_leaf_model(model_path):
    import torch
    from torch import nn
    from ultralytics import YOLO
    from ultralytics.nn.modules.block import Bottleneck, C3, DFL, SPPF
    from ultralytics.nn.modules.conv import Concat, Conv
    from ultralytics.nn.modules.head import Detect
    from ultralytics.nn.tasks import DetectionModel

    checkpoint_types = [
        set, nn.SiLU, nn.BatchNorm2d, nn.ModuleList, nn.Sequential,
        nn.Conv2d, nn.MaxPool2d, nn.Upsample, Bottleneck, C3, DFL, SPPF,
        Concat, Conv, Detect, DetectionModel,
    ]
    os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
    with torch.serialization.safe_globals(checkpoint_types):
        return YOLO(model_path)


def yolo_predictions(model, inputs, output, threshold):
    for path in inputs:
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        result = model.predict(image, device="cpu", imgsz=640, conf=threshold, verbose=False)[0]
        annotated = result.plot()[..., ::-1]
        filename = f"{path.stem}-tespit.jpg"
        Image.fromarray(annotated).save(output / filename, quality=92)
        yield {
            "image": path.name,
            "annotated": filename,
            "threshold": threshold,
            "mask_count": len(result.masks.data) if result.masks is not None else 0,
            "detections": [
                {
                    "class": result.names[int(box.cls.item())],
                    "confidence": float(box.conf.item()),
                    "xyxy": box.xyxy[0].tolist(),
                }
                for box in result.boxes
            ],
        }


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description='Yaprakta külleme tespiti')
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=root / "demo-ciktilari")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    assets = root / "modeller"
    model = load_leaf_model(assets / "best2.pt")
    predictions = yolo_predictions(model, args.images, args.output, threshold=0.50)
    report = json.dumps(list(predictions), ensure_ascii=False, indent=2)
    (args.output / "yaprak-sonuclar.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()

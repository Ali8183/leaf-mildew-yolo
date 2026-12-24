# Powdery mildew detection

Inspect the confidence scores for candidate regions on three leaves.

![Powdery mildew detection](https://raw.githubusercontent.com/Ali8183/Ali8183/main/assets/leaf.gif)

*Output from review.py using saved detections. Labels are abbreviated for readability.*

Locate possible powdery mildew regions on leaves with YOLO.

## Inspect the saved run

Run `python review.py` with Python 3.10+ to read [the archived output](examples.json). No model or network access is required.

With a 0.50 confidence threshold, the three saved examples produced 1, 2 and 3 boxes. They are candidate regions, not a diagnosis.

These three samples illustrate behavior. They cannot establish accuracy on unseen data.

## Run inference on a new image

Use a Python 3.12 virtual environment. Supply a trusted, compatible pt checkpoint at `modeller/best2.pt`. Model weights, training data and source photographs are excluded. The detector expects a task-specific Ultralytics checkpoint.

```sh
python -m pip install -r requirements.txt
python infer.py sample.jpg --output results
```

The command writes a JSON report to the chosen directory. It also writes annotated JPEGs.

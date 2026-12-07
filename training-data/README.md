# Small everyday objects: dataset and experimental model

[Download the YOLO ZIP](small-everyday-objects.zip). It contains **72 real photos** and
their bounding boxes: **44 train, 14 validation and 14 test**. The splits contain
distinct source photos. Class IDs are pen (0), cell phone (1), comb (2), and phone case (3).

The ZIP contains `data.yaml`, `images/`, `labels/` and `photo-credits.json`. The latter records
the creator, source, license and image checksum for every photo. Images were resized and
re-encoded. The source annotations and credits are tracked in [backend/data](../backend/data).
The app's built-in dataset import only adds the training partition. To use the fixed
validation and test splits, extract the full ZIP and train from its YAML on the command line.

## Measured results

The experimental model fine-tunes Ultralytics YOLOv8n at 416 px for 30 epochs.
The selected checkpoint is chosen on validation, then evaluated on the separate test split.
The [recorded results](held-out-results.json) use 14 test photos and 20 labeled boxes.

| Class | Test boxes | AP at IoU 0.50 |
|---|---:|---:|
| Pen | 10 | 28.8% |
| Cell phone | 8 | 60.6% |
| Comb | 1 | 100.0% |
| Phone case | 1 | 100.0% |

Mean AP50 was 72.3% and mean AP50–95 was 67.9%. These are summary detection metrics,
not the percentage of all objects correctly recognized. The comb and case results are
each based on only one box, and the test split has no verified negative-only photos.
For example, using a fixed 25% confidence threshold with the exported ONNX model,
6 of 20 annotated targets matched the correct class and overlapped the reference box
by at least 50% on the full-image pass; none of those matches were pens.
Do not use these numbers as evidence of general accuracy.

## Run it or retrain it

Choose **Small objects (experimental)** in Image or Live Detection. It is not used in
place of the general Objects365 detector. The backend checkpoint is also available in
Settings when connected.

```bash
python scripts/train_small_objects.py --data small-everyday-objects/data.yaml --out runs/small-objects
```

The checked-in artifacts are the [PyTorch checkpoint](../models/small-everyday-objects.pt)
and [compressed browser model](../frontend/models/small-everyday-objects.onnx.gz).
Both are derived from [Ultralytics YOLOv8n](https://github.com/ultralytics/assets/releases/tag/v8.3.0)
and distributed under [AGPL-3.0](../frontend/public/models/AGPL-3.0.txt).
The frontend build unpacks and verifies the browser weights. Use
`scripts/prepare_small_objects.py` to rebuild the credited dataset from its source manifests.
If you retrain, validate again on separate photos before replacing any bundled weights.

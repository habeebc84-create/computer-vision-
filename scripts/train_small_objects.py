"""Fine-tune four small-object classes and evaluate the untouched test split."""
import argparse
import json
from pathlib import Path

import torch
from ultralytics import YOLO

from prepare_small_objects import NAMES, SEED


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--weights", default="yolov8n.pt")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    args.out = args.out.resolve()
    if args.out.exists():
        p.error("--out should be a new run directory")
    data = str(args.data.resolve())
    torch.set_num_threads(4)
    if args.device == "cpu":
        torch.backends.mkldnn.enabled = True
    model = YOLO(args.weights)
    model.train(
        data=data, epochs=args.epochs, imgsz=416, batch=8, device=args.device,
        workers=0, seed=SEED, freeze=10, amp=False, plots=False,
        optimizer="AdamW", lr0=0.0005, warmup_bias_lr=0.0, patience=15, mosaic=0.0, close_mosaic=0,
        project=str(args.out), name="train", exist_ok=False, verbose=False,
    )
    best = YOLO(args.out / "train" / "weights" / "best.pt")
    test = best.val(data=data, split="test", imgsz=416, batch=8, rect=False,
                    device=args.device, workers=0, plots=False, verbose=False,
                    project=str(args.out), name="test", exist_ok=False)
    support = dict(zip(NAMES, (int(test.nt_per_class[i]) for i in range(len(NAMES)))))
    result = {
        "epochs_requested": args.epochs, "seed": SEED, "image_size": 416,
        "test": {k: float(v) for k, v in test.results_dict.items()},
        "test_instances": support,
        "test_ap50_by_class": {NAMES[i]: float(v) for i, v in zip(test.ap_class_index, test.box.ap50)},
    }
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    best.export(format="onnx", imgsz=416, batch=1, dynamic=False,
                opset=17, simplify=False, device="cpu")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

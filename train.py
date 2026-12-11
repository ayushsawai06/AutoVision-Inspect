import argparse
import os
from pathlib import Path

os.environ.setdefault("YOLO_AUTOINSTALL", "false")

from ultralytics import YOLO


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune a YOLOv8n detector on a YOLO-format defect dataset."
    )
    parser.add_argument("--data", required=True, help="Path to the dataset YAML file")
    parser.add_argument(
        "--base-model",
        default="yolov8n.pt",
        help="Starting checkpoint or Ultralytics model name (default: yolov8n.pt)",
    )
    parser.add_argument("--epochs", type=positive_int, default=100)
    parser.add_argument("--imgsz", type=positive_int, default=640)
    parser.add_argument("--batch", type=positive_int, default=16)
    parser.add_argument("--workers", type=positive_int, default=4)
    parser.add_argument("--device", default="cpu", help="cpu, 0, 0,1, or another supported device")
    parser.add_argument("--project", default="runs/detect")
    parser.add_argument("--name", default="vehicle-damage")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    dataset_yaml = Path(args.data).expanduser()
    if not dataset_yaml.is_file():
        raise FileNotFoundError("Dataset YAML file not found: {}".format(dataset_yaml))

    model = YOLO(args.base_model)
    model.train(
        data=str(dataset_yaml.resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        project=args.project,
        name=args.name,
        seed=args.seed,
        deterministic=True,
    )

    best_weights = getattr(getattr(model, "trainer", None), "best", None)
    if best_weights is None or not Path(best_weights).is_file():
        raise RuntimeError("Training finished without producing a best.pt checkpoint")
    print("Fine-tuned weights saved to: {}".format(best_weights))


if __name__ == "__main__":
    main()


from pathlib import Path
import argparse

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(
        description="Train YOLOv8n on the office-item dataset."
    )

    parser.add_argument(
        "--data",
        default="dataset_clean/data.yaml",
        help="Path to the YOLO dataset configuration.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Training image size.",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=16,
        help="Training batch size.",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Training device: cpu, mps, or CUDA GPU index.",
    )
    parser.add_argument(
        "--name",
        default="detect_50ep",
        help="Name of the training run.",
    )

    args = parser.parse_args()

    data_path = Path(args.data)

    if not data_path.is_file():
        parser.error(
            f"Dataset configuration not found: {data_path}. "
            "Run src/prepare_detection_labels.py first."
        )

    model = YOLO("yolov8n.pt")

    model.train(
        data=str(data_path.resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        name=args.name,
    )


if __name__ == "__main__":
    main()

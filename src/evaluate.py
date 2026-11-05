
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    classification_report,
)
from ultralytics import YOLO


MODEL_PATH = Path("models/best.pt")
TEST_IMAGES = Path("dataset_clean/test/images")
TEST_LABELS = Path("dataset_clean/test/labels")
OUTPUT_DIR = Path("results/classification")

CLASS_NAMES = [
    "phone",
    "mouse",
    "keyboard",
    "mug",
    "bottle",
    "notebook",
    "pen",
    "stapler",
]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(MODEL_PATH))
    true_labels = []
    predicted_labels = []

    image_paths = sorted(
        p for p in TEST_IMAGES.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    for image_path in image_paths:
        label_path = TEST_LABELS / f"{image_path.stem}.txt"

        if not label_path.exists():
            continue

        annotations = [
            line for line in label_path.read_text().splitlines()
            if line.strip()
        ]

        # Single-object classification subset only
        if len(annotations) != 1:
            continue

        true_class = int(annotations[0].split()[0])

        result = model.predict(
            source=str(image_path),
            imgsz=640,
            conf=0.25,
            device="cpu",
            verbose=False,
        )[0]

        if len(result.boxes) == 0:
            predicted_class = 8  # No detection
        else:
            confidences = result.boxes.conf.cpu().numpy()
            best_index = int(np.argmax(confidences))
            predicted_class = int(
                result.boxes.cls[best_index].item()
            )

        true_labels.append(true_class)
        predicted_labels.append(predicted_class)

    accuracy = accuracy_score(true_labels, predicted_labels)
    macro_f1 = f1_score(
        true_labels,
        predicted_labels,
        labels=list(range(8)),
        average="macro",
        zero_division=0,
    )

    print(f"\nImages evaluated: {len(true_labels)}")
    print(f"Classification accuracy: {accuracy:.4f}")
    print(f"Macro-F1: {macro_f1:.4f}")

    print("\nClassification report:")
    print(
        classification_report(
            true_labels,
            predicted_labels,
            labels=list(range(8)),
            target_names=CLASS_NAMES,
            zero_division=0,
        )
    )

    matrix = confusion_matrix(
        true_labels,
        predicted_labels,
        labels=list(range(9)),
    )

    fig, ax = plt.subplots(figsize=(11, 9))
    ax.imshow(matrix)

    labels = CLASS_NAMES + ["no_detection"]

    ax.set_xticks(range(9), labels, rotation=45, ha="right")
    ax.set_yticks(range(9), labels)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_title("Single-Object Classification Confusion Matrix")

    for i in range(9):
        for j in range(9):
            ax.text(j, i, str(matrix[i, j]),
                    ha="center", va="center", fontsize=8)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=200)
    plt.close(fig)

    print(f"\nResults saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

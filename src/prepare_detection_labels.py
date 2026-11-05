
from pathlib import Path
import shutil

SOURCE = Path("dataset")
DESTINATION = Path("dataset_clean")


def convert_annotation(line):
    values = line.split()

    if len(values) == 5:
        return line.strip()

    if len(values) < 7 or (len(values) - 1) % 2 != 0:
        raise ValueError(f"Invalid annotation: {line}")

    class_id = values[0]
    coordinates = list(map(float, values[1:]))

    xs = coordinates[0::2]
    ys = coordinates[1::2]

    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)

    x_center = (xmin + xmax) / 2
    y_center = (ymin + ymax) / 2
    width = xmax - xmin
    height = ymax - ymin

    return (
        f"{class_id} "
        f"{x_center:.6f} {y_center:.6f} "
        f"{width:.6f} {height:.6f}"
    )


def main():
    converted = 0

    for split in ("train", "valid", "test"):
        source_images = SOURCE / split / "images"
        source_labels = SOURCE / split / "labels"

        destination_images = DESTINATION / split / "images"
        destination_labels = DESTINATION / split / "labels"

        destination_images.mkdir(parents=True, exist_ok=True)
        destination_labels.mkdir(parents=True, exist_ok=True)

        for image in source_images.iterdir():
            if image.is_file():
                target = destination_images / image.name
                if not target.exists():
                    shutil.copy2(image, target)

        for label_file in source_labels.glob("*.txt"):
            converted_lines = []

            for line in label_file.read_text().splitlines():
                if not line.strip():
                    continue

                if len(line.split()) != 5:
                    converted += 1

                converted_lines.append(convert_annotation(line))

            output = destination_labels / label_file.name
            output.write_text("\n".join(converted_lines) + "\n")

        print(f"{split}: completed")

    print(f"Converted polygon annotations: {converted}")


    # Create a portable YOLO configuration
    import yaml

    source_config = SOURCE / "data.yaml"
    destination_config = DESTINATION / "data.yaml"

    config = yaml.safe_load(source_config.read_text())
    config["path"] = str(DESTINATION.resolve())
    config["train"] = "train/images"
    config["val"] = "valid/images"
    config["test"] = "test/images"

    destination_config.write_text(
        yaml.safe_dump(config, sort_keys=False)
    )

    print(f"Dataset configuration saved: {destination_config}")


if __name__ == "__main__":
    main()

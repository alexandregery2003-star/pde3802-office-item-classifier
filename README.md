
# PDE3802 – Office Item Recognition

## Project Overview

This repository contains the office-item recognition system developed for PDE3802 Artificial Intelligence in Robotics, Assessment 1.

The project uses a trained YOLOv8n object-detection model to recognise common office items from images or a live webcam. It supports the vision component of our proposed autonomous office-organising robot.

The implemented system focuses on object recognition. Robot navigation and physical object manipulation are covered in the design report rather than the Python implementation.

## Supported Objects

The model recognises eight classes:

1. Phone
2. Mouse
3. Keyboard
4. Mug
5. Bottle
6. Notebook
7. Pen
8. Stapler

The class order follows the dataset's YOLO annotation IDs, numbered 0–7.

## Technologies Used

- Python
- Ultralytics YOLOv8n
- PyTorch
- OpenCV
- NumPy
- Scikit-learn
- Matplotlib
- Pillow

The model was trained for 50 epochs using 640 × 640 images. Evaluation and integration testing were performed using Python 3.9.6 and Ultralytics 8.4.192.

## Dataset

The dataset contains 12,311 images across three splits:

| Split | Images |
|---|---:|
| Training | 10,242 |
| Validation | 1,339 |
| Testing | 730 |

Dataset download:

https://drive.google.com/file/d/1F8jOC3yX3VuVT5gIt0kXsKPX5YfeZYSG/view?usp=sharing

Download and extract the dataset, then place its folders inside `dataset/`:

    dataset/
      data.yaml
      train/
        images/
        labels/
      valid/
        images/
        labels/
      test/
        images/
        labels/

The dataset contains some segmentation annotations mixed with detection labels. The preprocessing script converts these polygons into bounding boxes and saves a separate cleaned dataset.

Run:

    python src/prepare_detection_labels.py

This generates `dataset_clean/` and its YOLO configuration file.

## Installation

Clone the repository:

    git clone https://github.com/alexandregery2003-star/pde3802-office-item-classifier.git

Open the project folder:

    cd pde3802-office-item-classifier

Create a Python virtual environment:

    python3 -m venv .venv

Activate it on macOS or Linux:

    source .venv/bin/activate

On Windows:

    .venv\Scripts\activate

Install the dependencies:

    pip install -r requirements.txt

## Trained Model

The evaluated model is YOLOv8n, trained for 50 epochs.

The selected weights are from Farish's `detect_50ep` training run.

The model file should be placed at:

    models/best.pt

The weights are not stored on the evaluation branch because `.pt` files are excluded by `.gitignore`.

To obtain the exact evaluated weights from Farish's GitHub branch, run the following from the repository root after cloning and fetching the remote branches:

    git fetch origin
    git show origin/Yolo-V8:runs/detect/detect_50ep/weights/best.pt > models/best.pt

The model can then be used without retraining.

## Running Predictions

### Image Prediction

Run:

    python src/predict.py --model models/best.pt --source path/to/image.jpg

Replace `path/to/image.jpg` with the actual image path.

To export predictions to CSV:

    python src/predict.py --model models/best.pt --source path/to/image.jpg --csv results/predictions.csv

### Webcam Prediction

Run:

    python src/predict.py --model models/best.pt --source camera

The application opens the webcam and displays the detected object, its confidence score and a bounding box.

Press `q` to exit the camera window.

The interface also supports confidence thresholds, bounding-box smoothing and optional display of additional detected objects.

For all available options:

    python src/predict.py --help

## Model Evaluation

Evaluation was conducted using the held-out test split.

### Object Detection Results

The full cleaned test set contained 730 images and 1,052 annotated objects.

| Metric | Result |
|---|---:|
| Precision | 85.3% |
| Recall | 73.1% |
| mAP@0.5 | 79.3% |
| mAP@0.5:0.95 | 61.1% |

To reproduce the detection evaluation:

    yolo detect val model=models/best.pt data=dataset_clean/data.yaml split=test imgsz=640 batch=8 device=cpu plots=True

### Single-Object Classification Results

A separate image-level evaluation was performed on the 599 test images containing exactly one annotated object.

| Metric | Result |
|---|---:|
| Classification accuracy | 96.66% |
| Macro-F1 | 92.85% |

These results were calculated using the highest-confidence detection as the image-level prediction. Images without a detection were counted as incorrect.

To reproduce the classification evaluation:

    python src/evaluate.py

The confusion matrix is available at:

    results/classification/confusion_matrix.png

These classification results apply only to the 599-image single-object subset. They should not be interpreted as overall detection accuracy.

For the full methodology and per-class results, see `docs/EVALUATION.md`.

## Project Structure

    pde3802-office-item-classifier/
    ├── README.md
    ├── DATASET_CARD.md
    ├── requirements.txt
    ├── dataset/
    │   └── data.yaml
    ├── models/
    ├── src/
    │   ├── train.py
    │   ├── predict.py
    │   ├── evaluate.py
    │   └── prepare_detection_labels.py
    ├── results/
    │   └── classification/
    │       └── confusion_matrix.png
    └── docs/
        └── EVALUATION.md

The dataset images, cleaned dataset and selected model weights are not committed to the evaluation branch. They must be obtained separately as described above.

## Troubleshooting

**Model file not found:** Confirm that `models/best.pt` exists and that commands are being run from the repository root.

**Dataset path error:** Ensure that `dataset/` contains the `train`, `valid` and `test` directories. Run the preprocessing script before evaluation.

**Camera does not open:** Check that the computer has a webcam and that the terminal or Python application has permission to access it.

**Missing Python packages:** Activate the virtual environment and run `pip install -r requirements.txt`.

**Incorrect class names:** Use the provided dataset and trained model together. Their class IDs must follow the same order.

## Limitations

The software performs object recognition but does not control a physical robot.

Performance differs between object classes, particularly mice and notebooks. The dataset is also imbalanced. A SHA-256 comparison of all 12,311 images found no exact duplicates between the training, validation and test sets. However, visually similar images, resized copies and augmented versions of the same original image have not yet been checked.

Further testing with new images and different environments would be needed to establish how well the model generalises.

## Group Contributions

- **Melanie:** Dataset collection and preparation.
- **Farish:** YOLOv8 model training and original prediction program.
- **Alexandre:** Evaluation, annotation-format correction, performance analysis and integration testing.

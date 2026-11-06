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

The class order follows the dataset's YOLO annotation IDs, numbered 0–7. The trained model uses `water_bottle` and `Pen` for classes 4 and 6.

## Technologies Used

- Python
- Ultralytics YOLOv8n
- PyTorch
- OpenCV
- NumPy
- Scikit-learn
- Matplotlib
- Pillow

The model was trained for 50 epochs using 640 × 640 images.

## Dataset

The dataset contains 12,311 images across three splits:

| Split | Images |
|---|---:|
| Training | 10,242 |
| Validation | 1,339 |
| Testing | 730 |
| **Total** | **12,311** |

Dataset download:

https://drive.google.com/file/d/1F8jOC3yX3VuVT5gIt0kXsKPX5YfeZYSG/view?usp=sharing

Download and extract the dataset into the `dataset/` folder.

Expected structure:

```text
dataset/
├── data.yaml
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

Some annotations contain segmentation polygons rather than detection bounding boxes.

The preprocessing script converts these annotations into YOLO bounding-box format while preserving the original dataset.

Run from the repository root:

```bash
python src/prepare_detection_labels.py
```

This generates the `dataset_clean/` folder and its configuration file.

For dataset sources, class distribution and annotation details, see `DATASET_CARD.md`.

## Installation

Clone the repository:

```bash
git clone https://github.com/alexandregery2003-star/pde3802-office-item-classifier.git
cd pde3802-office-item-classifier
```

Create a Python virtual environment:

```bash
python3 -m venv .venv
```

Activate it on macOS or Linux:

```bash
source .venv/bin/activate
```

On Windows:

```powershell
.venv\Scripts\activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

## Trained Model

The project uses a YOLOv8n object-detection model trained for 50 epochs.

The selected weights come from Farish's `detect_50ep` training run.

The trained model is included in the repository:

```text
models/best.pt
```

The model can be used for predictions without retraining.

## Running Predictions

All commands below should be run from the repository root.

### Image Prediction

To recognise an object in an image:

```bash
python src/predict.py --model models/best.pt --source path/to/image.jpg
```

Replace `path/to/image.jpg` with an actual image path.

To save predictions to a CSV file:

```bash
python src/predict.py --model models/best.pt --source path/to/image.jpg --csv results/predictions.csv
```

### Live Camera Prediction

To open the camera in windowed mode:

```bash
python src/predict.py --model models/best.pt --source camera --windowed
```

To start in fullscreen mode:

```bash
python src/predict.py --model models/best.pt --source camera
```

The application displays the detected object's name, confidence score and bounding box.

Camera controls:

| Key | Action |
|---|---|
| Q or Esc | Close the camera |
| F | Toggle fullscreen |
| S | Save a snapshot |
| Space | Freeze or resume |
| H | Show or hide help |

The program also supports confidence thresholds, bounding-box smoothing and optional display of additional detected objects.

To see all available options:

```bash
python src/predict.py --help
```

## Model Evaluation

Evaluation was performed using the held-out test split.

### Object Detection Results

The complete cleaned test set contains 730 images and 1,052 annotated objects.

The recorded detection results are:

| Metric | Result |
|---|---:|
| Precision | 85.3% |
| Recall | 73.1% |
| mAP@0.5 | 79.3% |
| mAP@0.5:0.95 | 61.1% |

To reproduce the detection evaluation after preparing the cleaned dataset:

```bash
yolo detect val model=models/best.pt data=dataset_clean/data.yaml split=test imgsz=640 batch=8 device=cpu plots=True
```

### Single-Object Classification Results

A separate image-level evaluation was performed on 599 test images containing exactly one annotated object.

| Metric | Result |
|---|---:|
| Classification accuracy | 96.66% |
| Macro-F1 | 92.85% |

These results were calculated by comparing the highest-confidence detected class with the annotated class.

Images with no detection were counted as incorrect.

To reproduce this evaluation:

```bash
python src/evaluate.py
```

The generated confusion matrix is saved to:

```text
results/classification/confusion_matrix.png
```

The 96.66% accuracy applies only to the selected single-object subset. It is not the overall object-detection accuracy.

For the full methodology and per-class results, see `docs/EVALUATION.md`.

## Project Structure

```text
pde3802-office-item-classifier/
├── README.md
├── DATASET_CARD.md
├── requirements.txt
├── dataset/
│   └── data.yaml
├── dataset_clean/
├── models/
│   └── best.pt
├── src/
│   ├── train.py
│   ├── predict.py
│   ├── evaluate.py
│   └── prepare_detection_labels.py
├── results/
│   └── classification/
└── docs/
    └── EVALUATION.md
```

The source dataset images and cleaned dataset are excluded from Git because of their size. The trained model is included in `models/best.pt`.

## Troubleshooting

**Model file not found:** Confirm that `models/best.pt` exists and that you are running commands from the repository root.

**Dataset path error:** Check that the extracted dataset contains `train`, `valid` and `test` directories. Run the preprocessing script to generate the cleaned configuration.

**Camera does not open:** Check camera permissions and close other applications that may be using the webcam.

**Missing Python packages:** Activate the virtual environment and run `pip install -r requirements.txt`.

**Incorrect class names:** Ensure the dataset annotation IDs follow the eight-class order used by the trained model.

## Limitations

The software performs object recognition but does not control a physical robot.

Model performance varies between classes. Mice and notebooks show weaker results in parts of the evaluation, and the dataset is imbalanced.

A SHA-256 comparison of the 12,311 images found no exact duplicates between the training, validation and test splits. However, visually similar images, resized copies and augmented versions of the same original image have not been fully checked.

Further testing with independently collected office images and different lighting conditions would help assess how well the model generalises.

## Group Contributions

- **Melanie:** Dataset collection and preparation.
- **Farish:** YOLOv8 model training and original prediction program.
- **Alexandre:** Evaluation, annotation-format correction, performance analysis and integration testing.
# PDE3802 - Office Item Classifier

## Project Overview

This repository contains the image classification component for our PDE3802 Artificial Intelligence in Robotics Assessment 1.

The aim is to develop a Python program that recognises common office items from an image or live camera feed. The classifier forms part of our proposed autonomous office-organising robot.

## Office Item Classes

The program will classify eight office items:

1. Book
2. Bottle
3. Keyboard
4. Mouse
5. Mug
6. Notebook
7. Phone
8. Stapler

## Planned Technology

- Python
- Ultralytics YOLOv8 classification
- OpenCV
- NumPy
- Scikit-learn

## Project Structure

- `dataset/` - Training, validation and testing images
- `results/` - Evaluation results and confusion matrix
- `docs/` - Project documentation
- `DATASET_CARD.md` - Dataset sources and preparation details

## Current Progress

The repository structure has been created. Dataset preparation, model training, prediction and evaluation are still to be completed.

## Assessment Requirements


The final program must:
- Accept an image file or live camera input.
- Predict one of the eight office item classes.
- Display the predicted class and confidence score.
- Report test accuracy and macro-F1.
- Produce a confusion matrix.
- Include a dataset card and testing documentation.
- Provide installation instructions and examples of how to run the program.

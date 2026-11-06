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


===================================================================================================================================================================================================
# Model Evaluation and Integration

## 1. Evaluation Overview

The office-item recognition system was tested using a YOLOv8n object-detection model trained for 50 epochs at an image resolution of 640 × 640 pixels. The model was trained by Farish, while the evaluation and integration testing were carried out separately.

The system recognises eight office objects: phone, mouse, keyboard, mug, bottle, notebook, pen and stapler.

Two evaluations were carried out. The first measured object-detection performance on the full test set of 730 images. The second measured image-level classification performance on the 599 test images containing exactly one annotated object.

Both evaluations used the trained weights from the `detect_50ep` run.

## 2. Dataset Preparation

The dataset prepared by Melanie contained 12,311 images, divided into 10,242 training images, 1,339 validation images and 730 test images.

During the initial evaluation, YOLO reported inconsistent annotation formats and excluded one test image. Further inspection showed that some labels contained segmentation polygons instead of standard detection bounding boxes.

To resolve this, I developed `src/prepare_detection_labels.py`. The script converts polygon coordinates into bounding boxes and leaves existing detection annotations unchanged. The cleaned dataset is saved separately so the original files are preserved.

In total, 218 polygon annotations were converted. The resulting dataset contained 18,256 bounding boxes across the three splits, all of which passed checks for class IDs, annotation format and coordinate boundaries.

The cleaned test set contained 730 images with 1,052 annotated objects.

## 3. Object Detection Results

The trained model was evaluated on the complete cleaned test set using Ultralytics YOLO.

The evaluation measured precision, recall and mean Average Precision (mAP). These metrics assess how well the model identifies objects and predicts their locations.

### Overall Performance

| Metric | Result |
|---|---:|
| Precision | 85.3% |
| Recall | 73.1% |
| mAP@0.5 | 79.3% |
| mAP@0.5:0.95 | 61.1% |

The model achieved higher precision than recall, meaning it was generally more reliable when identifying detected objects than it was at finding every annotated object.

The difference between mAP@0.5 and mAP@0.5:0.95 also shows that performance decreases when stricter bounding-box overlap thresholds are applied.

### Results by Class

| Class | Precision | Recall | mAP@0.5 |
|---|---:|---:|---:|
| Phone | 91.0% | 86.2% | 93.5% |
| Mouse | 85.3% | 52.7% | 63.1% |
| Keyboard | 86.6% | 65.9% | 76.5% |
| Mug | 84.2% | 87.2% | 90.5% |
| Bottle | 84.8% | 77.2% | 89.8% |
| Notebook | 72.9% | 54.7% | 53.0% |
| Pen | 83.3% | 94.0% | 94.2% |
| Stapler | 94.3% | 66.7% | 73.6% |

Pens achieved the highest recall at 94.0%, followed by mugs at 87.2% and phones at 86.2%. Mouse and notebook detection were less consistent, with recalls of 52.7% and 54.7% respectively.

These differences are worth considering because the robot would need to recognise all supported objects rather than perform well on only a few categories.

## 4. Classification Accuracy and Macro-F1

A separate evaluation was conducted to calculate classification accuracy and macro-F1, as required by the assessment.

Since the trained model performs object detection rather than conventional image classification, the evaluation used the 599 test images containing exactly one annotated object.

For each image, the class ID from the annotation was used as the correct label. The model's highest-confidence detection was used as its predicted label, with a detection confidence threshold of 0.25.

If no object was detected, the prediction was recorded as `no_detection` and counted as incorrect.

The remaining 131 test images were not included in this classification calculation: 124 contained multiple annotated objects and seven had no annotated objects. They were still included in the full detection evaluation.

### Overall Classification Results

| Metric | Result |
|---|---:|
| Images evaluated | 599 |
| Accuracy | 96.66% |
| Macro-F1 | 92.85% |

The model correctly identified the object category in most single-object test images. However, this result does not mean that 96.66% of objects were detected and localised correctly across the complete test set.

The macro-F1 score is particularly useful here because the number of test examples differs considerably between classes.

### Classification Results by Class

| Class | Precision | Recall | F1-score | Images |
|---|---:|---:|---:|---:|
| Phone | 0.99 | 0.96 | 0.98 | 156 |
| Mouse | 1.00 | 0.56 | 0.71 | 18 |
| Keyboard | 0.96 | 0.96 | 0.96 | 28 |
| Mug | 0.93 | 1.00 | 0.96 | 41 |
| Bottle | 1.00 | 1.00 | 1.00 | 225 |
| Notebook | 0.98 | 0.97 | 0.97 | 90 |
| Pen | 0.94 | 1.00 | 0.97 | 30 |
| Stapler | 0.83 | 0.91 | 0.87 | 11 |

The classification confusion matrix was generated using Scikit-learn and saved in `results/classification/confusion_matrix.png`.

It includes an additional `no_detection` category for predictions where the model failed to return a bounding box above the confidence threshold.

## 5. Error Analysis

The weakest classification result was obtained for mice, with a recall of 56% and an F1-score of 0.71. Although predictions labelled as mice were precise, the model missed several actual mouse images.

Mouse recognition was also weaker in the detection evaluation, where recall was 52.7%. This suggests that missed detections are a more significant issue for this class than incorrect mouse predictions.

Notebook detection was another weakness. Its detection recall was 54.7%, despite achieving 97% recall in the single-object classification test. This difference suggests that detecting and locating notebooks becomes more difficult in the broader test set than identifying their category in images containing one object.

The dataset is also imbalanced. For example, the training set contained 10,144 bottle annotations compared with 172 mouse annotations and 82 stapler annotations. This may have influenced how well the model learned individual classes.

However, class imbalance alone cannot explain every error. Object size, lighting, background and viewing angle may also affect predictions. Further investigation would require reviewing individual failed detections.

Possible improvements include collecting more examples of mice and staplers, testing suitable augmentation techniques and examining false negatives across different image conditions.

## 6. Prediction System Integration

Farish's prediction program was integrated into the project as `src/predict.py` and tested using the trained detection model.

The interface supports predictions from individual images, image folders and a live webcam. It also provides confidence thresholds, optional CSV output and bounding-box smoothing for webcam use.

I first tested the system using an image from the held-out test dataset. The model identified a water bottle with 93.23% confidence, and the prediction was successfully exported to `results/prediction_test.csv`.

The webcam interface was then tested on a MacBook Air. The camera opened successfully, and the program displayed object labels, confidence scores and bounding boxes that followed the detected objects.

Both tests confirmed that the trained model could be loaded and used through the prediction interface without retraining.

These tests verify the basic image and webcam functions. They do not replace a wider assessment of recognition performance in different environments.

## 7. Limitations

The model performs object recognition and detection, but the implemented software does not include autonomous navigation, object grasping or physical desk organisation.

The classification accuracy and macro-F1 were calculated using the single-object subset of the test data. They should therefore not be presented as overall detection accuracy.

The test dataset also contains fewer examples of certain classes, particularly mice and staplers. Performance estimates for those objects are consequently based on relatively small samples.

An additional dataset check was carried out using SHA-256 hashes to identify identical image files across the training, validation and test sets. All 12,311 images were examined, and no exact duplicates were found between any two splits. However, this check does not identify visually similar images, resized copies or augmented versions of the same original image. These remain possible sources of data leakage and would require further investigation.

The webcam tests showed that the interface works, but systematic testing under different lighting conditions, distances, backgrounds and camera angles would be needed before using the model in a physical robotic system.

## 8. Reproducing the Evaluation

The evaluation was carried out using Python 3.9.6, Ultralytics 8.4.192 and PyTorch 2.8.0, together with OpenCV, NumPy, Scikit-learn and Matplotlib.

The original dataset must first be placed inside the `dataset/` directory, with the `train`, `valid` and `test` subfolders and their image and label files.

The trained YOLOv8n model must also be available at `models/best.pt`.

From the project root, run the dataset preparation script:

    python src/prepare_detection_labels.py

To reproduce the object-detection evaluation:

    yolo detect val model=models/best.pt data=dataset_clean/data.yaml split=test imgsz=640 batch=8 device=cpu plots=True

To calculate classification accuracy, macro-F1 and the confusion matrix:

    python src/evaluate.py

To test an image:

    python src/predict.py --model models/best.pt --source path/to/image.jpg

To open the webcam:

    python src/predict.py --model models/best.pt --source camera

The evaluation and preprocessing scripts are included in the repository. The original dataset and model weights must be obtained separately because they are excluded from this branch's Git tracking rules.

================================================================================================================================================================================================


# Dataset Card – Office Item Recognition

## 1. Dataset Overview

This dataset was prepared for the PDE3802 Artificial Intelligence in Robotics project at Middlesex University Mauritius. It is used to train and evaluate a YOLOv8n model that recognises common office objects.

The dataset contains 12,311 images, divided into training, validation and test sets. Images are labelled using YOLO annotations, with class IDs identifying the object categories.

The dataset supports the visual recognition component of a proposed autonomous office-organising robot. The implemented software focuses on object recognition rather than physical object manipulation.

## 2. Object Classes

The dataset contains eight office-item categories.

| Class ID | Object |
|---|---|
| 0 | Phone |
| 1 | Mouse |
| 2 | Keyboard |
| 3 | Mug |
| 4 | Bottle |
| 5 | Notebook |
| 6 | Pen |
| 7 | Stapler |

The class IDs follow the order in the dataset configuration. Farish's trained model uses the same class IDs, although two labels are named differently: `water_bottle` instead of `bottle`, and `Pen` instead of `pen`.

These differences do not affect the class mapping.

## 3. Dataset Distribution

The dataset is divided into three subsets.

| Split | Images | Annotated objects |
|---|---:|---:|
| Training | 10,242 | 15,268 |
| Validation | 1,339 | 1,936 |
| Testing | 730 | 1,052 |
| **Total** | **12,311** | **18,256** |

The training set was used for model training, the validation set for monitoring performance and the test set for the final evaluation.

The annotated-object counts refer to the cleaned bounding-box dataset produced during preprocessing.

## 4. Dataset Access and Organisation

The dataset was supplied by Melanie as a compressed archive.

Dataset download:

https://drive.google.com/file/d/1F8jOC3yX3VuVT5gIt0kXsKPX5YfeZYSG/view?usp=sharing

After extraction, the dataset should follow this directory structure:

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

The image files are not included in the evaluation branch because of their size.

The original image sources can be accessed below:
1. Phone
https://universe.roboflow.com/exam-detection-a9bsf/mobile-phone-detection-mtsje/browse?queryText=&pageSize=100&startingIndex=0&browseQuery=true 

2. computer mouse
https://universe.roboflow.com/kesiana-meco/computer-mouse/dataset/1

3. keyboard
https://universe.roboflow.com/bbyboi/keyboard-model-oz902/dataset/1

4. mug
https://universe.roboflow.com/z-jeans-pig/mug-yccpd/dataset/1

5. water bottle
https://universe.roboflow.com/yolotest-lafak/bottle-xlz1z/dataset/11

6. notebook
https://universe.roboflow.com/m-shakoor/notebook-kwmrd/dataset/1

7. pen
https://universe.roboflow.com/sown/pen-pfrzk/dataset/2

8. Stapler
https://universe.roboflow.com/irfan-zl4q8/stapler-80pah/dataset/4

## 5. Annotation Format

The YOLOv8 detection model uses bounding-box annotations. Each labelled object is represented by five values:

    class_id x_center y_center width height

The coordinates are normalised between 0 and 1 relative to the image dimensions.

During the initial evaluation, some annotations were found to contain segmentation polygons instead of the five-value detection format.

A total of 218 polygon annotations were identified.

To correct this, `src/prepare_detection_labels.py` was developed to convert polygon coordinates into bounding boxes using the minimum and maximum x and y values.

Annotations already in the correct detection format are preserved.

The converted files are written to `dataset_clean/`, leaving the original dataset unchanged.

## 6. Dataset Preparation

The following steps were used to prepare the dataset for evaluation:

1. Extract the dataset into the project's `dataset/` directory.
2. Check the training, validation and test image and label folders.
3. Confirm the class ID order.
4. Convert polygon annotations into detection bounding boxes.
5. Generate a clean YOLO dataset configuration.
6. Validate the resulting annotation format, class IDs and coordinate values.

The preparation script can be run from the project root:

    python src/prepare_detection_labels.py

It generates the `dataset_clean/` directory and a corresponding `data.yaml` file.

The original dataset configuration refers to `./val/images`, while the extracted validation folder is named `valid`. The cleaned configuration uses the correct path.

Melanie's dataset configuration was inspected separately without merging her pull request, to avoid replacing Farish's existing training configuration.

## 7. Class Distribution and Imbalance

The dataset is imbalanced, with some office objects represented much more frequently than others.

For example, the training annotations contain approximately 10,144 bottles, compared with 172 mice and 82 staplers.

This difference may affect model performance because classes with fewer training examples provide less variation for the model to learn from.

During evaluation, mouse and notebook detection showed relatively low recall compared with other classes.

However, the observed results cannot be attributed to class imbalance alone. Object size, background, lighting and viewing angle may also influence detection performance.

## 8. Evaluation Use

The complete cleaned test set contains 730 images with 1,052 annotated objects.

It was used to calculate the following object-detection metrics:

| Metric | Result |
|---|---:|
| Precision | 85.3% |
| Recall | 73.1% |
| mAP@0.5 | 79.3% |
| mAP@0.5:0.95 | 61.1% |

A separate evaluation was carried out on the 599 test images containing exactly one annotated object.

For this subset, the model's highest-confidence detection was compared with the annotated class. Images without a valid detection were counted as incorrect.

| Metric | Result |
|---|---:|
| Classification accuracy | 96.66% |
| Macro-F1 | 92.85% |

The classification results describe the single-object subset and should not be interpreted as overall detection accuracy.

The complete evaluation methodology and per-class results are documented in `docs/EVALUATION.md`.

## 9. Known Limitations

The dataset has several limitations that should be considered when interpreting the results.

The number of examples varies considerably between classes, particularly for mice and staplers.

Some annotations originally used segmentation polygons, requiring conversion into detection bounding boxes.

All 12,311 images were compared using SHA-256 hashes. No exact duplicate files were found between the training, validation and test sets. However, this does not rule out visually similar images, resized copies or augmented versions of the same original image.

The evaluation was performed using the supplied test split. Further testing with independently collected office images would provide a better indication of how well the model performs outside the original dataset.

The original image sources, annotation quality-control process and dataset licence also remain to be confirmed.

## 10. Intended Use

The dataset is used for educational work involving office-object recognition and computer vision.

It supports the development and evaluation of a recognition system for a proposed office-organising robot.

It has not been validated for safety-critical applications or autonomous physical interaction with objects.

Any further use or redistribution should take account of the original dataset's licensing and permissions once confirmed.

## 11. Group Contributions

**Melanie:** Prepared and supplied the dataset and its class configuration.

**Farish:** Used the dataset to train the YOLOv8n object-detection model.

**Alexandre:** Inspected the annotation format, developed the preprocessing script, validated the cleaned labels and evaluated the trained model.

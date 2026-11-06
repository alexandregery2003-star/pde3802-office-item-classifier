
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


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

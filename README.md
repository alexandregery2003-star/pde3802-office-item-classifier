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

- `src/` - Training, prediction and evaluation scripts
- `dataset/` - Training, validation and testing images
- `models/` - Saved classification models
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
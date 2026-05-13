# Intel Image Classification Project

This project implements an image classification pipeline to categorize natural scenes into six categories: buildings, forest, glacier, mountain, sea, and street.

## Table of Contents
1. [Project Overview](#project-overview)
2. [Dataset](#dataset)
3. [Model Architectures](#model-architectures)
    - [Custom CNN](#custom-cnn)
    - [Transfer Learning (MobileNetV2)](#transfer-learning-mobilenetv2)
4. [Data Augmentation](#data-augmentation)
5. [Results](#results)

## Project Overview
The goal is to build a robust classifier using deep learning. We started with a basic CNN and then leveraged Transfer Learning with a pre-trained MobileNetV2 model to improve performance and generalization.

## Dataset
The **Intel Image Classification** dataset was used, containing approximately 25,000 images. 
- **Categories**: Buildings, Forest, Glacier, Mountain, Sea, Street.
- **Image Size**: Resized to 60x60 pixels for processing.
- **Source**: Kaggle (puneet6060/intel-image-classification).

## Model Architectures

### Custom CNN
A Sequential model consisting of:
- 3 Convolutional layers (32, 64, 128 filters) with ReLU activation.
- Max Pooling layers for downsampling.
- Dense layers with 64 and 32 units.
- A Softmax output layer for 6-class classification.

### Transfer Learning (MobileNetV2)
- **Base Model**: MobileNetV2 pre-trained on ImageNet (excluding the top layer).
- **Strategy**: 
    1. Freeze base layers and train custom classification heads.
    2. Unfreeze all layers and fine-tune with a very low learning rate (1e-4).

## Data Augmentation
To prevent overfitting and improve model robustness, `ImageDataGenerator` was used with the following transformations:
- Rotation, Width/Height Shift, Shear, Zoom, and Horizontal Flip.

## Results
- **Base Transfer Learning Accuracy**: ~87.8% (on validation set).
- **Final Test Accuracy (Fine-tuned)**: 86.37%

Detailed training history plots for loss and accuracy are available in the notebook.

# Deep-Learning-Research-Project--Data-Science-Programming-USF-Tampa-2022
 Analyzing Domain Shift and Transferability in Deep Learning: A Case Study in Medical Image Analysis

Pneumonia Detection via InceptionV3 & Grad-CAM

This repository contains a PyTorch-based deep learning pipeline for the binary classification of Pneumonia from chest X-ray images, featuring Gradient-weighted Class Activation Mapping (Grad-CAM) for model interpretability.
🛠️ Requirements & Installation

To run this project locally, ensure you have Python 3.8+ installed. It is recommended to use a virtual environment or Google Colab.
1. Clone the repository

Bash:
git clone https://github.com/YOUR_USERNAME/Pneumonia-InceptionV3-GradCAM.git
cd Pneumonia-InceptionV3-GradCAM

2. Install Dependencies

Bash:
pip install torch torchvision torchaudio
pip install grad-cam matplotlib seaborn scikit-learn tqdm pillow

3. Data Setup
This project uses the Chest X-Ray Images (Pneumonia) dataset retrieved from Kaggle. 

   Place your kaggle.json in the root directory.

   The notebook handles the automated download and extraction of the dataset into the /content/kaggle/ directory.

 Execution Flow

   Data Loading: Scripts to download and partition the data into Training, Validation, and Test sets.

   Model Training: Implementation of a pre-trained InceptionV3 model, modified for binary classification with auxiliary logit support.

   Evaluation: Generation of a Confusion Matrix and ROC-AUC curve to assess diagnostic accuracy.

   Explainability: Execution of the Grad-CAM algorithm to visualize the lung regions used by the model for its predictions.

# Handwritten Digit Recognition

## CodeAlpha Machine Learning Internship

This project is completed as part of the **CodeAlpha Machine Learning Internship**.

## Project Overview

The **Handwritten Digit Recognition** project is a machine learning-based image classification system that predicts handwritten digits from **0 to 9**.

The project uses the built-in Scikit-learn digits dataset and trains multiple machine learning models to classify digit images. A Streamlit web application is developed to test built-in sample digits and upload custom handwritten digit images for prediction.

## Objective

The main objective of this project is to build a machine learning model that can recognize handwritten digits using image pixel data.

## Dataset

This project uses the built-in **Scikit-learn Digits Dataset**.

### Dataset Details

- Total samples: 1797
- Image size: 8x8 pixels
- Number of classes: 10
- Classes: Digits 0 to 9
- Feature values: Pixel intensity values

The dataset is loaded directly using:

```python
from sklearn.datasets import load_digits
```

So no external dataset download is required.

## Features

- Load built-in handwritten digit dataset
- Train multiple machine learning models
- Compare model performance
- Save the best model
- Predict built-in sample digits
- Upload custom digit images
- Detect and crop digit area
- Center and resize uploaded image to 8x8
- Show prediction confidence
- Display prediction probability chart

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Streamlit
- Joblib
- Pillow

## Machine Learning Models Used

The following models were trained and compared:

- Logistic Regression
- Random Forest Classifier
- Support Vector Machine

## Project Workflow

1. Load Scikit-learn digits dataset
2. Explore dataset shape and sample images
3. Split data into training and testing sets
4. Scale pixel features
5. Train multiple classification models
6. Evaluate models using accuracy, confusion matrix, and classification report
7. Select the best-performing model
8. Save trained model and scaler
9. Build Streamlit web application
10. Add built-in sample digit prediction mode
11. Add custom image upload prediction mode
12. Display prediction confidence and probability chart

## Project Structure

```text
CodeAlpha_Handwritten_Digit_Recognition/
│
├── screenshots/
│   ├── app_home.png
│   ├── sample_prediction.png
│   ├── upload_prediction.png
│   └── preprocessing_result.png
│
├── app.py
├── train_model.py
├── digit_recognition_model.pkl
├── digit_scaler.pkl
├── model_comparison_results.csv
├── sample_digits.png
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
```

## How to Run the Project

### 1. Clone the Repository

```bash
git clone your-repository-link
```

### 2. Navigate to the Project Folder

```bash
cd CodeAlpha_Handwritten_Digit_Recognition
```

### 3. Create Virtual Environment

```bash
python -m venv venv
```

### 4. Activate Virtual Environment

For Windows PowerShell:

```bash
venv\Scripts\Activate
```

If activation is blocked, run:

```bash
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Then activate again:

```bash
venv\Scripts\Activate
```

### 5. Install Requirements

```bash
pip install -r requirements.txt
```

### 6. Train the Model

```bash
python train_model.py
```

### 7. Run the Streamlit App

```bash
python -m streamlit run app.py
```

## Screenshots

## Screenshots

### App Home Page

The home page provides two prediction modes: built-in sample digit testing and custom image upload.

![App Home](screenshots/app_home.png)

### Built-in Sample Prediction

This mode allows users to test the trained model using digit samples from the Scikit-learn digits dataset.

![Sample Prediction](screenshots/sample_prediction.png)

### Image Preprocessing Result

The uploaded image is automatically detected, cropped, centered, resized to 8x8 pixels, and prepared for model prediction.

![Preprocessing Result](screenshots/preprocessing_result.png)

### Final Uploaded Prediction Result

After preprocessing, the model predicts the uploaded handwritten digit and displays the prediction confidence.

![Upload Prediction](screenshots/upload_prediction.png)

## Important Note

This project uses the Scikit-learn digits dataset, where images are small **8x8 pixel** digit images.

Built-in sample digit prediction works best because the samples match the training dataset style.

Uploaded real-world images may have lower accuracy due to lighting, shadows, background noise, handwriting differences, and image resizing.

## Author

**Sajeeb Khan**


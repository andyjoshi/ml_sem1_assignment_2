# ML Assignment 2 - Classification Model Deployment

## Problem Statement

This project compares multiple supervised machine learning classification models on a public classification dataset and exposes the results through an interactive Streamlit web application. The app allows a user to upload test data, select a trained model, view evaluation metrics, inspect the confusion matrix/classification report, and download predictions.

## Dataset Description

Dataset: Kaggle Heart Disease Dataset

Source: Kaggle `johnsmith88/heart-disease-dataset`

The dataset contains clinical and demographic attributes such as age, sex, chest pain type, resting blood pressure, cholesterol, fasting blood sugar, resting ECG result, maximum heart rate, exercise-induced angina, ST depression, slope, major vessels, thalassemia result, and a target label. The classification target is whether a patient has heart disease.

- Instances: 1,025
- Features: 13 numeric features
- Target classes: 2
- Target encoding: `0 = no disease`, `1 = heart disease`
- Test split used in this project: 20% stratified split

This satisfies the assignment minimum of at least 500 instances and at least 12 features.

## GitHub Repository Link

Replace this with your GitHub repository link after upload:

https://github.com/andyjoshi/ml_assigment2](https://github.com/andyjoshi/ml_sem1_assignment_2

## Live Streamlit App Link

Replace this with your Streamlit Community Cloud link after deployment:

https://juaesawcvxhnuyvba2warb.streamlit.app/


## Models Used

The assignment text mentions 6 ML models but explicitly lists 5. This project implements the 5 named given models and adds Support Vector Machine as a sixth classifier.

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8098 | 0.9298 | 0.7619 | 0.9143 | 0.8312 | 0.6309 |
| Decision Tree | 0.8927 | 0.9524 | 0.8879 | 0.9048 | 0.8962 | 0.7853 |
| K-Nearest Neighbor | 0.8439 | 0.9453 | 0.8230 | 0.8857 | 0.8532 | 0.6891 |
| Naive Bayes | 0.8293 | 0.9043 | 0.8070 | 0.8762 | 0.8402 | 0.6602 |
| Random Forest | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Support Vector Machine | 0.9512 | 0.9810 | 0.9358 | 0.9714 | 0.9533 | 0.9030 |

## Model Performance Observations

| ML Model Name | Observation about model performance |
|---|---|
| Logistic Regression | Provides a useful linear baseline, but it misses some nonlinear relationships in the clinical attributes. |
| Decision Tree | Performs better than the linear baseline and is easy to interpret, but it can be sensitive to the split. |
| K-Nearest Neighbor | Performs reasonably well after scaling because similar patient records often have similar labels. |
| Naive Bayes | Fast and simple, but its feature independence assumption limits performance on this dataset. |
| Random Forest | Best performer on this split because the ensemble captures nonlinear feature interactions very well. |
| Support Vector Machine | Strong second-best model after scaling, especially with an RBF kernel. |
| Overall Winner | Random Forest is the overall winner because it achieves the highest accuracy, AUC, precision, recall, F1, and MCC on the test split. |

## Project Structure

```text
ml_assignment_2/
|-- app.py
|-- classification_helpers.py
|-- train_models.py
|-- requirements.txt
|-- README.md
|-- test_data.csv
|-- data/
|   |-- heart_disease.csv
|-- model/
|   |-- *.joblib
|   |-- metrics.json
|   |-- feature_schema.json
```

## How to Run Locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Train models and generate files:

```bash
python train_models.py
```

Run the Streamlit app:

```bash
streamlit run app.py
```

## Deployment Steps

1. Push this folder to GitHub.
2. Open Streamlit Community Cloud.
3. Create a new app from the repository.
4. Select `app.py` as the entry point.
5. Deploy and copy the live app URL into this README and the submitted PDF.

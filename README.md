# Student Performance Prediction

A machine learning project that predicts whether secondary education students will pass or fail based on academic and behavioral features, using the Student Performance Dataset from the UCI Machine Learning Repository.

---

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Methodology](#methodology)
- [Model Performance compared](#model-performance-compared)
- [Output Files](#output-files)
- [Technical Details](#technical-details)
- [References](#references)

---

## Overview

This project implements a **binary classification** approach to predict student academic outcomes (Pass/Fail). The target variable is derived from the final grade (G3), with a threshold of 10 (≥10 = Pass, <10 = Fail). In our pursuit to find the best functioning model while remaining highly generalizable to new unseen data, the project features two standalone implementations you can test:
1. **Logistic Regression** 
2. **Random Forest Classifier**

The unified pipeline across both includes:
- Data loading and merging of Math and Portuguese course datasets
- Proper handling of **same-student leakage** via group-based train/test split
- Label encoding and standardization
- Applying balanced class weights to conquer imbalanced targets
- Hyperparameter tuning to avoid model overfitting
- Comprehensive evaluation metrics and heatmap visualizations

---

## Dataset

**Source:** [UCI Machine Learning Repository - Student Performance Data Set](https://archive.ics.uci.edu/ml/datasets/Student+Performance)

| File | Description | Rows |
|------|-------------|------|
| `student-mat.csv` | Mathematics course records | 395 |
| `student-por.csv` | Portuguese language course records | 649 |
| **Combined** | Both subjects concatenated | 1,044 |
| **Merged** | Students in both datasets (inner join) | 382 |

**Important:** 382 students appear in both datasets (same demographics, different grades per subject). The train/test split uses **GroupShuffleSplit** to ensure no student trivially appears in both training and testing sets, avoiding harmful data leakage.

### Features Used

| Feature | Type | Description |
|---------|------|-------------|
| studytime | Numeric | Weekly study time (1–4) |
| failures | Numeric | Past class failures (0–4) |
| absences | Numeric | Number of school absences (0–93) |
| G1 | Numeric | First period grade (0–20) |
| G2 | Numeric | Second period grade (0–20) |
| internet | Binary | Internet access at home (yes/no) |
| famsup | Binary | Family educational support (yes/no) |
| schoolsup | Binary | School educational support (yes/no) |
| higher | Binary | Wants higher education (yes/no) |

### Target Variable
- **Result:** Pass (1) if G3 ≥ 10, Fail (0) if G3 < 10
- **Class balance:** ~78% Pass, ~22% Fail (imbalanced)

---

## Project Structure

```
Student performance prediction/
├── data/
│   ├── student-mat.csv               # Mathematics course data
│   └── student-por.csv               # Portuguese course data
├── docs/
│   ├── student.txt                   # Attribute documentation
│   └── student-merge.R               # R script for merge reference
├── output/
│   ├── student-merged.csv            # Merged dataset (382 rows)
│   ├── predictions.csv & rf_...      # Test set predictions for models
│   ├── method1_results.txt & rf_...  # Evaluation metrics
│   └── confusion_matrix.png & rf_... # Visualized Confusion Matrices
├── reports/
│   ├── Student_Performance_Prediction_Report.docx 
│   └── AI_Student_Performance_Prediction.pptx 
├── run_logistic_regression.py        # Independent Logistic Regression Script
├── run_random_forest.py              # Independent Random Forest Script
├── generate_report.py                # Utilities for generating word reports
├── requirements.txt
└── README.md
```

---

## Installation

### Prerequisites
- Python 3.8+
- pip

### Setup

```bash
# Clone or download the project
cd "Student performance prediction"

# Create virtual environment (recommended)
python -m venv venv
venv\Scripts\activate   # Windows
# source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

### Dependencies
```
pandas>=2.0.0
numpy>=1.24.0
matplotlib>=3.7.0
scikit-learn>=1.3.0
python-docx>=1.0.0
```

---

## Usage

You can test and access the models entirely separately without any hassle.

### 1. Test the Logistic Regression Model
```bash
python run_logistic_regression.py
```
Will train the dataset on a standard Logistic Regression implementation, logging metrics to `output/method1_results.txt` and building charts like `confusion_matrix.png`.

### 2. Test the Random Forest Model
```bash
python run_random_forest.py
```
Will train the dataset on a generalized Random Forest Classifier structure, separated from method 1. Logs metrics independently to `output/rf_results.txt` and visualization matrices like `rf_confusion_matrix.png`.

---

## Methodology

### 1. Preprocessing and Leakage Prevention
- **GroupShuffleSplit**: 382 students have both Math and Portuguese records. A random row-based split could place the same student's Math row in train and Portuguese row in test, causing data leakage. Group-based splitting ensures each student is entirely in train or entirely in test.
- **Fitting on Train**: To mimic real-world interactions where the model does not know future data distributions, scaling (StandardScaler) and label encoders correspond directly to data strictly fitted on the `train` set.

### 2. Hyperparameter Regularization
To resolve extreme 99%+ overfitting typical in untouched decision tree structures, the Random Forest model incorporates heavily restricted hyperparameter arguments, ensuring generalized applicability to unseen testing groups:
- `max_depth = 5`
- `min_samples_split = 10`
- `min_samples_leaf = 5`

---

## Model Performance Compared

Below is the comparison of our implementations evaluated on the locked-out testing pool.

| Model | Training Accuracy | Testing Accuracy | Total Gap (Overfit level) |
|-------|-------------------|------------------|---------------------------|
| Logistic Regression | 90.05% | 86.67% | ~3.3% gap |
| Random Forest | 91.85% | 88.57% | ~3.2% gap |

**Winner: Random Forest Classifier**
With an `88.57%` accuracy on perfectly unseen data, Random Forest establishes a more impressive generalization while maintaining a fundamentally similar variance gap, reassuring us that overfitting has been handled. The random forest correctly identifies almost `88%` of failing students, critical for early educational intervention. 

---

## Output Files

Depending on which method you execute, standard and `rf_` prefixed versions of the following will compile into the `/output` folder:
- **`student-merged.csv`**: A fresh 382 student union merging both mathematics and portuguese grades.
- **`predictions.csv`**: Comparing `y_actual` and `y_pred` outcomes for individual model evaluation.
- **`results.txt`**: Complete textual breakdown featuring precision, recall, f-1, and standard precision.
- **`confusion_matrix.png`**: Heatmap visual representation graphing true predictions correctly vs actual values.
- **`feature_importance.png`**: Displays which features the model leaned on heaviest to determine the classification outcomes in horizontal bar format.

---

## References

- P. Cortez and A. Silva. *Using Data Mining to Predict Secondary School Student Performance*. In A. Brito and J. Teixeira (Eds.), *Proceedings of 5th FUture BUsiness TEChnology Conference (FUBUTEC 2008)*, pp. 5-12, Porto, Portugal, April, 2008, EUROSIS, ISBN 978-9077381-39-7.
- [UCI Dataset Link](https://archive.ics.uci.edu/ml/datasets/Student+Performance)

---

## License

This project is for educational purposes. Dataset usage follows UCI attribution guidelines.

"""
Generate comprehensive Word document report for the Student Performance Prediction project.
Run: python generate_report.py
Output: Student_Performance_Prediction_Report.docx
"""

from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.style import WD_STYLE_TYPE
import os

def add_heading_custom(doc, text, level=1):
    """Add heading with consistent formatting."""
    return doc.add_heading(text, level=level)

def add_para(doc, text, bold=False):
    """Add paragraph with optional bold."""
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = bold
    return p

def create_report():
    doc = Document()
    
    # ========== TITLE PAGE ==========
    title = doc.add_heading("Student Performance Prediction Using Machine Learning", 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    
    doc.add_paragraph()
    subtitle = doc.add_paragraph("A Binary Classification Approach Using Logistic Regression")
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    
    doc.add_paragraph()
    doc.add_paragraph("Based on the UCI Student Performance Dataset")
    doc.add_paragraph()
    
    # ========== 1. INTRODUCTION ==========
    add_heading_custom(doc, "1. Introduction", level=1)
    doc.add_paragraph(
        "Predicting student academic performance is a critical task in educational data mining. "
        "Early identification of students at risk of failing can enable targeted interventions and "
        "improve educational outcomes. This project develops a machine learning solution to predict "
        "whether secondary education students will pass or fail based on their academic records "
        "and behavioral factors."
    )
    doc.add_paragraph(
        "The project uses the Student Performance Dataset from the UCI Machine Learning Repository, "
        "which contains demographic, academic, and lifestyle attributes of students in two Portuguese "
        "schools. The target variable is binary: Pass (final grade G3 ≥ 10) or Fail (G3 < 10)."
    )
    
    # ========== 2. OBJECTIVES ==========
    add_heading_custom(doc, "2. Objectives", level=1)
    objectives = [
        "Build a binary classification model to predict student pass/fail outcome.",
        "Identify the most influential features for academic success.",
        "Ensure methodological rigor (no data leakage, proper train/test separation).",
        "Evaluate model performance using standard classification metrics.",
    ]
    for obj in objectives:
        doc.add_paragraph(obj, style='List Bullet')
    
    # ========== 3. DATASET ==========
    add_heading_custom(doc, "3. Dataset", level=1)
    
    add_heading_custom(doc, "3.1 Source and Description", level=2)
    doc.add_paragraph(
        "The dataset was collected from two Portuguese secondary schools and includes student records "
        "for two course subjects: Mathematics (student-mat.csv) and Portuguese language (student-por.csv). "
        "A total of 395 students are recorded in Mathematics and 649 in Portuguese. Notably, 382 students "
        "appear in both datasets—these are the same students taking both courses, with different grades "
        "per subject."
    )
    
    add_heading_custom(doc, "3.2 Dataset Statistics", level=2)
    table1 = doc.add_table(rows=5, cols=3)
    table1.style = 'Table Grid'
    hdr = table1.rows[0].cells
    hdr[0].text = "Dataset"
    hdr[1].text = "Description"
    hdr[2].text = "Rows"
    table1.rows[1].cells[0].text = "student-mat.csv"
    table1.rows[1].cells[1].text = "Mathematics course"
    table1.rows[1].cells[2].text = "395"
    table1.rows[2].cells[0].text = "student-por.csv"
    table1.rows[2].cells[1].text = "Portuguese course"
    table1.rows[2].cells[2].text = "649"
    table1.rows[3].cells[0].text = "Combined"
    table1.rows[3].cells[1].text = "Concatenated (for modeling)"
    table1.rows[3].cells[2].text = "1,044"
    table1.rows[4].cells[0].text = "Merged"
    table1.rows[4].cells[1].text = "Students in both (inner join)"
    table1.rows[4].cells[2].text = "382"
    
    add_heading_custom(doc, "3.3 Features Used", level=2)
    doc.add_paragraph(
        "Nine academic and behavioral features were selected for the model, excluding demographic "
        "attributes to focus on actionable factors:"
    )
    features = [
        ("studytime", "Weekly study time (1–4 scale)"),
        ("failures", "Number of past class failures (0–4)"),
        ("absences", "Number of school absences (0–93)"),
        ("G1", "First period grade (0–20)"),
        ("G2", "Second period grade (0–20)"),
        ("internet", "Internet access at home (yes/no)"),
        ("famsup", "Family educational support (yes/no)"),
        ("schoolsup", "Extra school support (yes/no)"),
        ("higher", "Wants higher education (yes/no)"),
    ]
    for feat, desc in features:
        doc.add_paragraph(f"{feat}: {desc}", style='List Bullet')
    
    add_heading_custom(doc, "3.4 Target Variable", level=2)
    doc.add_paragraph(
        "The target variable (result) is derived from the final grade G3: Pass (1) if G3 ≥ 10, Fail (0) if G3 < 10. "
        "The dataset is imbalanced with approximately 78% Pass and 22% Fail. Class weights were used "
        "during training to address this imbalance."
    )
    
    # ========== 4. METHODOLOGY ==========
    add_heading_custom(doc, "4. Methodology", level=1)
    
    add_heading_custom(doc, "4.1 Data Preparation", level=2)
    doc.add_paragraph(
        "The raw CSV files were loaded with semicolon separators. A merged dataset was created by inner-joining "
        "the Math and Portuguese datasets on 13 identifier columns (school, sex, age, address, famsize, Pstatus, "
        "Medu, Fedu, Mjob, Fjob, reason, nursery, internet) to identify the 382 students enrolled in both courses. "
        "For modeling, both datasets were concatenated to form 1,044 rows. A composite student_id was created "
        "to enable group-based splitting and prevent data leakage."
    )
    
    add_heading_custom(doc, "4.2 Preprocessing Pipeline", level=2)
    doc.add_paragraph(
        "The preprocessing pipeline follows best practices to avoid data leakage:"
    )
    steps = [
        "Train-test split was performed first using GroupShuffleSplit (80% train, 20% test) to ensure no student appears in both sets.",
        "Label encoding was applied to categorical columns (internet, famsup, schoolsup, higher)—encoders were fitted on the training set only.",
        "StandardScaler was used for feature normalization—fitted on the training set only, then applied to both train and test.",
    ]
    for step in steps:
        doc.add_paragraph(step, style='List Number')
    
    add_heading_custom(doc, "4.3 Handling Same-Student Leakage", level=2)
    doc.add_paragraph(
        "A critical methodological concern was that 382 students have records in both datasets. A naive "
        "random split could place a student's Math record in the training set and their Portuguese record "
        "in the test set, causing correlated leakage. To prevent this, GroupShuffleSplit was used with "
        "student_id as the grouping variable. All records belonging to the same student are assigned "
        "entirely to either the training or test set."
    )
    
    add_heading_custom(doc, "4.4 Model", level=2)
    doc.add_paragraph(
        "Logistic Regression was chosen for its interpretability and suitability for binary classification. "
        "The model was configured with class_weight='balanced' to handle the imbalanced class distribution, "
        "and random_state=42 for reproducibility."
    )
    
    # ========== 5. RESULTS ==========
    add_heading_custom(doc, "5. Results", level=1)
    
    add_heading_custom(doc, "5.1 Evaluation Metrics", level=2)
    table2 = doc.add_table(rows=5, cols=2)
    table2.style = 'Table Grid'
    t2h = table2.rows[0].cells
    t2h[0].text = "Metric"
    t2h[1].text = "Value"
    table2.rows[1].cells[0].text = "Accuracy"
    table2.rows[1].cells[1].text = "0.8667"
    table2.rows[2].cells[0].text = "Precision"
    table2.rows[2].cells[1].text = "0.9722"
    table2.rows[3].cells[0].text = "Recall"
    table2.rows[3].cells[1].text = "0.8537"
    table2.rows[4].cells[0].text = "F1 Score"
    table2.rows[4].cells[1].text = "0.9091"
    
    add_heading_custom(doc, "5.2 Classification Report", level=2)
    table3 = doc.add_table(rows=4, cols=5)
    table3.style = 'Table Grid'
    t3h = table3.rows[0].cells
    t3h[0].text = "Class"; t3h[1].text = "Precision"; t3h[2].text = "Recall"; t3h[3].text = "F1-Score"; t3h[4].text = "Support"
    table3.rows[1].cells[0].text = "Fail"; table3.rows[1].cells[1].text = "0.64"; table3.rows[1].cells[2].text = "0.91"; table3.rows[1].cells[3].text = "0.75"; table3.rows[1].cells[4].text = "46"
    table3.rows[2].cells[0].text = "Pass"; table3.rows[2].cells[1].text = "0.97"; table3.rows[2].cells[2].text = "0.85"; table3.rows[2].cells[3].text = "0.91"; table3.rows[2].cells[4].text = "164"
    table3.rows[3].cells[0].text = "Accuracy"; table3.rows[3].cells[1].text = ""; table3.rows[3].cells[2].text = ""; table3.rows[3].cells[3].text = "0.87"; table3.rows[3].cells[4].text = "210"
    
    add_heading_custom(doc, "5.3 Feature Importance", level=2)
    doc.add_paragraph(
        "The logistic regression coefficients (sorted by absolute value) indicate the following feature importance:"
    )
    importance = [
        ("G2", "+4.33", "Second period grade—strongest positive predictor"),
        ("G1", "+1.37", "First period grade—second strongest predictor"),
        ("studytime", "-0.20", "Moderate negative (confounded with G1/G2)"),
        ("internet", "-0.09", "Slight negative influence"),
        ("higher", "+0.08", "Slight positive—aspiration for higher education"),
        ("schoolsup", "+0.08", "Slight positive—school support"),
        ("absences", "-0.08", "Slight negative—more absences, lower pass probability"),
        ("famsup", "+0.02", "Minimal—family support"),
        ("failures", "+0.01", "Minimal influence"),
    ]
    for feat, coef, interp in importance:
        doc.add_paragraph(f"{feat} ({coef}): {interp}", style='List Bullet')
    
    doc.add_paragraph()
    doc.add_paragraph(
        "G1 and G2 (first and second period grades) dominate the model, which is expected as they are "
        "direct academic indicators. The negative coefficient for studytime may reflect confounding: "
        "students who struggle may study more, and after controlling for G1 and G2, the residual "
        "effect of studytime can appear negative."
    )
    
    # Add images if they exist
    if os.path.exists("output/confusion_matrix.png"):
        add_heading_custom(doc, "5.4 Confusion Matrix", level=2)
        doc.add_picture("output/confusion_matrix.png", width=Inches(4.5))
        doc.add_paragraph()
    
    if os.path.exists("output/feature_importance.png"):
        add_heading_custom(doc, "5.5 Feature Coefficients Visualization", level=2)
        doc.add_picture("output/feature_importance.png", width=Inches(5.5))
        doc.add_paragraph()
    
    # ========== 6. CONCLUSIONS ==========
    add_heading_custom(doc, "6. Conclusions", level=1)
    doc.add_paragraph(
        "The Logistic Regression model achieves 86.67% accuracy on the held-out test set, with strong "
        "precision (97.22%) for the Pass class and high recall (90.91%) for the Fail class. The latter "
        "is particularly important for early intervention: the model correctly identifies 91% of failing "
        "students."
    )
    doc.add_paragraph(
        "Key methodological strengths include the use of group-based splitting to prevent same-student "
        "leakage, fitting preprocessing steps (encoding and scaling) on the training set only, and "
        "addressing class imbalance with balanced class weights."
    )
    doc.add_paragraph(
        "Future improvements could include cross-validation for more robust performance estimates, "
        "ROC-AUC analysis, experimentation with other classifiers (e.g., Random Forest, XGBoost), "
        "and feature engineering to capture interaction effects."
    )
    
    # ========== 7. REFERENCES ==========
    add_heading_custom(doc, "7. References", level=1)
    doc.add_paragraph(
        "Cortez, P. and Silva, A. (2008). Using Data Mining to Predict Secondary School Student Performance. "
        "In A. Brito and J. Teixeira (Eds.), Proceedings of 5th FUture BUsiness TEChnology Conference "
        "(FUBUTEC 2008), pp. 5-12, Porto, Portugal, April 2008, EUROSIS, ISBN 978-9077381-39-7."
    )
    doc.add_paragraph(
        "UCI Machine Learning Repository. Student Performance Data Set. "
        "https://archive.ics.uci.edu/ml/datasets/Student+Performance"
    )
    
    # Save
    output_path = "reports/Student_Performance_Prediction_Report.docx"
    doc.save(output_path)
    print(f"Report saved: {output_path}")

if __name__ == "__main__":
    create_report()

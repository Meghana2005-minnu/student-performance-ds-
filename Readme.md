# 🎓 Student Performance Prediction System

## 📌 Overview
This project is a Machine Learning-based system designed to predict student academic performance (Pass/Fail) using various academic and behavioral features. It helps educational institutions identify weak students early and take preventive actions to improve results.

---

## 🎯 Objective
- Predict student performance (Pass/Fail)
- Identify at-risk students early
- Improve academic decision-making using data-driven insights

---

## 📊 Dataset
The dataset contains the following features:
- Study Hours
- Attendance
- Previous Marks
- Assignments
- Internal Marks
- Final Result (Target: Pass/Fail)

A synthetic dataset of 500+ records is generated for training.

---

## 🛠️ Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib

---

## 🤖 Machine Learning Models Used
- Logistic Regression
- Decision Tree Classifier
- Naive Bayes
- Support Vector Machine (SVM)

The best-performing model is selected based on accuracy.

---

## ⚙️ Workflow
1. Data Collection
2. Data Preprocessing
3. Exploratory Data Analysis (EDA)
4. Feature Selection
5. Model Training
6. Model Evaluation
7. Prediction
8. Model Saving

---

## 📈 Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

---

## 🚀 How to Run the Project

```bash
# Install dependencies
pip install -r requirements.txt

# Run dataset generation 
python datagenerator.py

# Run model training
python main.py
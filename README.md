
# Mining the Opinions of Software Engineering

## 📌 Overview
This project focuses on analyzing and modeling software engineering data to automatically predict bug priority levels using a hybrid Natural Language Processing (NLP) approach. The goal is to assist development teams in prioritizing issues efficiently by leveraging both traditional and deep learning techniques.

---

## 🎯 Problem Statement
Bug reports in large-scale software systems are often unstructured and highly imbalanced across priority levels. Manually assigning priorities is time-consuming and inconsistent.

This project aims to:
- Automatically classify bug reports into priority levels
- Handle severe class imbalance
- Improve prediction using hybrid feature representations

---

## 🧠 Approach

### 🔹 Data Processing
- Cleaned and preprocessed textual bug reports
- Converted text into numerical features using:
  - TF-IDF (sparse representation)
  - Transformer embeddings (semantic representation)

### 🔹 Feature Engineering
- Applied **Truncated SVD** to reduce TF-IDF dimensionality
- Combined:
  - TF-IDF + SVD features
  - Sentence Transformer embeddings (MiniLM)

### 🔹 Model Training
- Trained multiple models:
  - Classical ML: Logistic Regression, SVM, Random Forest
  - Gradient Boosting: LightGBM, XGBoost
  - Deep Learning models

- Final model:
  - **LightGBM with class imbalance handling**

### 🔹 Handling Imbalance
- Applied inverse class-prior weighting
- Focused on improving minority class performance

---

## 📊 Results

- Accuracy: **67%**
- Weighted F1 Score: **0.57**
- F1 Score (Major Class): **0.80**

> The model performs strongly on dominant classes while maintaining reasonable balance across minority classes.

---

## 🛠️ Tech Stack

- Python
- scikit-learn
- LightGBM
- SentenceTransformers (HuggingFace)
- pandas, NumPy, Matplotlib

---

## ⚙️ Pipeline

1. Data Collection & Preprocessing  
2. Feature Extraction (TF-IDF + Embeddings)  
3. Dimensionality Reduction (SVD)  
4. Model Training & Evaluation  
5. Inference Pipeline  

---

## 🚀 Key Highlights

- Hybrid feature engineering (sparse + semantic)
- Benchmarking multiple ML and DL models
- Real-world imbalanced dataset (124K+ samples)
- Production-ready inference pipeline

---

## 📁 Project Structure

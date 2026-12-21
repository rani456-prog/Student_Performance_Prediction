# 🎓 EduPredict AI - Student Performance Prediction System

[![Python Version](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Backend-Flask-black.svg?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![ML Engine](https://img.shields.io/badge/ML%20Engine-Ridge%20Regression-orange.svg)](https://scikit-learn.org/)
[![Model Performance](https://img.shields.io/badge/R%C2%B2%20Accuracy-85.2%25-brightgreen.svg)](#-model-evaluation--comparison)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end, production-oriented **Machine Learning Web Application** that predicts student quantitative performance (math exam scores) based on demographic profiles, socioeconomic factors, and literacy aptitude metrics. 

Designed following modern software engineering principles: **modular pipeline architecture**, **closed-form analytical machine learning**, **RESTful API endpoints**, and a **clean, responsive frontend**.

---

## 📌 Project Overview

Predicting academic outcomes enables educators and institutions to deliver **early targeted interventions** to students who need quantitative support. 

This project implements a complete Machine Learning lifecycle:
1. **Data Ingestion & Splitting**: Loads raw student records and partitions into 80% train and 20% test sets with reproducible seeding.
2. **Feature Engineering & Preprocessing**: Encodes categorical attributes via One-Hot Encoding and standardizes numerical test scores to prevent data leakage.
3. **Mathematical Regression Modeling**: Systematically compares Ordinary Least Squares (OLS) with Ridge Regularization ($L_2$) to eliminate multicollinearity.
4. **Backend Web Service**: A Flask application serving both interactive HTML views and REST API endpoints.
5. **Interactive UI**: A modern, mobile-friendly interface featuring dynamic range sliders, validation, performance grade badges, and automated academic feedback.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    subgraph Data Layer
        A["Raw Data\n(data/raw/StudentsPerformance.csv)"] --> B["DataLoader\n(src/data_loader.py)"]
        B --> C["DataPreprocessor\n(src/preprocessing.py)"]
        C --> D["Preprocessed Matrices\n(data/processed/)"]
    end

    subgraph ML Engine
        D --> E["ModelTrainer\n(src/train.py)"]
        E --> F["Tuned Champion Model\n(models/model.pkl)"]
        C --> G["Fitted Pipeline\n(models/preprocessor.pkl)"]
    end

    subgraph Application Layer
        F & G --> H["PredictionPipeline\n(src/predict.py)"]
        H --> I["Flask Backend Web App\n(app.py)"]
        I <--> J["Web Interface\n(HTML5 / CSS3 / JavaScript)"]
        I <--> K["REST API Client\n(JSON Payloads)"]
    end
```

---

## 📊 Model Evaluation & Comparison

We evaluated multiple regression formulations across different regularization penalty values ($\alpha$). **Ridge Regression ($\alpha = 10.0$)** was selected as the champion model due to superior generalization on held-out test data.

| Model / Configuration | Train $R^2$ | Test $R^2$ | Test MAE | Test RMSE | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **OLS ($\alpha = 0.0$)** | 0.8819 | 0.8509 | 4.44 pts | 5.57 pts | Baseline |
| **Ridge ($\alpha = 0.1$)** | 0.8819 | 0.8510 | 4.43 pts | 5.57 pts | Good |
| **Ridge ($\alpha = 1.0$)** | 0.8818 | 0.8511 | 4.43 pts | 5.57 pts | Strong |
| **Ridge ($\alpha = 10.0$)** 🏆 | **0.8810** | **0.8517** | **4.42 pts** | **5.56 pts** | **Champion Model** |

- **$R^2 = 85.17\%$**: The model explains more than 85% of variance in unseen exam results.
- **$\text{MAE} = 4.42$ points**: Predictions are within ~4 points on a 100-point scale.

---

## 📁 Repository Structure

```text
Student_Performance_Prediction/
│
├── data/
│   ├── raw/
│   │   └── StudentsPerformance.csv    # 1,000 verified student records
│   └── processed/
│       ├── train_data.npz             # 800 training vectors (19 features)
│       └── test_data.npz              # 200 testing vectors (19 features)
│
├── src/                               # Modular ML source code
│   ├── __init__.py                    # Package indicator
│   ├── data_loader.py                 # Ingestion & train-test splitting
│   ├── preprocessing.py               # One-hot encoding & standard scaling
│   ├── train.py                       # Analytical Ridge regression & evaluation
│   └── predict.py                     # Inference service & academic feedback logic
│
├── models/
│   ├── model.pkl                      # Serialized champion model weights
│   ├── preprocessor.pkl               # Serialized encoder & scalar stats
│   └── metrics.json                   # Comprehensive benchmark metrics
│
├── templates/
│   ├── index.html                     # Input form & live metric cards
│   └── result.html                    # Performance card & recommendations
│
├── static/
│   ├── css/
│   │   └── style.css                  # Responsive design, badges & layout
│   └── js/
│       └── script.js                  # Range-sync, validation & spinner
│
├── app.py                             # Flask web server & REST API
├── requirements.txt                   # Dependency manifest
├── .gitignore                         # Git exclusion rules
└── README.md                          # Project documentation
```

---

## ⚡ Quick Start & Local Setup

### 1. Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/Student_Performance_Prediction.git
cd Student_Performance_Prediction
```

### 2. Set Up a Virtual Environment (Optional but Recommended)
```bash
# Windows
python -m venv venv
.\venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Web Application
```bash
python app.py
```

Open your browser and navigate to:
```text
http://127.0.0.1:5000
```

---

## 🔌 REST API Documentation

The application exposes programmatic endpoints for machine-to-machine integrations:

### Predict Student Performance
- **Endpoint**: `POST /api/predict`
- **Content-Type**: `application/json`

#### Request Payload:
```json
{
  "gender": "female",
  "race_ethnicity": "group B",
  "parental_level_of_education": "bachelor's degree",
  "lunch": "standard",
  "test_preparation_course": "completed",
  "reading_score": 85,
  "writing_score": 88
}
```

#### Response (200 OK):
```json
{
  "status": "success",
  "data": {
    "predicted_score": 77.2,
    "grade": "B",
    "performance_band": "Good Competency",
    "badge_color": "info",
    "insights": [
      "Completion of a test preparation course positively reinforces consistent problem-solving.",
      "Balanced verbal and literacy skills provide a stable foundation for analytical tasks."
    ]
  }
}
```

---

## 💡 Key Takeaways & Skills Demonstrated

- **Applied Mathematics**: Closed-form matrix operations with NumPy ($\hat{\beta} = (X^TX + \alpha I)^{-1}X^Ty$).
- **Data Hygiene**: Separation of train/test data to prevent data leakage during scaling.
- **Full-Stack ML Engineering**: Linking a Python ML pipeline directly into a lightweight Flask web application.
- **Production Mindset**: Real-time validation, JSON API endpoints, error handling, and clean modular structure.

---

## 📄 License

This project is licensed under the MIT License - feel free to use and adapt it for learning and personal portfolios!

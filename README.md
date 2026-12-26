# 🐞 BugSense AI – Intelligent Software Bug Severity Prediction

### AI-Powered Software Defect Classification Using NLP and Machine Learning

BugSense AI is an intelligent software defect classification platform that analyzes software bug reports and predicts their severity using Natural Language Processing (NLP) and Machine Learning.

The platform helps developers and software testing teams understand defect descriptions, classify issues into severity categories, and explore machine learning model performance through an interactive Streamlit dashboard.

---

## 🚀 Project Overview

Software projects generate thousands of bug reports during development and testing. Manually analyzing and prioritizing these reports can be time-consuming.

BugSense AI addresses this challenge by using a trained NLP and Linear Support Vector Machine (Linear SVM) pipeline to automatically classify bug descriptions into six severity categories.

The application provides an interactive dashboard where users can submit bug descriptions, receive severity predictions, and explore model evaluation results.

## ✨ Key Features

- **AI-Powered Bug Classification:** Predict software bug severity from textual descriptions.
- **NLP-Based Processing:** Uses TF-IDF feature extraction with unigram and bigram features.
- **Machine Learning Pipeline:** Uses a tuned Linear SVM classifier.
- **Interactive Dashboard:** Built using Streamlit.
- **Sample Bug Reports:** Test the prediction engine using predefined examples.
- **Prediction History:** Review predictions generated during the current session.
- **Model Analytics:** Explore accuracy, F1 scores, and model comparison results.
- **Six Severity Categories:** Classifies bugs into six different severity levels.

## 🧠 Severity Classification

| Severity    | Description                                                        |
| ----------- | ------------------------------------------------------------------ |
| 🔴 Blocker  | Highest-impact software issue that blocks essential functionality. |
| 🟠 Critical | Severe functionality issue requiring urgent attention.             |
| 🟡 Major    | Significant functionality issue affecting application behaviour.   |
| 🔵 Minor    | Limited-impact functionality issue.                                |
| ⚪ Trivial  | Very minor issue, such as a small UI or text defect.               |
| 🟢 Normal   | Normal severity classification category.                           |

## 🛠️ Technologies Used

| Technology   | Purpose                           |
| ------------ | --------------------------------- |
| Python       | Core programming language         |
| Pandas       | Data manipulation                 |
| NumPy        | Numerical operations              |
| Scikit-learn | Machine learning                  |
| TF-IDF       | Text feature extraction           |
| Linear SVM   | Bug severity classification       |
| Streamlit    | Interactive web dashboard         |
| Joblib       | Saving and loading trained models |
| Matplotlib   | Data visualization                |
| Seaborn      | Model evaluation visualization    |

## ⚙️ Machine Learning Workflow

The project follows this machine learning pipeline:

1. **Dataset Collection:** Collect software bug reports and their severity labels.
2. **Data Preprocessing:** Clean and prepare bug descriptions for analysis.
3. **Text Vectorization:** Convert textual descriptions into numerical features using TF-IDF.
4. **Model Training:** Train a Linear Support Vector Machine classifier.
5. **Hyperparameter Tuning:** Optimize model parameters to improve classification performance.
6. **Model Evaluation:** Evaluate performance using Accuracy, Macro F1 and Weighted F1.
7. **Prediction:** Use the trained pipeline to classify new bug descriptions.
8. **Deployment:** Integrate the trained model into an interactive Streamlit dashboard.

### Model Architecture

**Input Bug Description → TF-IDF Vectorization → Linear SVM Classifier → Predicted Severity**

## 📊 Model Performance

The tuned Linear SVM model achieved the following results on held-out test data:

| Evaluation Metric |  Score |
| ----------------- | -----: |
| Accuracy          | 79.80% |
| Macro F1 Score    | 0.3963 |
| Weighted F1 Score | 0.7879 |

**Important:** The dataset has a significant class imbalance, with the Normal category representing approximately 81.38% of the records. Therefore, accuracy alone does not represent the model's performance across all severity classes. Macro F1 is also reported to highlight performance across minority classes.

Further improvements are possible, particularly in identifying less-represented severity categories.

## 📁 Project Structure

```text
BugSense-AI/
│
├── dataset/
│   ├── bug_reports.csv
│   └── cleaned_bug_reports.csv
│
├── models/
│   └── tuned_bug_severity_model.pkl
│
├── reports/
│   ├── model_comparison.csv
│   └── model_performance_comparison.png
│
├── src/
│   └── app.py
│
├── README.md
└── requirements.txt
```

_Note: The structure above describes the main project components. Additional files may exist in the working directory._

## 💻 Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the Project

```bash
cd BugSense-AI
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Environment

**Windows:**

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install streamlit pandas numpy scikit-learn joblib matplotlib seaborn
```

### 6. Run the Application

```bash
streamlit run src/app.py
```

The dashboard will open in your browser.

**Important:** Keep the trained model at `models/tuned_bug_severity_model.pkl` so the application can load it successfully.

## 🎯 Application Modules

### 1. Executive Dashboard

Displays platform overview, model performance metrics, and severity classification information.

### 2. AI Prediction Engine

Allows users to enter software bug descriptions and predict their severity.

### 3. Prediction History

Displays predictions generated during the current application session.

### 4. Model Analytics

Provides model evaluation information and experimental model comparisons.

### 5. About Platform

Provides information about BugSense AI and its machine learning architecture.

## ⚠️ Current Limitations

- The dataset contains a significant class imbalance.
- Performance on minority severity categories needs improvement.
- Predictions depend on the quality and clarity of bug descriptions.
- Prediction history is maintained within the current Streamlit session.
- The model produces severity labels; calibrated prediction confidence is not currently implemented.
- The project is an academic machine learning prototype and requires further validation before production deployment.

## 🔮 Future Enhancements

- Improve minority-class classification performance.
- Explore transformer-based NLP models.
- Add persistent prediction history using a database.
- Implement model explainability.
- Introduce confidence estimation using a properly calibrated model.
- Deploy the application to a cloud platform.
- Develop advanced bug analytics and reporting features.

## 👨‍💻 Developer

**Anik Sharma**

Project: BugSense AI – Intelligent Software Bug Severity Prediction

Area of Interest: Data Science | Artificial Intelligence | Machine Learning | Natural Language Processing

## 📌 Project Objective

The objective of BugSense AI is to demonstrate how Natural Language Processing and Machine Learning can automate software defect severity classification and support more efficient software testing workflows.

---

⭐ If you find this project interesting, consider giving the repository a star!

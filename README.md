# 🎓 Internship Selection Prediction System

BSCS – 4th Semester · Data Science Course Project

A web-based ML application that predicts whether a student will be **Selected** or **Not Selected** for an internship based on:

- CGPA
- Skills
- Projects
- Communication score

## 🧠 Covers (Data Science course outline)
1. Data preprocessing (missing values, encoding, scaling)
2. Exploratory Data Analysis (EDA) with matplotlib & seaborn
3. Classification models: Logistic Regression, Decision Tree, Random Forest, KNN
4. Model evaluation: Accuracy, Precision, Recall, F1, Confusion Matrix, ROC-AUC
5. Deployment via Streamlit web app

## 🚀 How to Run (in VS Code)

### 1. Open the folder in VS Code
`File → Open Folder → internship_project`

### 2. (Optional) Create a virtual environment
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Generate dataset
```bash
python generate_dataset.py
```

### 5. Train models
```bash
python train_models.py
```

### 6. Launch the web app
```bash
streamlit run app.py
```

The app opens automatically at **http://localhost:8501**

## 📁 Project Structure
```
internship_project/
├── app.py                  # Streamlit web app (UI)
├── generate_dataset.py     # Creates synthetic dataset
├── train_models.py         # Trains & evaluates 4 ML models
├── requirements.txt
├── README.md
├── data/
│   └── internship_data.csv
└── models/
    ├── best_model.joblib
    ├── scaler.joblib
    └── metrics.json
```

## 🖥️ Pages in the App
- 🏠 **Home** – overview & dataset stats
- 📊 **Dataset & EDA** – distributions, correlations, boxplots
- 🧪 **Preprocessing** – missing values, encoding, scaling
- 🤖 **Model Training** – compare 4 classifiers
- 📈 **Evaluation** – confusion matrix, ROC, classification report
- 🔮 **Predict** – live prediction for a new student
- ℹ️ **About**

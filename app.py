"""
Internship Selection Prediction System
--------------------------------------
A Streamlit web app that covers the full Data Science pipeline:
  1. Data loading & preprocessing
  2. Exploratory Data Analysis (EDA)
  3. Model training & comparison
  4. Model evaluation (accuracy, precision, recall, F1, confusion matrix, ROC)
  5. Live prediction

Run:
    streamlit run app.py
"""
import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

DATA_PATH = "data/internship_data.csv"
MODEL_PATH = "models/best_model.joblib"
SCALER_PATH = "models/scaler.joblib"
METRICS_PATH = "models/metrics.json"

st.set_page_config(
    page_title="Internship Selection Predictor",
    page_icon="🎓",
    layout="wide",
)

# ----------------- Helpers -----------------
@st.cache_data
def load_data():
    if not os.path.exists(DATA_PATH):
        return None
    return pd.read_csv(DATA_PATH)

@st.cache_resource
def load_artifacts():
    if not (os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH)):
        return None, None, None
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    with open(METRICS_PATH) as f:
        metrics = json.load(f)
    return model, scaler, metrics

# ----------------- Sidebar -----------------
st.sidebar.title("🎓 Internship Predictor")
page = st.sidebar.radio(
    "Navigate",
    ["🏠 Home", "📊 Dataset & EDA", "🧪 Preprocessing", "🤖 Model Training",
     "📈 Evaluation", "🔮 Predict", "ℹ️ About"],
)
st.sidebar.markdown("---")
st.sidebar.caption("BSCS – 4th Semester\nData Science Project")

df = load_data()
model, scaler, metrics = load_artifacts()

# ----------------- HOME -----------------
if page == "🏠 Home":
    st.title("🎓 Internship Selection Prediction System")
    st.markdown(
        """
        Predict whether a student will be **selected for an internship** based on:
        - **CGPA**
        - **Skills**
        - **Projects**
        - **Communication score**

        This project covers the full Data Science pipeline:
        Data Preprocessing → EDA → Model Training → Evaluation → Prediction.
        """
    )

    c1, c2, c3, c4 = st.columns(4)
    if df is not None:
        c1.metric("Total Records", len(df))
        c2.metric("Selected", int((df["Status"] == "Selected").sum()))
        c3.metric("Not Selected", int((df["Status"] == "Not Selected").sum()))
        c4.metric("Selection Rate", f"{(df['Status'] == 'Selected').mean()*100:.1f}%")
    else:
        st.warning("Dataset not found. Run `python generate_dataset.py` first.")

    if metrics is not None:
        st.success(f"✅ Best trained model: **{metrics['best_model']}**")
    else:
        st.info("Train the models by running `python train_models.py`")

    st.markdown("### How to use")
    st.markdown(
        "1. Generate dataset → `python generate_dataset.py`\n"
        "2. Train models → `python train_models.py`\n"
        "3. Run app → `streamlit run app.py`\n"
        "4. Use the sidebar to navigate."
    )

# ----------------- DATASET & EDA -----------------
elif page == "📊 Dataset & EDA":
    st.title("📊 Dataset & Exploratory Data Analysis")
    if df is None:
        st.error("Dataset missing. Run `python generate_dataset.py`."); st.stop()

    st.subheader("Sample Data")
    st.dataframe(df.head(20), use_container_width=True)

    st.subheader("Summary Statistics")
    st.dataframe(df.describe(), use_container_width=True)

    st.subheader("Class Balance")
    fig, ax = plt.subplots(figsize=(5, 3))
    df["Status"].value_counts().plot(kind="bar", ax=ax, color=["#2E86AB", "#E63946"])
    ax.set_ylabel("Count"); ax.set_xlabel("")
    plt.xticks(rotation=0)
    st.pyplot(fig)

    st.subheader("Feature Distributions")
    num_cols = ["CGPA", "Skills", "Projects", "Communication"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    for ax, col in zip(axes.flat, num_cols):
        sns.histplot(data=df, x=col, hue="Status", kde=True, ax=ax, palette=["#E63946", "#2E86AB"])
        ax.set_title(col)
    plt.tight_layout()
    st.pyplot(fig)

    st.subheader("Correlation Heatmap")
    corr_df = df.copy()
    corr_df["Status"] = (corr_df["Status"] == "Selected").astype(int)
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.heatmap(corr_df.corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
    st.pyplot(fig)

    st.subheader("Boxplots by Status")
    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    for ax, col in zip(axes, num_cols):
        sns.boxplot(data=df, x="Status", y=col, ax=ax, palette=["#E63946", "#2E86AB"])
        ax.set_title(col)
    plt.tight_layout()
    st.pyplot(fig)

# ----------------- PREPROCESSING -----------------
elif page == "🧪 Preprocessing":
    st.title("🧪 Data Preprocessing")
    if df is None:
        st.error("Dataset missing."); st.stop()

    st.subheader("1. Missing Values")
    st.dataframe(df.isnull().sum().rename("Missing"))

    st.subheader("2. Data Types")
    st.dataframe(df.dtypes.astype(str).rename("dtype"))

    st.subheader("3. Label Encoding for Target")
    st.code('y = (df["Status"] == "Selected").astype(int)  # Selected=1, Not Selected=0')

    st.subheader("4. Feature Scaling (StandardScaler)")
    st.markdown(
        "Numerical features (CGPA, Skills, Projects, Communication) are standardized "
        "to mean=0 and std=1 so distance-based models (KNN, Logistic Regression) work well."
    )
    if scaler is not None:
        st.write("**Fitted scaler means:**", dict(zip(["CGPA","Skills","Projects","Communication"], np.round(scaler.mean_, 3))))
        st.write("**Fitted scaler scales:**", dict(zip(["CGPA","Skills","Projects","Communication"], np.round(scaler.scale_, 3))))

    st.subheader("5. Train/Test Split")
    st.code("train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)")

# ----------------- MODEL TRAINING -----------------
elif page == "🤖 Model Training":
    st.title("🤖 Model Training & Comparison")
    if metrics is None:
        st.error("Models not trained. Run `python train_models.py`."); st.stop()

    rows = []
    for name, r in metrics["results"].items():
        rows.append({
            "Model": name,
            "Accuracy": r["accuracy"],
            "Precision": r["precision"],
            "Recall": r["recall"],
            "F1": r["f1"],
            "ROC-AUC": r["roc_auc"],
        })
    res_df = pd.DataFrame(rows).sort_values("F1", ascending=False).reset_index(drop=True)
    st.subheader("Comparison Table")
    st.dataframe(res_df.style.format({c: "{:.3f}" for c in res_df.columns if c != "Model"}),
                 use_container_width=True)

    st.subheader("Accuracy & F1 Comparison")
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(res_df)); w = 0.35
    ax.bar(x - w/2, res_df["Accuracy"], w, label="Accuracy", color="#2E86AB")
    ax.bar(x + w/2, res_df["F1"], w, label="F1", color="#E63946")
    ax.set_xticks(x); ax.set_xticklabels(res_df["Model"], rotation=15)
    ax.set_ylim(0, 1); ax.legend()
    st.pyplot(fig)

    st.success(f"🏆 Best model selected: **{metrics['best_model']}**")

# ----------------- EVALUATION -----------------
elif page == "📈 Evaluation":
    st.title("📈 Model Evaluation")
    if metrics is None:
        st.error("Train models first."); st.stop()

    chosen = st.selectbox("Choose model", list(metrics["results"].keys()),
                          index=list(metrics["results"].keys()).index(metrics["best_model"]))
    r = metrics["results"][chosen]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{r['accuracy']:.3f}")
    c2.metric("Precision", f"{r['precision']:.3f}")
    c3.metric("Recall", f"{r['recall']:.3f}")
    c4.metric("F1 Score", f"{r['f1']:.3f}")

    st.subheader("Confusion Matrix")
    cm = np.array(r["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(4, 3))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Not Selected", "Selected"],
                yticklabels=["Not Selected", "Selected"], ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    st.pyplot(fig)

    st.subheader("ROC Curve")
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(r["roc"]["fpr"], r["roc"]["tpr"], label=f"AUC = {r['roc_auc']:.3f}", color="#2E86AB")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.legend()
    st.pyplot(fig)

    st.subheader("Classification Report")
    st.code(r["report"])

# ----------------- PREDICT -----------------
elif page == "🔮 Predict":
    st.title("🔮 Predict Internship Selection")
    if model is None:
        st.error("Model not trained yet. Run `python train_models.py`."); st.stop()

    st.markdown("Enter the student's details below:")
    c1, c2 = st.columns(2)
    with c1:
        cgpa = st.slider("CGPA", 2.0, 4.0, 3.0, 0.01)
        skills = st.slider("Skills (count of relevant skills)", 0, 10, 5)
    with c2:
        projects = st.slider("Projects completed", 0, 12, 3)
        comm = st.slider("Communication score (1-10)", 1, 10, 6)

    if st.button("🚀 Predict", type="primary", use_container_width=True):
        X = np.array([[cgpa, skills, projects, comm]])
        Xs = scaler.transform(X)
        pred = int(model.predict(Xs)[0])
        proba = float(model.predict_proba(Xs)[0, 1])

        st.markdown("---")
        if pred == 1:
            st.success(f"### ✅ SELECTED for Internship\nConfidence: **{proba*100:.1f}%**")
        else:
            st.error(f"### ❌ NOT SELECTED\nConfidence of selection: **{proba*100:.1f}%**")

        st.progress(proba)

        st.markdown("#### Suggestions to improve chances")
        tips = []
        if cgpa < 3.0: tips.append("📚 Improve CGPA — aim for 3.0+")
        if skills < 6: tips.append("🛠️ Learn more relevant technical skills")
        if projects < 3: tips.append("💼 Build at least 3 hands-on projects")
        if comm < 6: tips.append("🗣️ Practice communication & interview skills")
        if not tips:
            st.write("👏 Profile looks strong. Keep it up!")
        else:
            for t in tips: st.write("- " + t)

# ----------------- ABOUT -----------------
elif page == "ℹ️ About":
    st.title("ℹ️ About this Project")
    st.markdown(
        """
        **Internship Selection Prediction System**
        BSCS – 4th Semester, Data Science course project.

        ### Pipeline (matches course outline)
        1. **Data Collection** – synthetic dataset with 500 student records
        2. **Data Preprocessing** – missing-value check, label encoding, feature scaling
        3. **Exploratory Data Analysis** – distributions, correlations, boxplots
        4. **Model Building** – Logistic Regression, Decision Tree, Random Forest, KNN
        5. **Model Evaluation** – Accuracy, Precision, Recall, F1, Confusion Matrix, ROC-AUC
        6. **Deployment** – interactive web app via Streamlit

        ### Tech Stack
        Python · pandas · numpy · scikit-learn · matplotlib · seaborn · Streamlit · joblib
        """
    )

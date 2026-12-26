import streamlit as st
import joblib
import pandas as pd
from pathlib import Path
from datetime import datetime

# =====================================================
# CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="BugSense AI | Intelligence Platform",
    page_icon="🐞",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "tuned_bug_severity_model.pkl"

# =====================================================
# LOAD MODEL
# =====================================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

if "history" not in st.session_state:
    st.session_state.history = []

if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None

# =====================================================
# CUSTOM DESIGN
# =====================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

:root {
    --bg: #080b18;
    --panel: #11182b;
    --border: #293652;
    --white: #f8fafc;
    --muted: #cbd5e1;
    --cyan: #22d3ee;
    --purple: #a78bfa;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(ellipse at 10% 5%, #172554 0%, transparent 35%),
        radial-gradient(ellipse at 90% 30%, #312e81 0%, transparent 30%),
        #080b18;
    color: var(--white);
}

.block-container {
    max-width: 1500px;
    padding-top: 2rem;
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #101a32, #111326);
    border-right: 1px solid #334466;
}

[data-testid="stSidebar"] * {
    color: #f8fafc !important;
}

[data-testid="stSidebar"] h1 {
    font-size: 27px !important;
    font-weight: 900 !important;
}

[data-testid="stSidebar"] p {
    color: #cbd5e1 !important;
    font-weight: 600;
}

[data-testid="stSidebar"] h3 {
    color: #67e8f9 !important;
    font-weight: 800 !important;
}

[data-testid="stSidebar"] [role="radiogroup"] label {
    background: #192541;
    border: 1px solid #293c5d;
    border-radius: 12px;
    padding: 10px;
    margin: 5px 0;
    transition: all .2s ease;
}

[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: #263a63;
    border-color: #818cf8;
}

/* HERO */

.hero {
    position: relative;
    overflow: hidden;
    background: linear-gradient(
        115deg,
        #172554,
        #312e81,
        #164e63
    );
    border: 1px solid #6475bb;
    border-radius: 25px;
    padding: 42px;
    margin-bottom: 28px;
    box-shadow: 0 15px 50px rgba(30, 64, 175, .20);
}

.hero h1 {
    font-size: 43px;
    font-weight: 900;
    color: white !important;
    margin-bottom: 10px;
}

.hero p {
    font-size: 16px;
    color: #e0e7ff !important;
}

.eyebrow {
    color: #67e8f9;
    font-size: 12px;
    letter-spacing: 3px;
    font-weight: 900;
    margin-bottom: 15px;
}

/* SECTION */

.section-title {
    color: white;
    font-size: 24px;
    font-weight: 800;
    margin: 28px 0 17px 0;
}

/* METRIC CARDS */

.metric-card {
    background: linear-gradient(145deg, #192b49, #111a30);
    border: 1px solid #344b70;
    border-radius: 19px;
    padding: 24px;
    min-height: 125px;
    box-shadow: 0 8px 25px rgba(0,0,0,.15);
    transition: transform .2s ease, border-color .2s ease;
}

.metric-card:hover {
    transform: translateY(-4px);
    border-color: #818cf8;
}

.metric-label {
    color: #cbd5e1;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 1px;
}

.metric-value {
    color: #67e8f9;
    font-size: 34px;
    font-weight: 900;
    margin-top: 10px;
}

/* CONTENT CARDS */

.card {
    background: linear-gradient(145deg, #17243d, #11182b);
    border: 1px solid #334766;
    border-radius: 19px;
    padding: 25px;
    margin-bottom: 16px;
    box-shadow: 0 8px 25px rgba(0,0,0,.15);
}

.card h3 {
    color: #ffffff;
    font-size: 20px;
}

.card p {
    color: #cbd5e1;
    line-height: 1.7;
}

/* INPUT */

.stTextArea textarea {
    background: #101a30 !important;
    color: white !important;
    border: 1px solid #52678c !important;
    border-radius: 15px !important;
    font-size: 15px !important;
}

.stTextArea label {
    color: #67e8f9 !important;
    font-weight: 800 !important;
}

/* BUTTON */

.stButton button {
    background: linear-gradient(100deg, #2563eb, #7c3aed, #9333ea);
    color: white !important;
    border: 1px solid #818cf8;
    border-radius: 13px;
    font-weight: 800;
    min-height: 48px;
    box-shadow: 0 5px 20px rgba(99,102,241,.25);
    transition: all .2s ease;
}

.stButton button:hover {
    border-color: #67e8f9;
    box-shadow: 0 5px 25px rgba(34,211,238,.3);
    transform: translateY(-2px);
}

/* PREDICTION RESULT */

.result {
    background: linear-gradient(120deg, #172554, #312e81, #164e63);
    border: 1px solid #818cf8;
    border-radius: 23px;
    padding: 35px;
    text-align: center;
    box-shadow: 0 10px 35px rgba(99,102,241,.2);
}

.result-label {
    color: #a5f3fc;
    letter-spacing: 3px;
    font-weight: 800;
}

.result-value {
    font-size: 43px;
    font-weight: 900;
    color: white !important;
    margin-top: 12px;
}

/* TABLE */

[data-testid="stDataFrame"] {
    border: 1px solid #334766;
    border-radius: 14px;
    overflow: hidden;
}

/* STREAMLIT METRICS */

[data-testid="stMetric"] {
    background: linear-gradient(145deg, #192b49, #111a30);
    border: 1px solid #344b70;
    padding: 18px;
    border-radius: 16px;
}

[data-testid="stMetricLabel"] {
    color: #cbd5e1 !important;
}

[data-testid="stMetricValue"] {
    color: #67e8f9 !important;
}

/* GENERAL TEXT */

h1, h2, h3, h4 {
    color: white !important;
}

.stMarkdown p, .stMarkdown li {
    color: #e2e8f0;
}

hr {
    border-color: #344766;
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# SEVERITY INFORMATION
# =====================================================

SEVERITY = {
    "blocker": {
        "icon": "🔴",
        "color": "#ef4444",
        "description": "Highest-impact software issue."
    },
    "critical": {
        "icon": "🟠",
        "color": "#f97316",
        "description": "Severe functionality issue."
    },
    "major": {
        "icon": "🟡",
        "color": "#eab308",
        "description": "Significant functionality issue."
    },
    "minor": {
        "icon": "🔵",
        "color": "#3b82f6",
        "description": "Limited-impact functionality issue."
    },
    "normal": {
        "icon": "🟢",
        "color": "#22c55e",
        "description": "Normal severity category."
    },
    "trivial": {
        "icon": "⚪",
        "color": "#94a3b8",
        "description": "Very minor issue."
    }
}

# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("# 🐞 BugSense AI")
    st.caption("INTELLIGENCE PLATFORM")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Executive Dashboard",
            "AI Prediction Engine",
            "Prediction History",
            "Model Analytics",
            "About Platform"
        ]
    )

    st.divider()

    st.markdown("### SYSTEM STATUS")
    st.success("● ML Model Loaded")

    st.markdown("### MODEL DETAILS")
    st.write("Algorithm: Linear SVM")
    st.write("Vectorizer: TF-IDF")
    st.write("Classes: 6")

    st.divider()

    st.caption("Built with Python & Machine Learning")

# =====================================================
# EXECUTIVE DASHBOARD
# =====================================================

# PREMIUM DASHBOARD METRICS

st.markdown("""
<div class="section-heading">
    <h2>Platform Overview</h2>
    <p>Real-time intelligence and model performance indicators</p>
</div>
""", unsafe_allow_html=True)

col1, col2, col3, col4 = st.columns(4)

metrics = [
    {
        "icon": "🎯",
        "title": "MODEL ACCURACY",
        "value": "79.80%",
        "subtitle": "Held-out test data",
        "color": "#8b5cf6"
    },
    {
        "icon": "⚖️",
        "title": "MACRO F1 SCORE",
        "value": "0.3963",
        "subtitle": "Balanced evaluation",
        "color": "#06b6d4"
    },
    {
        "icon": "🧠",
        "title": "SEVERITY CLASSES",
        "value": "06",
        "subtitle": "Classification categories",
        "color": "#ec4899"
    },
    {
        "icon": "⚡",
        "title": "SESSION PREDICTIONS",
        "value": str(len(st.session_state.history)),
        "subtitle": "Current session",
        "color": "#10b981"
    }
]

for col, metric in zip([col1, col2, col3, col4], metrics):
    with col:
        st.markdown(f"""
        <div style="
            background:linear-gradient(145deg,#17172d,#202044);
            border:1px solid {metric['color']}66;
            border-radius:18px;
            padding:23px 20px;
            min-height:165px;
            box-shadow:0 5px 25px {metric['color']}18;
            transition:all 0.3s ease;
        ">
            <div style="font-size:27px;margin-bottom:12px;">
                {metric['icon']}
            </div>
            <div style="
                color:#a5b4fc;
                font-size:11px;
                font-weight:700;
                letter-spacing:1.2px;
            ">
                {metric['title']}
            </div>
            <div style="
                color:#ffffff;
                font-size:32px;
                font-weight:800;
                margin:10px 0;
            ">
                {metric['value']}
            </div>
            <div style="color:#94a3b8;font-size:12px;">
                {metric['subtitle']}
            </div>
        </div>
        """, unsafe_allow_html=True)

# =====================================================
# AI PREDICTION ENGINE
# =====================================================

if page == "AI Prediction Engine":

    st.markdown("""
    <div class="hero">
        <div class="eyebrow">NLP CLASSIFICATION SYSTEM</div>
        <h1>AI Prediction Engine</h1>
        <p>Enter a software bug report to analyze its predicted severity.</p>
    </div>
    """, unsafe_allow_html=True)

    examples = {
        "Select an example": "",
        "Application crash": "The application crashes whenever users click the login button.",
        "System inaccessible": "The entire application is inaccessible and all users are unable to access the system.",
        "Typographical issue": "There is a spelling mistake in the error message.",
        "Memory issue": "The application consumes excessive memory during execution.",
        "Connection issue": "The application fails to establish a database connection."
    }

    st.markdown("""
<div style="margin-top:25px;margin-bottom:15px;">
    <h2 style="color:#ffffff;font-size:23px;">
        📝 Bug Report Analysis
    </h2>
    <p style="color:#94a3b8;font-size:14px;">
        Select a sample report or enter your own software defect description.
    </p>
</div>
""", unsafe_allow_html=True)

    selected = st.selectbox(
        "✦ SELECT SAMPLE BUG REPORT",
        list(examples.keys())
    )

    default_text = examples[selected]

    bug_description = st.text_area(
        "✦ BUG DESCRIPTION",
        value=default_text,
        placeholder="Describe the software bug in detail...",
        height=200
    )

    st.caption("💡 Tip: Include the affected functionality and the observed behaviour for better analysis.")

    col1, col2 = st.columns([1, 4])

    with col1:
        predict = st.button(
            "⚡ ANALYZE",
            use_container_width=True
        )

    with col2:
        clear = st.button(
            "CLEAR INPUT",
            use_container_width=True
        )

    if clear:
        st.session_state.last_prediction = None
        st.rerun()

    if predict:

        if bug_description.strip():

            with st.spinner("Analyzing bug description..."):

                prediction = model.predict(
                    [bug_description]
                )[0].lower()

                timestamp = datetime.now().strftime(
                    "%d-%m-%Y %H:%M:%S"
                )

                st.session_state.history.insert(0, {
                    "Time": timestamp,
                    "Description": bug_description,
                    "Predicted Severity": prediction.upper()
                })

                st.session_state.last_prediction = {
                    "severity": prediction,
                    "description": bug_description
                }

        else:
            st.warning("Please enter a bug description.")

    result = st.session_state.last_prediction

    if result:

        prediction = result["severity"]
        info = SEVERITY.get(prediction, SEVERITY["normal"])

        st.markdown(f"""
        <div class="result">
            <div class="result-label">PREDICTION RESULT</div>
            <div class="result-value">
                {info['icon']} {prediction.upper()}
            </div>
            <p style="color:#c7d2fe;">
                {info['description']}
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.info(
            "The displayed result is the model's predicted class, "
            "not a confidence percentage or guaranteed assessment."
        )

# =====================================================
# PREDICTION HISTORY
# =====================================================

elif page == "Prediction History":

    st.markdown("""
    <div class="hero">
        <div class="eyebrow">SESSION ACTIVITY</div>
        <h1>Prediction History</h1>
        <p>Review and export your recent bug classification results.</p>
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.history:

        history_df = pd.DataFrame(
            st.session_state.history
        )

        st.metric(
            "Total Predictions",
            len(history_df)
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        csv = history_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇️ Download Prediction Report",
            data=csv,
            file_name="bugsense_prediction_history.csv",
            mime="text/csv"
        )

        if st.button("🗑️ Clear History"):
            st.session_state.history = []
            st.session_state.last_prediction = None
            st.rerun()

    else:
        st.info("No predictions available. Start by analyzing a bug report.")

# =====================================================
# MODEL ANALYTICS
# =====================================================

elif page == "Model Analytics":

    st.markdown("""
    <div class="hero">
        <div class="eyebrow">MACHINE LEARNING PERFORMANCE</div>
        <h1>Model Analytics</h1>
        <p>Explore the evaluation results of the tuned severity classifier.</p>
    </div>
    """, unsafe_allow_html=True)

    a, b, c = st.columns(3)

    a.metric("Accuracy", "79.80%")
    b.metric("Macro F1", "0.3963")
    c.metric("Weighted F1", "0.7879")

    st.markdown("### Selected Model")

    st.success("TF-IDF + Tuned Linear Support Vector Machine")

    st.markdown("""
    **Configuration**

    - TF-IDF features: 15,000
    - N-gram range: (1, 2)
    - Sublinear TF: Enabled
    - Algorithm: LinearSVC
    - Best C: 0.1
    - Class weighting: Balanced
    """)

    graph_path = BASE_DIR / "reports" / "model_performance_comparison.png"

    if graph_path.exists():
        st.markdown("### Experimental Model Comparison")
        st.image(str(graph_path), use_container_width=True)

    confusion_path = BASE_DIR / "reports" / "confusion_matrix.png"

    if confusion_path.exists():
        st.markdown("### Confusion Matrix")
        st.image(str(confusion_path), use_container_width=True)

    st.warning("""
    **Model limitation:** The dataset has significant class imbalance.
    The model performs better on common classes than on some minority
    classes, particularly Major and Minor. Interpret accuracy alongside
    Macro F1 and individual class metrics.
    """)

# =====================================================
# ABOUT PLATFORM
# =====================================================

elif page == "About Platform":

    st.markdown("""
    <div class="hero">
        <div class="eyebrow">PROJECT INFORMATION</div>
        <h1>About BugSense AI</h1>
        <p>AI-powered software bug severity classification.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Project Objective")

    st.write("""
    BugSense AI is an NLP and Machine Learning application that
    analyzes software bug descriptions and predicts one of six
    severity categories.
    """)

    st.markdown("### Technology Stack")

    st.write("""
    - Python
    - Pandas and NumPy
    - Scikit-learn
    - TF-IDF Vectorization
    - Linear Support Vector Machine
    - Streamlit
    - Matplotlib and Seaborn
    """)

    st.markdown("### Dataset")

    st.write("""
    The project uses a software bug report dataset containing
    88,682 records and six severity categories.
    """)

    st.markdown("### Developer")

    st.markdown("""
    **Project:** Software Bug Severity Prediction

    **Domain:** Data Science | NLP | Machine Learning

    **Interface:** BugSense AI
    """)

    st.divider()

    st.caption("BugSense AI | Intelligent Software Defect Analysis")
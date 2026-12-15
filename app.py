import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

# ---------------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------------
st.set_page_config(
    page_title="ReviewSense | SkinSight AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR_CANDIDATES = [
    BASE_DIR / "models",
    BASE_DIR / "part_b_output" / "models",
    BASE_DIR.parent / "part_b_output" / "models",
]
RESULT_DIR_CANDIDATES = [
    BASE_DIR / "results",
    BASE_DIR / "part_b_output" / "results",
    BASE_DIR.parent / "part_b_output" / "results",
]

def find_file(filename, candidates):
    for folder in candidates:
        path = folder / filename
        if path.exists():
            return path
    return None

def find_model(filename):
    return find_file(filename, MODEL_DIR_CANDIDATES)

METRICS_PATH = find_file("metrics.json", RESULT_DIR_CANDIDATES)
RNN_MODEL_PATH = find_model("rnn_model.keras")
LSTM_MODEL_PATH = find_model("lstm_model.keras")

# ---------------------------------------------------------
# PROFESSIONAL THEME
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    .stApp {
        background:
          radial-gradient(circle at 8% 0%, rgba(37, 99, 235, .13), transparent 28%),
          radial-gradient(circle at 95% 8%, rgba(13, 148, 136, .12), transparent 25%),
          #0b1220;
        color: #e5edf7;
    }
    [data-testid="stSidebar"] {
        background: #101a2b;
        border-right: 1px solid rgba(148,163,184,.16);
    }
    [data-testid="stSidebar"] * { color: #dbe7f5; }
    .hero {
        padding: 1.7rem 1.9rem;
        border: 1px solid rgba(148,163,184,.20);
        border-radius: 22px;
        background: linear-gradient(120deg, rgba(30,58,95,.88), rgba(15,118,110,.52));
        margin-bottom: 1.3rem;
    }
    .eyebrow {
        color: #93c5fd;
        text-transform: uppercase;
        letter-spacing: .14em;
        font-size: .72rem;
        font-weight: 700;
    }
    .hero h1 {
        font-family: 'Manrope', sans-serif;
        color: #f8fafc;
        font-size: clamp(2rem, 4vw, 3rem);
        font-weight: 800;
        margin: .35rem 0 .45rem 0;
    }
    .hero p { color: #d7e5f4; font-size: 1rem; margin: 0; }
    .section-title {
        font-family: 'Manrope', sans-serif;
        font-size: 1.2rem;
        font-weight: 700;
        color: #f1f5f9;
        margin: .6rem 0 .25rem 0;
    }
    .muted { color: #9fb0c5; font-size: .88rem; }
    .panel {
        background: rgba(17, 29, 48, .82);
        border: 1px solid rgba(148,163,184,.17);
        border-radius: 16px;
        padding: 1rem 1.1rem;
    }
    .pill {
        display: inline-block;
        border-radius: 999px;
        padding: .25rem .65rem;
        font-size: .75rem;
        font-weight: 700;
        background: rgba(45,212,191,.13);
        color: #5eead4;
        border: 1px solid rgba(45,212,191,.25);
    }
    div[data-testid="stMetric"] {
        background: rgba(17,29,48,.8);
        border: 1px solid rgba(148,163,184,.16);
        padding: 13px 15px;
        border-radius: 14px;
    }
    div[data-testid="stMetricLabel"] { color: #9fb0c5; }
    div[data-testid="stMetricValue"] { color: #f8fafc; }
    .stTextArea textarea {
        background: #111d30 !important;
        color: #f8fafc !important;
        border: 1px solid rgba(148,163,184,.28) !important;
        border-radius: 12px !important;
    }
    .stButton button[kind="primary"] {
        background: linear-gradient(90deg,#2563eb,#0f9f91);
        border: 0;
        border-radius: 10px;
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# LOAD ASSETS
# ---------------------------------------------------------
@st.cache_resource(show_spinner="Loading trained models...")
def load_keras_model(model_path):
    # Both saved models include the TextVectorization preprocessing layer.
    # Therefore, raw review text can be passed directly to model.predict().
    return tf.keras.models.load_model(model_path, compile=False)

@st.cache_data
def load_metrics():
    if METRICS_PATH is None:
        return {}, "results/metrics.json was not found."
    try:
        with open(METRICS_PATH, "r", encoding="utf-8") as file:
            data = json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        return {}, f"Could not read metrics.json: {exc}"

    if not isinstance(data, dict):
        return {}, "metrics.json must contain a JSON object."
    if not isinstance(data.get("models", {}), dict):
        return {}, "The 'models' value in metrics.json must be a JSON object."
    return data, None

metrics_data, metrics_error = load_metrics()
model_metrics = metrics_data.get("models", {})

@st.cache_resource
def get_model(path_string):
    return tf.keras.models.load_model(path_string, compile=False)

def get_prediction(model, review):
    values = model.predict(
        np.asarray([review], dtype=object),
        verbose=0
    )
    probability = float(np.asarray(values).reshape(-1)[0])
    probability = min(max(probability, 0.0), 1.0)
    label = "Positive" if probability >= 0.5 else "Negative"
    confidence = probability if label == "Positive" else 1.0 - probability
    return label, confidence, probability

def metric_value(model_name, key):
    value = model_metrics.get(model_name, {}).get(key)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None

# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("## 🧠 SkinSight AI")
    st.caption("Deep Learning Project · Part B")
    st.markdown("---")
    page = st.radio(
        "NAVIGATION",
        ["Overview", "Sentiment Analyzer", "Model Comparison", "Methodology"],
        label_visibility="visible",
    )
    st.markdown("---")
    st.markdown("**Experiment**")
    st.markdown('<span class="pill">IMDb Review Sentiment</span>', unsafe_allow_html=True)
    st.caption("Basic RNN vs LSTM")
    st.markdown("---")
    st.caption("Academic research prototype. Predictions are model outputs, not guarantees of a reviewer's true opinion.")

# ---------------------------------------------------------
# OVERVIEW
# ---------------------------------------------------------
if page == "Overview":
    st.markdown(
        """
        <div class="hero">
          <div class="eyebrow">Deep Learning Lab · Part B</div>
          <h1>ReviewSense</h1>
          <p>Explore how recurrent neural networks understand the sentiment expressed in movie reviews.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### The experiment")
    st.write(
        "ReviewSense compares a basic SimpleRNN with an LSTM network on a binary "
        "sentiment-classification task. Both models use the same prepared dataset "
        "and the same held-out test split."
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Sequence task", "Sentiment")
    c2.metric("Classes", "2")
    c3.metric("Compared models", "RNN + LSTM")

    st.markdown("### Model pipeline")
    p1, p2 = st.columns(2)
    with p1:
        st.markdown(
            '<div class="panel"><span class="pill">MODEL 01</span>'
            '<h3>Basic RNN</h3><p class="muted">Text → Embedding → SimpleRNN → Dropout → Dense → Sigmoid</p></div>',
            unsafe_allow_html=True,
        )
    with p2:
        st.markdown(
            '<div class="panel"><span class="pill">MODEL 02</span>'
            '<h3>LSTM</h3><p class="muted">Text → Embedding → LSTM → Dropout → Dense → Sigmoid</p></div>',
            unsafe_allow_html=True,
        )

    st.info(
        "Use Sentiment Analyzer to test a review with both trained models. "
        "Use Model Comparison to inspect the saved test metrics."
    )

# ---------------------------------------------------------
# SENTIMENT ANALYZER
# ---------------------------------------------------------
elif page == "Sentiment Analyzer":
    st.markdown(
        """
        <div class="hero">
          <div class="eyebrow">Interactive inference</div>
          <h1>Analyze a movie review</h1>
          <p>Enter a review and compare the predictions produced by the trained RNN and LSTM models.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    example_review = (
        "The story was engaging, the performances were excellent, "
        "and I enjoyed every minute of this movie."
    )
    review = st.text_area(
        "Your movie review",
        value=example_review,
        height=160,
        placeholder="Write or paste a movie review here...",
    )

    run_prediction = st.button(
        "✦ Analyze with both models",
        type="primary",
        width="stretch",
    )

    available = {
        "Basic RNN": RNN_MODEL_PATH,
        "LSTM": LSTM_MODEL_PATH,
    }

    if run_prediction:
        if not review.strip():
            st.warning("Please enter a review before running the analysis.")
        elif not any(available.values()):
            st.error(
                "No trained model files were found. Place rnn_model.keras and "
                "lstm_model.keras inside the models/ folder next to app.py."
            )
        else:
            results = {}
            errors = {}

            with st.spinner("Running trained models..."):
                for name, path in available.items():
                    if path is None:
                        errors[name] = "Model file not found."
                        continue
                    try:
                        model = get_model(str(path))
                        results[name] = get_prediction(model, review.strip())
                    except Exception as exc:
                        errors[name] = str(exc)

            if results:
                st.markdown("### Prediction results")
                cols = st.columns(2)
                for col, name in zip(cols, ["Basic RNN", "LSTM"]):
                    with col:
                        if name in results:
                            label, confidence, positive_probability = results[name]
                            color = "#2dd4bf" if label == "Positive" else "#fda4af"
                            st.markdown(
                                f'<div class="panel"><span class="pill">{name}</span>'
                                f'<h2 style="color:{color};margin:.65rem 0 .15rem 0;">{label}</h2>'
                                f'<p class="muted">Prediction confidence: {confidence*100:.2f}%</p>'
                                f'</div>',
                                unsafe_allow_html=True,
                            )
                            st.progress(confidence)
                            st.caption(
                                f"Positive-class model output: {positive_probability*100:.2f}%"
                            )
                        else:
                            st.warning(f"{name}: {errors.get(name, 'Unavailable')}")
            if errors:
                with st.expander("Model loading details"):
                    for name, error in errors.items():
                        st.write(f"**{name}:** {error}")

    st.caption(
        "Confidence is derived from the model's sigmoid output. It is not a calibrated "
        "measure of certainty and should not be interpreted as a human-verified rating."
    )

# ---------------------------------------------------------
# MODEL COMPARISON
# ---------------------------------------------------------
elif page == "Model Comparison":
    st.markdown(
        """
        <div class="hero">
          <div class="eyebrow">Held-out evaluation</div>
          <h1>Model comparison</h1>
          <p>Compare the saved RNN and LSTM test metrics from the same evaluation split.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if metrics_error:
        st.warning(metrics_error)
    elif not model_metrics:
        st.warning(
            "metrics.json does not contain the expected 'models' → "
            "'RNN'/'LSTM' structure."
        )
    else:
        rows = []
        for model_name in ["RNN", "LSTM"]:
            values = model_metrics.get(model_name, {})
            if values:
                rows.append({
                    "Model": model_name,
                    "Accuracy": values.get("accuracy"),
                    "Precision": values.get("precision"),
                    "Recall": values.get("recall"),
                    "F1-score": values.get("f1_score"),
                    "ROC-AUC": values.get("roc_auc"),
                })

        if rows:
            table = pd.DataFrame(rows).set_index("Model")
            st.dataframe(
                table.style.format("{:.4f}", na_rep="—"),
                width="stretch",
            )

            selected_metric = st.selectbox(
                "Visualize metric",
                ["accuracy", "precision", "recall", "f1_score", "roc_auc"],
                format_func=lambda x: x.replace("_", " ").title(),
            )
            chart_rows = []
            for model_name in ["RNN", "LSTM"]:
                value = metric_value(model_name, selected_metric)
                if value is not None:
                    chart_rows.append({
                        "Model": model_name,
                        "Score": value,
                    })
            if chart_rows:
                st.bar_chart(
                    pd.DataFrame(chart_rows).set_index("Model"),
                    y="Score",
                    width="stretch",
                )

            best = metrics_data.get("best_model_by_f1")
            if best:
                st.info(f"Best model by saved F1-score: **{best}**")
        else:
            st.info("No RNN/LSTM metrics were found in metrics.json.")

    # Display training plots when available.
    st.markdown("### Training curves")
    result_images = [
        ("RNN training curves", "rnn_training.png"),
        ("LSTM training curves", "lstm_training.png"),
        ("Confusion matrices", "confusion_matrices.png"),
    ]
    for title, filename in result_images:
        path = find_file(filename, RESULT_DIR_CANDIDATES)
        if path:
            st.markdown(f"**{title}**")
            st.image(str(path), width="stretch")

# ---------------------------------------------------------
# METHODOLOGY
# ---------------------------------------------------------
elif page == "Methodology":
    st.markdown(
        """
        <div class="hero">
          <div class="eyebrow">Experiment documentation</div>
          <h1>Methodology</h1>
          <p>Dataset preparation, sequence processing, model training and evaluation.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Dataset")
    st.write(
        "IMDb Large Movie Review Dataset (50K). The task is binary sentiment "
        "classification: negative reviews are encoded as 0 and positive reviews as 1."
    )
    st.markdown(
        "[Kaggle dataset](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) · "
        "[Original Stanford dataset](https://ai.stanford.edu/~amaas/data/sentiment/)"
    )

    st.markdown("### Preprocessing")
    st.write(
        "- Remove missing and duplicate reviews.\n"
        "- Remove HTML markup and normalize whitespace.\n"
        "- Learn the text vocabulary from training data only.\n"
        "- Convert reviews into integer token sequences and pad/truncate to a fixed length.\n"
        "- Keep the same train, validation and test examples for both models."
    )

    st.markdown("### Architectures")
    st.write(
        "**Basic RNN:** Embedding → SimpleRNN(64) → Dropout(0.3) → Dense(1, sigmoid)."
    )
    st.write(
        "**LSTM:** Embedding → LSTM(64) → Dropout(0.3) → Dense(1, sigmoid)."
    )

    st.markdown("### Evaluation")
    st.write(
        "Both models are evaluated on the same held-out test set using accuracy, "
        "precision, recall, F1-score and ROC-AUC. Training curves and confusion "
        "matrices are provided when their result files are available."
    )

    st.warning(
        "Dataset disclosure: IMDb is a publicly available third-party benchmark dataset, "
        "not a dataset personally collected by the project team. Confirm that this "
        "dataset choice is accepted by the course instructor."
    )

# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------
st.markdown("---")
st.markdown(
    '<p class="muted" style="text-align:center;">SkinSight AI · Deep Learning Semester Project · Part B: ReviewSense</p>',
    unsafe_allow_html=True,
)

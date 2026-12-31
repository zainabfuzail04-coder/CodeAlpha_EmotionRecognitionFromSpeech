"""CodeAlpha Task 2 — Speech Emotion Recognition Dashboard (Streamlit).

Theme palette:
- Background: #0B1220
- Cards:      #131C2E
- Violet:     #7C5CFC
- Teal:       #2DD4BF
- Light text: #E6EDF7
"""

from __future__ import annotations

import hashlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from tensorflow import keras

from src.features import (
    DURATION_SEC,
    EMOTION_LABELS,
    HOP_LENGTH,
    SAMPLE_RATE,
    AudioValidationError,
    apply_scaler,
    extract_mfcc_features,
    load_and_validate_audio,
    load_scaler,
)

# ---------------------------------------------------------------------------
# Paths & Theme Constants
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
SAMPLES_DIR = PROJECT_ROOT / "assets" / "samples"
METRICS_PATH = MODELS_DIR / "metrics.json"
MODEL_PATH = MODELS_DIR / "best_model.keras"
SCALER_PATH = MODELS_DIR / "scaler.npz"

BG_DARK = "#0B1220"
CARD_BG = "#131C2E"
CARD_BG_ALT = "#19253B"
BORDER = "#24324D"
VIOLET = "#7C5CFC"
TEAL = "#2DD4BF"
AMBER = "#F59E0B"
CORAL = "#FB7185"
TEXT_LIGHT = "#E6EDF7"
TEXT_MUTED = "#94A3B8"

EMOTION_META: dict[str, dict[str, str]] = {
    "Neutral": {"icon": "😐", "color": "#94A3B8", "desc": "Balanced, even tone with minimal vocal inflection."},
    "Calm": {"icon": "😌", "color": "#2DD4BF", "desc": "Relaxed, steady pacing with soft energy contours."},
    "Happy": {"icon": "😄", "color": "#FBBF24", "desc": "Bright, elevated pitch with lively rhythmic variation."},
    "Sad": {"icon": "😢", "color": "#60A5FA", "desc": "Lower energy, slower cadence, and subdued pitch range."},
    "Angry": {"icon": "😠", "color": "#FB7185", "desc": "High intensity, sharp spectral energy, and tense articulation."},
    "Fearful": {"icon": "😨", "color": "#A78BFA", "desc": "Tremulous pitch shifts and heightened vocal tension."},
    "Disgust": {"icon": "🤢", "color": "#34D399", "desc": "Lowered tone with emphatic, constricted delivery."},
    "Surprised": {"icon": "😲", "color": "#F472B6", "desc": "Sudden pitch rise and brisk energy onset."},
}

st.set_page_config(
    page_title="Speech Emotion Recognition | CodeAlpha",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS (exact theme palette, consistent spacing, high contrast)
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');

    html, body, [class*="css"] {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        color: {TEXT_LIGHT};
    }}

    .stApp {{
        background-color: {BG_DARK};
        color: {TEXT_LIGHT};
    }}

    /* Sidebar styling */
    section[data-testid="stSidebar"] {{
        background-color: #0E1729;
        border-right: 1px solid {BORDER};
    }}
    section[data-testid="stSidebar"] * {{
        color: {TEXT_LIGHT};
    }}

    /* Hide default Streamlit footer/menu clutter */
    #MainMenu {{visibility: hidden;}}
    footer {{visibility: hidden;}}
    header[data-testid="stHeader"] {{
        background-color: rgba(11, 18, 32, 0.85);
        backdrop-filter: blur(8px);
    }}

    /* Layout padding */
    .block-container {{
        padding-top: 1.8rem;
        padding-bottom: 3rem;
        max-width: 1280px;
    }}

    /* Hero banner */
    .hero-card {{
        background: linear-gradient(135deg, {CARD_BG} 0%, #192242 55%, #12283A 100%);
        border: 1px solid {BORDER};
        border-radius: 16px;
        padding: 1.6rem 1.8rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 8px 30px rgba(0, 0, 0, 0.28);
    }}
    .hero-badge {{
        display: inline-block;
        background: rgba(124, 92, 252, 0.18);
        color: #C4B5FD;
        border: 1px solid rgba(124, 92, 252, 0.45);
        padding: 0.22rem 0.72rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        margin-bottom: 0.65rem;
    }}
    .hero-title {{
        font-size: 1.95rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: {TEXT_LIGHT};
        margin: 0 0 0.35rem 0;
        line-height: 1.2;
    }}
    .hero-subtitle {{
        font-size: 0.96rem;
        color: {TEXT_MUTED};
        margin: 0;
        line-height: 1.55;
    }}

    /* KPI cards */
    .kpi-card {{
        background-color: {CARD_BG};
        border: 1px solid {BORDER};
        border-radius: 14px;
        padding: 1.15rem 1.25rem;
        height: 100%;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.2);
        transition: border-color 0.2s ease, transform 0.2s ease;
    }}
    .kpi-card:hover {{
        border-color: {VIOLET};
        transform: translateY(-2px);
    }}
    .kpi-label {{
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: {TEXT_MUTED};
        font-weight: 600;
        margin-bottom: 0.35rem;
    }}
    .kpi-value {{
        font-size: 1.7rem;
        font-weight: 800;
        color: {TEXT_LIGHT};
        line-height: 1.15;
        font-family: 'Inter', sans-serif;
    }}
    .kpi-value.accent-violet {{ color: #A78BFA; }}
    .kpi-value.accent-teal {{ color: {TEAL}; }}
    .kpi-sub {{
        font-size: 0.8rem;
        color: {TEXT_MUTED};
        margin-top: 0.3rem;
    }}

    /* Section cards */
    .info-card {{
        background-color: {CARD_BG};
        border: 1px solid {BORDER};
        border-radius: 14px;
        padding: 1.25rem 1.4rem;
        margin-bottom: 1rem;
    }}
    .info-card h3, .info-card h4 {{
        color: {TEXT_LIGHT};
        margin-top: 0;
        margin-bottom: 0.5rem;
    }}
    .info-card p, .info-card li {{
        color: #CBD5E1;
        font-size: 0.92rem;
        line-height: 1.6;
    }}

    /* Prediction result highlight card */
    .pred-card {{
        background: linear-gradient(135deg, {CARD_BG} 0%, #1B1E3B 100%);
        border: 1.5px solid {VIOLET};
        border-radius: 16px;
        padding: 1.4rem 1.5rem;
        text-align: center;
        box-shadow: 0 10px 28px rgba(124, 92, 252, 0.16);
        margin-bottom: 1rem;
    }}
    .pred-label {{
        font-size: 0.78rem;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: {TEXT_MUTED};
        font-weight: 600;
    }}
    .pred-emotion {{
        font-size: 2.2rem;
        font-weight: 800;
        margin: 0.35rem 0 0.25rem 0;
        line-height: 1.15;
    }}
    .pred-conf {{
        font-size: 1.05rem;
        font-weight: 600;
        color: {TEAL};
        font-family: 'JetBrains Mono', monospace;
    }}
    .pred-desc {{
        font-size: 0.86rem;
        color: #CBD5E1;
        margin-top: 0.55rem;
    }}

    /* Buttons */
    div.stButton > button, div.stDownloadButton > button {{
        border-radius: 10px;
        font-weight: 600;
        font-size: 0.9rem;
        padding: 0.55rem 1rem;
        border: 1px solid {BORDER};
        background-color: {CARD_BG_ALT};
        color: {TEXT_LIGHT};
        transition: all 0.18s ease;
        width: 100%;
    }}
    div.stButton > button:hover, div.stDownloadButton > button:hover {{
        border-color: {TEAL};
        color: {TEAL};
        background-color: #16243D;
    }}
    div.stButton > button[kind="primary"] {{
        background: linear-gradient(90deg, {VIOLET} 0%, #6343F5 100%);
        border: 1px solid {VIOLET};
        color: #FFFFFF;
    }}
    div.stButton > button[kind="primary"]:hover {{
        background: linear-gradient(90deg, #8B6EFE 0%, {VIOLET} 100%);
        border-color: #A78BFA;
        color: #FFFFFF;
    }}

    /* Uploader & audio input card contrast */
    section[data-testid="stFileUploaderDropzone"] {{
        background-color: {CARD_BG};
        border: 1.5px dashed #33466B;
        border-radius: 12px;
    }}
    section[data-testid="stFileUploaderDropzone"]:hover {{
        border-color: {VIOLET};
    }}

    /* Metric & Dataframe polish */
    [data-testid="stDataFrame"] {{
        border: 1px solid {BORDER};
        border-radius: 10px;
        overflow: hidden;
    }}
    .section-title {{
        font-size: 1.2rem;
        font-weight: 700;
        color: {TEXT_LIGHT};
        margin: 0.4rem 0 0.75rem 0;
        display: flex;
        align-items: center;
        gap: 0.45rem;
    }}
    .small-mono {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.82rem;
        color: {TEXT_MUTED};
    }}
    .sidebar-brand {{
        background: linear-gradient(135deg, rgba(124,92,252,0.18), rgba(45,212,191,0.10));
        border: 1px solid {BORDER};
        border-radius: 12px;
        padding: 0.9rem 1rem;
        margin-bottom: 1rem;
    }}
    .sidebar-brand-title {{
        font-size: 1.05rem;
        font-weight: 800;
        color: {TEXT_LIGHT};
        margin: 0;
    }}
    .sidebar-brand-sub {{
        font-size: 0.76rem;
        color: {TEAL};
        margin: 0.2rem 0 0 0;
        font-weight: 600;
    }}
    .chip {{
        display: inline-block;
        background-color: rgba(45, 212, 191, 0.14);
        border: 1px solid rgba(45, 212, 191, 0.35);
        color: {TEAL};
        font-size: 0.76rem;
        font-weight: 600;
        padding: 0.18rem 0.6rem;
        border-radius: 999px;
        margin-right: 0.35rem;
        margin-bottom: 0.35rem;
    }}
    .chip.violet {{
        background-color: rgba(124, 92, 252, 0.16);
        border-color: rgba(124, 92, 252, 0.4);
        color: #C4B5FD;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached resource loaders
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_metrics() -> dict | None:
    if not METRICS_PATH.exists():
        return None
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@st.cache_resource(show_spinner=False)
def load_inference_bundle() -> tuple[keras.Model, np.ndarray, np.ndarray] | None:
    if not MODEL_PATH.exists() or not SCALER_PATH.exists():
        return None
    model = keras.models.load_model(MODEL_PATH)
    mean, std = load_scaler(SCALER_PATH)
    return model, mean, std


def get_sample_files(metrics: dict | None) -> list[dict]:
    if not SAMPLES_DIR.exists():
        return []
    manifest = metrics.get("sample_audio", []) if metrics else []
    valid = []
    for item in manifest:
        path = SAMPLES_DIR / item["file"]
        if path.exists():
            valid.append({**item, "path": path})
    if not valid:
        for wav in sorted(SAMPLES_DIR.glob("*.wav")):
            valid.append({"file": wav.name, "emotion": "Unknown", "actor": None, "path": wav})
    return valid


# ---------------------------------------------------------------------------
# Plotly figure helpers
# ---------------------------------------------------------------------------
def _apply_plotly_theme(fig: go.Figure, title: str = "", height: int = 340) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(color=TEXT_LIGHT, size=14), x=0.01),
        paper_bgcolor=CARD_BG,
        plot_bgcolor=CARD_BG,
        font=dict(color=TEXT_LIGHT, family="Inter, sans-serif", size=12),
        height=height,
        margin=dict(l=48, r=24, t=46 if title else 24, b=44),
        xaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER, linecolor=BORDER),
        yaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER, linecolor=BORDER),
        legend=dict(
            bgcolor="rgba(19, 28, 46, 0.85)",
            bordercolor=BORDER,
            borderwidth=1,
            font=dict(color=TEXT_LIGHT, size=11),
        ),
    )
    return fig


def plot_waveform(y: np.ndarray, sr: int) -> go.Figure:
    # Downsample solely for smooth browser rendering
    step = max(1, len(y) // 2500)
    y_disp = y[::step]
    t_disp = np.arange(len(y_disp)) * step / float(sr)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=t_disp,
            y=y_disp,
            mode="lines",
            line=dict(color=TEAL, width=1.4),
            fill="tozeroy",
            fillcolor="rgba(45, 212, 191, 0.14)",
            name="Amplitude",
            hovertemplate="Time: %{x:.2f} s<br>Amp: %{y:.3f}<extra></extra>",
        )
    )
    _apply_plotly_theme(fig, "Waveform (Mono, Resampled to 22.05 kHz)", height=250)
    fig.update_layout(xaxis_title="Time (seconds)", yaxis_title="Amplitude")
    return fig


def plot_mfcc_heatmap(matrix: np.ndarray, title: str, y_label: str) -> go.Figure:
    times = np.arange(matrix.shape[1]) * HOP_LENGTH / float(SAMPLE_RATE)
    coeffs = np.arange(1, matrix.shape[0] + 1)
    fig = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=times,
            y=coeffs,
            colorscale=[
                [0.0, "#0B1220"],
                [0.25, "#2E1A68"],
                [0.55, VIOLET],
                [0.82, TEAL],
                [1.0, "#CCFBF1"],
            ],
            colorbar=dict(
                tickfont=dict(color=TEXT_LIGHT, size=10),
                outlinecolor=BORDER,
                thickness=12,
            ),
            hovertemplate="Time: %{x:.2f} s<br>Coeff: %{y}<br>Value: %{z:.2f}<extra></extra>",
        )
    )
    _apply_plotly_theme(fig, title, height=290)
    fig.update_layout(xaxis_title="Time (seconds)", yaxis_title=y_label)
    return fig


def plot_probabilities(probs_dict: dict[str, float], predicted: str) -> go.Figure:
    items = sorted(probs_dict.items(), key=lambda kv: kv[1])
    labels = [k for k, _ in items]
    values = [v * 100.0 for _, v in items]
    colors = [TEAL if k == predicted else VIOLET for k in labels]
    opacities = [1.0 if k == predicted else 0.65 for k in labels]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker=dict(color=colors, opacity=opacities, line=dict(width=0)),
            text=[f"{v:.1f}%" for v in values],
            textposition="outside",
            textfont=dict(color=TEXT_LIGHT, size=11),
            hovertemplate="%{y}: %{x:.2f}%<extra></extra>",
        )
    )
    _apply_plotly_theme(fig, "Predicted Probability by Emotion", height=320)
    fig.update_layout(
        xaxis_title="Probability (%)",
        yaxis_title="",
        xaxis=dict(range=[0, max(100, max(values) * 1.18)], gridcolor=BORDER),
        margin=dict(l=88, r=42, t=44, b=40),
    )
    return fig


def plot_emotion_distribution(metrics: dict) -> go.Figure:
    dist_train = metrics["dataset"]["distribution_train"]
    dist_val = metrics["dataset"]["distribution_val"]
    dist_test = metrics["dataset"]["distribution_test"]
    emotions = metrics["dataset"]["emotions"]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(name="Train (16 actors)", x=emotions, y=[dist_train[e] for e in emotions], marker_color=VIOLET)
    )
    fig.add_trace(
        go.Bar(name="Val (4 actors)", x=emotions, y=[dist_val[e] for e in emotions], marker_color=TEAL)
    )
    fig.add_trace(
        go.Bar(name="Test (4 actors)", x=emotions, y=[dist_test[e] for e in emotions], marker_color=AMBER)
    )
    fig.update_layout(barmode="stack")
    _apply_plotly_theme(fig, "Clips per Emotion by Split", height=360)
    fig.update_layout(
        xaxis_title="Emotion Class",
        yaxis_title="Number of Audio Clips",
        legend=dict(orientation="h", yanchor="top", y=-0.25, xanchor="center", x=0.5),
        margin=dict(l=48, r=24, t=46, b=100),
    )
    return fig


def plot_model_comparison(models_data: dict) -> go.Figure:
    names = [models_data[k]["display_name"] for k in models_data]
    val_acc = [models_data[k]["val"]["accuracy"] * 100 for k in models_data]
    val_f1 = [models_data[k]["val"]["macro_f1"] * 100 for k in models_data]
    test_acc = [models_data[k]["test"]["accuracy"] * 100 for k in models_data]
    test_f1 = [models_data[k]["test"]["macro_f1"] * 100 for k in models_data]

    fig = go.Figure()
    fig.add_trace(go.Bar(name="Val Accuracy", x=names, y=val_acc, marker_color=VIOLET, text=[f"{v:.1f}%" for v in val_acc], textposition="outside"))
    fig.add_trace(go.Bar(name="Val Macro F1", x=names, y=val_f1, marker_color="#A78BFA", text=[f"{v:.1f}%" for v in val_f1], textposition="outside"))
    fig.add_trace(go.Bar(name="Test Accuracy", x=names, y=test_acc, marker_color=TEAL, text=[f"{v:.1f}%" for v in test_acc], textposition="outside"))
    fig.add_trace(go.Bar(name="Test Macro F1", x=names, y=test_f1, marker_color="#5EEAD4", text=[f"{v:.1f}%" for v in test_f1], textposition="outside"))
    fig.update_layout(barmode="group")
    _apply_plotly_theme(fig, "Validation (Model Selection) vs Held-Out Test Performance", height=370)
    fig.update_layout(
        yaxis_title="Score (%)",
        yaxis=dict(range=[0, 100], gridcolor=BORDER),
        legend=dict(orientation="h", yanchor="top", y=-0.25, xanchor="center", x=0.5),
        margin=dict(l=48, r=24, t=46, b=100),
    )
    return fig


def plot_confusion_matrix(cm: list[list[int]], title: str) -> go.Figure:
    mat = np.asarray(cm, dtype=np.int32)
    text_vals = [[str(v) for v in row] for row in mat]
    fig = go.Figure(
        data=go.Heatmap(
            z=mat,
            x=EMOTION_LABELS,
            y=EMOTION_LABELS,
            text=text_vals,
            texttemplate="%{text}",
            textfont=dict(size=12, color="#FFFFFF"),
            colorscale=[
                [0.0, "#0F172A"],
                [0.2, "#2B1E5E"],
                [0.55, VIOLET],
                [0.85, TEAL],
                [1.0, "#99F6E4"],
            ],
            colorbar=dict(tickfont=dict(color=TEXT_LIGHT), outlinecolor=BORDER, thickness=14),
            hovertemplate="True: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
        )
    )
    _apply_plotly_theme(fig, title, height=450)
    fig.update_layout(
        xaxis_title="Predicted Emotion",
        yaxis_title="True Emotion",
        yaxis=dict(autorange="reversed", gridcolor=BORDER),
        margin=dict(l=90, r=40, t=50, b=64),
    )
    return fig


def plot_history_curves(history: dict, model_display_name: str) -> tuple[go.Figure, go.Figure]:
    epochs = list(range(1, len(history["loss"]) + 1))

    fig_loss = go.Figure()
    fig_loss.add_trace(go.Scatter(x=epochs, y=history["loss"], mode="lines+markers", name="Train Loss", line=dict(color=VIOLET, width=2.2), marker=dict(size=4)))
    fig_loss.add_trace(go.Scatter(x=epochs, y=history["val_loss"], mode="lines+markers", name="Val Loss", line=dict(color=TEAL, width=2.2), marker=dict(size=4)))
    _apply_plotly_theme(fig_loss, f"{model_display_name} — Loss Curve", height=320)
    fig_loss.update_layout(xaxis_title="Epoch", yaxis_title="Cross-Entropy Loss")

    fig_acc = go.Figure()
    fig_acc.add_trace(go.Scatter(x=epochs, y=[v * 100 for v in history["accuracy"]], mode="lines+markers", name="Train Accuracy", line=dict(color=VIOLET, width=2.2), marker=dict(size=4)))
    fig_acc.add_trace(go.Scatter(x=epochs, y=[v * 100 for v in history["val_accuracy"]], mode="lines+markers", name="Val Accuracy", line=dict(color=TEAL, width=2.2), marker=dict(size=4)))
    _apply_plotly_theme(fig_acc, f"{model_display_name} — Accuracy Curve", height=320)
    fig_acc.update_layout(xaxis_title="Epoch", yaxis_title="Accuracy (%)", yaxis=dict(range=[0, 100], gridcolor=BORDER))

    return fig_loss, fig_acc


# ---------------------------------------------------------------------------
# Prediction execution
# ---------------------------------------------------------------------------
def run_prediction(
    raw_bytes: bytes,
    filename: str,
    model: keras.Model,
    mean: np.ndarray,
    std: np.ndarray,
    model_name: str,
) -> dict:
    """Validate audio, extract shared MFCC+Δ+ΔΔ features, and predict emotion."""
    audio = load_and_validate_audio(raw_bytes, trim_silence=True)
    features, components = extract_mfcc_features(
        audio.signal, audio.sample_rate, return_components=True
    )
    scaled = apply_scaler(features, mean, std)
    batch = np.expand_dims(scaled, axis=0)
    probs = model.predict(batch, verbose=0)[0].astype(float)

    # Normalize defensively for clean percentage display
    prob_sum = float(np.sum(probs))
    if prob_sum > 0:
        probs = probs / prob_sum

    order = np.argsort(probs)[::-1]
    top_idx = int(order[0])
    second_idx = int(order[1])
    pred_emotion = EMOTION_LABELS[top_idx]
    confidence = float(probs[top_idx])

    probs_dict = {EMOTION_LABELS[i]: float(probs[i]) for i in range(len(EMOTION_LABELS))}

    return {
        "filename": filename,
        "predicted_emotion": pred_emotion,
        "confidence": confidence,
        "second_emotion": EMOTION_LABELS[second_idx],
        "second_confidence": float(probs[second_idx]),
        "probabilities": probs_dict,
        "raw_signal": audio.raw_signal,
        "processed_signal": audio.signal,
        "sample_rate": audio.sample_rate,
        "original_duration": audio.original_duration,
        "original_sample_rate": audio.original_sample_rate,
        "original_channels": audio.original_channels,
        "notices": audio.notices,
        "components": components,
        "model_name": model_name,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    }


def build_result_csv(result: dict) -> bytes:
    row = {
        "timestamp_utc": result["timestamp_utc"],
        "filename": result["filename"],
        "model_used": result["model_name"],
        "predicted_emotion": result["predicted_emotion"],
        "confidence_pct": round(result["confidence"] * 100, 2),
        "runner_up_emotion": result["second_emotion"],
        "runner_up_pct": round(result["second_confidence"] * 100, 2),
        "original_duration_sec": round(result["original_duration"], 3),
        "original_sample_rate_hz": result["original_sample_rate"],
        "original_channels": result["original_channels"],
    }
    for label in EMOTION_LABELS:
        row[f"prob_{label.lower()}_pct"] = round(result["probabilities"][label] * 100, 2)
    return pd.DataFrame([row]).to_csv(index=False).encode("utf-8")


def kpi_html(label: str, value: str, sub: str, accent: str = "") -> str:
    cls = f"kpi-value {accent}".strip()
    return (
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="{cls}">{value}</div>'
        f'<div class="kpi-sub">{sub}</div>'
        f'</div>'
    )


# ---------------------------------------------------------------------------
# Page renderers
# ---------------------------------------------------------------------------
def render_overview(metrics: dict) -> None:
    best_key = metrics["selected_model_key"]
    best = metrics["models"][best_key]
    best_name = metrics["selected_model_name"]
    ds = metrics["dataset"]
    sp = metrics["split"]

    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-badge">CodeAlpha Internship • Task 2</div>
            <h1 class="hero-title">🎙️ Speech Emotion Recognition</h1>
            <p class="hero-subtitle">
                End-to-end deep learning system that identifies <strong>8 human emotions</strong> directly from
                speech audio using <strong>MFCC + Delta + Delta-Delta</strong> features and a strictly validated,
                actor-disjoint comparison of <strong>CNN</strong>, <strong>LSTM</strong>, and <strong>CNN + LSTM</strong>
                models trained on the real <strong>RAVDESS</strong> corpus.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            kpi_html("Best Model (Val Selected)", best_name, f"{best['parameters']:,} params • {best['model_size_mb']} MB", "accent-violet"),
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            kpi_html("Test Accuracy", f"{best['test']['accuracy']*100:.1f}%", f"Val Accuracy: {best['val']['accuracy']*100:.1f}%", "accent-teal"),
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            kpi_html("Test Macro F1", f"{best['test']['macro_f1']*100:.1f}%", f"Val Macro F1: {best['val']['macro_f1']*100:.1f}%", "accent-teal"),
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            kpi_html("RAVDESS Speech Clips", f"{ds['total_clips']:,}", f"{ds['total_actors']} actors • {len(ds['emotions'])} emotions"),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.9rem;'></div>", unsafe_allow_html=True)

    left, right = st.columns([1.45, 1])
    with left:
        st.plotly_chart(plot_emotion_distribution(metrics), use_container_width=True)
    with right:
        st.markdown(
            f"""
            <div class="info-card">
                <h4>⚙️ Engineering Pipeline Highlights</h4>
                <ul>
                    <li><strong>Zero Data Leakage:</strong> Split strictly by actor — 16 Train (Actors 01–16), 4 Val (17–20), 4 Test (21–24). No actor appears in two splits.</li>
                    <li><strong>Train-Only Augmentation:</strong> Gaussian noise, pitch shift, and time stretch expand training clips from <strong>{sp['train_original_clips']:,}</strong> to <strong>{sp['train_augmented_clips']:,}</strong>. Val & Test stay untouched.</li>
                    <li><strong>Shared Preprocessing:</strong> <code>src/features.py</code> extracts 40 MFCC + 40 Δ + 40 ΔΔ ({metrics['features']['max_frames']}×{metrics['features']['n_channels']}) identically for training and inference.</li>
                    <li><strong>Fair Selection:</strong> Scaler fit on train only. Best architecture chosen strictly on <em>validation</em> Macro F1 before reporting test results.</li>
                    <li><strong>Regularization:</strong> Dropout, batch normalization, class weights (for smaller Neutral class), early stopping, and fixed seed <code>{metrics['seed']}</code>.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-title">🎯 Supported Emotions (RAVDESS)</div>', unsafe_allow_html=True)
    cols = st.columns(4)
    for idx, emo in enumerate(EMOTION_LABELS):
        meta = EMOTION_META[emo]
        count = ds["distribution_total"].get(emo, 0)
        with cols[idx % 4]:
            st.markdown(
                f"""
                <div class="info-card" style="padding:0.95rem 1.05rem; margin-bottom:0.75rem;">
                    <div style="font-size:1.15rem; font-weight:700; color:{meta['color']};">{meta['icon']} {emo}</div>
                    <div style="font-size:0.78rem; color:{TEXT_MUTED}; margin:0.15rem 0 0.35rem 0;">{count} original clips</div>
                    <div style="font-size:0.83rem; color:#CBD5E1; line-height:1.45;">{meta['desc']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_predict(metrics: dict, bundle: tuple[keras.Model, np.ndarray, np.ndarray] | None) -> None:
    st.markdown(
        """
        <div class="hero-card" style="padding:1.2rem 1.5rem;">
            <div class="hero-badge">Real-Time Inference</div>
            <h1 class="hero-title" style="font-size:1.55rem;">🔍 Analyze Speech Emotion</h1>
            <p class="hero-subtitle">
                Upload a WAV audio file, record directly from your microphone, or test a real unseen-actor
                sample clip from the held-out RAVDESS test set.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if bundle is None:
        st.error(
            "Trained model artifacts (`models/best_model.keras` or `models/scaler.npz`) were not found. "
            "Please run `python src/train.py` first."
        )
        return

    model, mean, std = bundle
    model_name = metrics["selected_model_name"]
    samples = get_sample_files(metrics)

    # Initialize session state cleanly
    for key, default in [
        ("active_audio_bytes", None),
        ("active_audio_name", None),
        ("active_audio_source", None),
        ("active_audio_sig", None),
        ("last_upload_sig", None),
        ("last_mic_sig", None),
        ("active_sample_meta", None),
        ("sample_index", 0),
        ("last_prediction", None),
        ("last_error", None),
        ("widget_reset", 0),
    ]:
        if key not in st.session_state:
            st.session_state[key] = default

    # Input row: Upload WAV or Record Microphone
    in_col1, in_col2 = st.columns(2)
    with in_col1:
        st.markdown('<div class="section-title">📁 Upload WAV File</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader(
            "Upload a WAV file (mono or stereo, 0.25–120 s, max 20 MB)",
            type=None,
            key=f"uploader_{st.session_state['widget_reset']}",
            help="Supports uncompressed PCM/float WAV recordings. Invalid files are handled safely.",
        )
    with in_col2:
        st.markdown('<div class="section-title">🎤 Record Microphone</div>', unsafe_allow_html=True)
        recorded = st.audio_input(
            "Click the microphone to record a short phrase (2–5 s recommended)",
            key=f"mic_{st.session_state['widget_reset']}",
        )

    # Detect ONLY genuinely new uploaded or recorded audio (so switching to a
    # sample clip doesn't get overwritten by a previously populated widget)
    incoming = None
    if recorded is not None:
        rec_bytes = recorded.getvalue()
        rec_sig = ("mic", hashlib.md5(rec_bytes).hexdigest(), len(rec_bytes))
        if rec_sig != st.session_state["last_mic_sig"]:
            st.session_state["last_mic_sig"] = rec_sig
            incoming = (rec_bytes, "microphone_recording.wav", "mic", rec_sig)
    if uploaded is not None:
        up_bytes = uploaded.getvalue()
        up_sig = ("upload", uploaded.name, hashlib.md5(up_bytes).hexdigest(), len(up_bytes))
        if up_sig != st.session_state["last_upload_sig"]:
            st.session_state["last_upload_sig"] = up_sig
            incoming = (up_bytes, uploaded.name, "upload", up_sig)

    if incoming is not None:
        raw_b, name, src, sig = incoming
        st.session_state["active_audio_bytes"] = raw_b
        st.session_state["active_audio_name"] = name
        st.session_state["active_audio_source"] = src
        st.session_state["active_audio_sig"] = sig
        st.session_state["active_sample_meta"] = None
        st.session_state["last_prediction"] = None
        st.session_state["last_error"] = None

    # Action buttons row
    st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)
    b1, b2, b3, b4 = st.columns(4)

    with b1:
        analyze_clicked = st.button("⚡ Analyze", type="primary", use_container_width=True)
    with b2:
        sample_clicked = st.button("🎧 Try sample audio", use_container_width=True, disabled=len(samples) == 0)
    with b3:
        clear_clicked = st.button("🧹 Clear", use_container_width=True)
    with b4:
        pred_ready = st.session_state["last_prediction"] is not None
        if pred_ready:
            csv_bytes = build_result_csv(st.session_state["last_prediction"])
            safe_stem = Path(st.session_state["last_prediction"]["filename"]).stem.replace(" ", "_")
            st.download_button(
                "📥 Download result (CSV)",
                data=csv_bytes,
                file_name=f"emotion_result_{safe_stem}.csv",
                mime="text/csv",
                use_container_width=True,
            )
        else:
            st.download_button(
                "📥 Download result (CSV)",
                data=b"",
                file_name="emotion_result.csv",
                mime="text/csv",
                disabled=True,
                use_container_width=True,
            )

    # Handle Clear
    if clear_clicked:
        st.session_state["active_audio_bytes"] = None
        st.session_state["active_audio_name"] = None
        st.session_state["active_audio_source"] = None
        st.session_state["active_audio_sig"] = None
        st.session_state["last_upload_sig"] = None
        st.session_state["last_mic_sig"] = None
        st.session_state["active_sample_meta"] = None
        st.session_state["last_prediction"] = None
        st.session_state["last_error"] = None
        st.session_state["widget_reset"] += 1
        st.rerun()

    # Handle Try sample audio (cycles through real unseen test-actor WAV clips)
    if sample_clicked and samples:
        idx = st.session_state["sample_index"] % len(samples)
        chosen = samples[idx]
        st.session_state["sample_index"] = (idx + 1) % len(samples)
        raw_b = chosen["path"].read_bytes()
        st.session_state["active_audio_bytes"] = raw_b
        st.session_state["active_audio_name"] = chosen["file"]
        st.session_state["active_audio_source"] = "sample"
        st.session_state["active_audio_sig"] = ("sample", chosen["file"])
        st.session_state["active_sample_meta"] = chosen
        st.session_state["last_error"] = None
        try:
            with st.spinner("Analyzing real unseen-actor sample..."):
                st.session_state["last_prediction"] = run_prediction(
                    raw_b, chosen["file"], model, mean, std, model_name
                )
        except AudioValidationError as exc:
            st.session_state["last_prediction"] = None
            st.session_state["last_error"] = str(exc)
        except Exception as exc:
            st.session_state["last_prediction"] = None
            st.session_state["last_error"] = f"Unexpected error while analyzing audio: {exc}"
        st.rerun()

    # Handle Analyze button click
    if analyze_clicked:
        raw_b = st.session_state["active_audio_bytes"]
        name = st.session_state["active_audio_name"] or "audio.wav"
        if raw_b is None:
            st.session_state["last_prediction"] = None
            st.session_state["last_error"] = (
                "No audio loaded yet. Please upload a WAV file, record from your microphone, "
                "or click 'Try sample audio'."
            )
        else:
            st.session_state["last_error"] = None
            try:
                with st.spinner("Extracting MFCC + Δ + ΔΔ features and predicting emotion..."):
                    st.session_state["last_prediction"] = run_prediction(
                        raw_b, name, model, mean, std, model_name
                    )
            except AudioValidationError as exc:
                st.session_state["last_prediction"] = None
                st.session_state["last_error"] = str(exc)
            except Exception as exc:
                st.session_state["last_prediction"] = None
                st.session_state["last_error"] = (
                    "Something went wrong while reading this file. Please ensure it is a valid WAV recording."
                )

    # Status / error feedback
    if st.session_state["last_error"]:
        st.error(f"⚠️ {st.session_state['last_error']}")

    # Show loaded audio player if available
    active_bytes = st.session_state["active_audio_bytes"]
    if active_bytes is not None:
        meta = st.session_state["active_sample_meta"]
        label_extra = ""
        if meta and meta.get("emotion") != "Unknown":
            label_extra = f" • Ground Truth (unseen Test Actor {meta['actor']:02d}, {meta['gender']}): **{meta['emotion']}**"
        st.markdown(
            f'<div class="small-mono" style="margin-top:0.5rem; margin-bottom:0.25rem;">'
            f'Loaded: <strong>{st.session_state["active_audio_name"]}</strong> '
            f'({len(active_bytes) / 1024:.1f} KB)</div>',
            unsafe_allow_html=True,
        )
        if label_extra:
            st.info(f"🎧 Real RAVDESS test sample{label_extra}")
        # Only feed audio player bytes that aren't obviously empty/broken
        if len(active_bytes) > 0 and st.session_state["last_error"] is None:
            try:
                st.audio(active_bytes, format="audio/wav")
            except Exception:
                pass
    else:
        st.markdown(
            """
            <div class="info-card" style="margin-top:0.9rem; text-align:center; padding:2rem 1.2rem;">
                <div style="font-size:2rem; margin-bottom:0.4rem;">🎧</div>
                <h4 style="margin-bottom:0.35rem;">Ready to analyze speech</h4>
                <p style="margin:0;">
                    Upload a WAV recording, record your voice above, or click <strong>Try sample audio</strong>
                    to test a real unseen-actor clip from RAVDESS.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    result = st.session_state["last_prediction"]
    if result is None:
        if not st.session_state["last_error"]:
            st.info("Audio loaded. Click **⚡ Analyze** to extract MFCC features and predict the emotion.")
        return

    # Notices (e.g., stereo converted, long clip trimmed, short clip padded)
    for notice in result["notices"]:
        st.warning(f"ℹ️ {notice}")

    # Results dashboard
    st.markdown("<div style='height:0.4rem;'></div>", unsafe_allow_html=True)
    res_left, res_right = st.columns([1, 1.35])

    with res_left:
        emo = result["predicted_emotion"]
        meta = EMOTION_META[emo]
        st.markdown(
            f"""
            <div class="pred-card">
                <div class="pred-label">Predicted Emotion ({result['model_name']})</div>
                <div class="pred-emotion" style="color:{meta['color']};">{meta['icon']} {emo}</div>
                <div class="pred-conf">{result['confidence']*100:.1f}% confidence</div>
                <div class="pred-desc">{meta['desc']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        m1, m2, m3 = st.columns(3)
        with m1:
            st.markdown(kpi_html("Duration", f"{result['original_duration']:.2f} s", f"Analyzed: {DURATION_SEC:.0f} s"), unsafe_allow_html=True)
        with m2:
            ch_text = "Mono" if result["original_channels"] == 1 else f"{result['original_channels']} ch → Mono"
            st.markdown(kpi_html("Channels", ch_text, f"{result['original_sample_rate']:,} Hz"), unsafe_allow_html=True)
        with m3:
            st.markdown(kpi_html("Runner-up", result["second_emotion"], f"{result['second_confidence']*100:.1f}%"), unsafe_allow_html=True)

    with res_right:
        st.plotly_chart(plot_probabilities(result["probabilities"], emo), use_container_width=True)

    # Waveform & MFCC heatmaps
    st.markdown('<div class="section-title">📊 Acoustic Signal Analysis</div>', unsafe_allow_html=True)
    st.plotly_chart(plot_waveform(result["raw_signal"], result["sample_rate"]), use_container_width=True)

    tab_mfcc, tab_delta, tab_delta2 = st.tabs(["MFCC (40)", "Delta / Velocity (Δ)", "Delta-Delta / Acceleration (ΔΔ)"])
    with tab_mfcc:
        st.plotly_chart(
            plot_mfcc_heatmap(result["components"]["mfcc"], "MFCC Heatmap (40 Cepstral Coefficients × 173 Frames)", "MFCC Index"),
            use_container_width=True,
        )
    with tab_delta:
        st.plotly_chart(
            plot_mfcc_heatmap(result["components"]["delta"], "First-Order Delta (Δ MFCC) — Rate of Spectral Change", "Delta Index"),
            use_container_width=True,
        )
    with tab_delta2:
        st.plotly_chart(
            plot_mfcc_heatmap(result["components"]["delta2"], "Second-Order Delta-Delta (ΔΔ MFCC) — Spectral Acceleration", "Delta-Delta Index"),
            use_container_width=True,
        )


def render_performance(metrics: dict) -> None:
    st.markdown(
        """
        <div class="hero-card" style="padding:1.2rem 1.5rem;">
            <div class="hero-badge">Rigorous Evaluation</div>
            <h1 class="hero-title" style="font-size:1.55rem;">📈 Model Performance & Comparison</h1>
            <p class="hero-subtitle">
                All numbers below are genuine outputs from <code>src/train.py</code> on the actor-disjoint RAVDESS split.
                The winning architecture was chosen strictly using the <strong>validation set</strong>
                (Actors 17–20) before inspecting held-out <strong>test set</strong> scores (Actors 21–24).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    models_data = metrics["models"]
    best_key = metrics["selected_model_key"]
    best = models_data[best_key]

    # Top KPI summary for selected model on TEST set
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(kpi_html("Selected Model", best["display_name"], f"Best Val Macro F1: {best['val']['macro_f1']*100:.1f}%", "accent-violet"), unsafe_allow_html=True)
    with c2:
        st.markdown(kpi_html("Test Accuracy", f"{best['test']['accuracy']*100:.2f}%", f"{metrics['split']['test_clips']} unseen clips", "accent-teal"), unsafe_allow_html=True)
    with c3:
        st.markdown(kpi_html("Test Macro F1", f"{best['test']['macro_f1']*100:.2f}%", f"Weighted F1: {best['test']['weighted_f1']*100:.2f}%", "accent-teal"), unsafe_allow_html=True)
    with c4:
        st.markdown(kpi_html("Macro Precision / Recall", f"{best['test']['macro_precision']*100:.1f}% / {best['test']['macro_recall']*100:.1f}%", f"Seed {metrics['seed']} • TF {metrics['tensorflow_version']}"), unsafe_allow_html=True)

    # Model Comparison Table
    st.markdown('<div class="section-title">⚖️ Architecture Comparison (CNN vs LSTM vs CNN + LSTM)</div>', unsafe_allow_html=True)
    rows = []
    for key, info in models_data.items():
        rows.append(
            {
                "Model": f"⭐ {info['display_name']} (Selected)" if key == best_key else info["display_name"],
                "Val Acc (%)": round(info["val"]["accuracy"] * 100, 2),
                "Val Macro F1 (%)": round(info["val"]["macro_f1"] * 100, 2),
                "Val Loss": round(info["val"]["loss"], 4),
                "Test Acc (%)": round(info["test"]["accuracy"] * 100, 2),
                "Test Macro F1 (%)": round(info["test"]["macro_f1"] * 100, 2),
                "Test Precision (%)": round(info["test"]["macro_precision"] * 100, 2),
                "Test Recall (%)": round(info["test"]["macro_recall"] * 100, 2),
                "Params": f"{info['parameters']:,}",
                "Size (MB)": info["model_size_mb"],
                "Epochs Run": info["epochs_run"],
                "Train Time (s)": round(info["train_seconds"], 1),
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.plotly_chart(plot_model_comparison(models_data), use_container_width=True)

    # Confusion Matrix & Per-class Metrics
    col_cm, col_cls = st.columns([1.15, 1])
    with col_cm:
        st.markdown('<div class="section-title">🧩 Confusion Matrix (Test Set)</div>', unsafe_allow_html=True)
        model_options = {info["display_name"]: key for key, info in models_data.items()}
        cm_choice = st.selectbox(
            "Select model for confusion matrix & per-class metrics:",
            options=list(model_options.keys()),
            index=list(model_options.keys()).index(best["display_name"]),
        )
        cm_key = model_options[cm_choice]
        cm_info = models_data[cm_key]
        st.plotly_chart(
            plot_confusion_matrix(
                cm_info["test"]["confusion_matrix"],
                f"{cm_choice} — Test Confusion Matrix (Acc: {cm_info['test']['accuracy']*100:.1f}%)",
            ),
            use_container_width=True,
        )

    with col_cls:
        st.markdown('<div class="section-title">📋 Per-Class Test Metrics</div>', unsafe_allow_html=True)
        pc = cm_info["test"]["per_class"]
        pc_rows = [
            {
                "Emotion": f"{EMOTION_META[e]['icon']} {e}",
                "Precision (%)": round(pc[e]["precision"] * 100, 2),
                "Recall (%)": round(pc[e]["recall"] * 100, 2),
                "F1-Score (%)": round(pc[e]["f1"] * 100, 2),
                "Support": pc[e]["support"],
            }
            for e in EMOTION_LABELS
        ]
        pc_rows.append(
            {
                "Emotion": "Macro Average",
                "Precision (%)": round(cm_info["test"]["macro_precision"] * 100, 2),
                "Recall (%)": round(cm_info["test"]["macro_recall"] * 100, 2),
                "F1-Score (%)": round(cm_info["test"]["macro_f1"] * 100, 2),
                "Support": metrics["split"]["test_clips"],
            }
        )
        st.dataframe(pd.DataFrame(pc_rows), use_container_width=True, hide_index=True, height=380)
        st.caption(
            f"Evaluated strictly on held-out Test Actors {metrics['split']['test_actors']} "
            f"({metrics['split']['test_clips']} unaugmented recordings)."
        )

    # Training Curves
    st.markdown('<div class="section-title">📉 Training & Validation Curves</div>', unsafe_allow_html=True)
    curve_choice = st.radio(
        "Choose architecture:",
        options=list(model_options.keys()),
        index=list(model_options.keys()).index(best["display_name"]),
        horizontal=True,
    )
    curve_info = models_data[model_options[curve_choice]]
    fig_loss, fig_acc = plot_history_curves(curve_info["history"], curve_choice)
    c_l, c_a = st.columns(2)
    with c_l:
        st.plotly_chart(fig_loss, use_container_width=True)
    with c_a:
        st.plotly_chart(fig_acc, use_container_width=True)
    st.caption(
        f"Best validation loss achieved at epoch **{curve_info['best_val_epoch']}** "
        f"(total epochs run: **{curve_info['epochs_run']}**, early stopping patience: "
        f"**{metrics['training_config']['early_stopping_patience']}**)."
    )


def render_about(metrics: dict) -> None:
    ds = metrics["dataset"]
    sp = metrics["split"]
    ft = metrics["features"]

    st.markdown(
        """
        <div class="hero-card" style="padding:1.2rem 1.5rem;">
            <div class="hero-badge">Documentation & Attribution</div>
            <h1 class="hero-title" style="font-size:1.55rem;">ℹ️ About This Project</h1>
            <p class="hero-subtitle">
                Dataset details, methodology, honest real-world limitations, and official RAVDESS attribution.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            f"""
            <div class="info-card">
                <h3>📂 Dataset: RAVDESS (Speech Only)</h3>
                <p>
                    The <strong>Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS)</strong>
                    contains studio-recorded speech from <strong>24 professional actors</strong> (12 female, 12 male)
                    vocalizing two lexically matched statements in a neutral North American accent across
                    <strong>8 emotions</strong>: neutral, calm, happy, sad, angry, fearful, disgust, and surprised.
                </p>
                <ul>
                    <li><strong>Archive used:</strong> <code>Audio_Speech_Actors_01-24.zip</code> (1,440 WAV files)</li>
                    <li><strong>Class balance:</strong> Neutral has 96 clips (normal intensity only); the other 7 emotions have 192 clips each (normal + strong intensity).</li>
                    <li><strong>Actor-disjoint split:</strong></li>
                    <ul>
                        <li>Train (16 actors, 8M/8F): <code>{sp['train_actors']}</code> → {sp['train_original_clips']} clips ({sp['train_augmented_clips']} after train-only augmentation)</li>
                        <li>Validation (4 actors, 2M/2F): <code>{sp['val_actors']}</code> → {sp['val_clips']} clips (unaugmented)</li>
                        <li>Test (4 actors, 2M/2F): <code>{sp['test_actors']}</code> → {sp['test_clips']} clips (unaugmented)</li>
                    </ul>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            f"""
            <div class="info-card">
                <h3>🧠 Methodology & Architecture</h3>
                <ul>
                    <li><strong>Shared Audio Module (<code>src/features.py</code>):</strong> Reads WAV safely, converts stereo to mono, checks silence before normalization, trims leading/trailing silence, resamples to <code>{ft['sample_rate']:,} Hz</code>, pads/crops to <code>{ft['duration_sec']:.1f} s</code> (selecting the most active energy window for longer audio), and peak-normalizes.</li>
                    <li><strong>Features:</strong> <code>{ft['n_mfcc']}</code> MFCCs + <code>{ft['n_mfcc']}</code> first-order deltas (Δ) + <code>{ft['n_mfcc']}</code> second-order deltas (ΔΔ) → shape <code>({ft['max_frames']}, {ft['n_channels']})</code>.</li>
                    <li><strong>Train-only Augmentation:</strong> Gaussian noise (18–28 dB SNR), pitch shift (±1.0–2.5 semitones), and time stretch (0.88–0.94× or 1.06–1.14×).</li>
                    <li><strong>Leakage-Free Scaling:</strong> Per-channel mean/std computed strictly on the training set and saved in <code>models/scaler.npz</code>.</li>
                    <li><strong>Models Compared:</strong> 2D CNN, stacked Bidirectional LSTM, and hybrid 1D-CNN + BiLSTM using dropout, batch normalization, balanced class weights, ReduceLROnPlateau, EarlyStopping, and fixed seed <code>{metrics['seed']}</code>.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="info-card">
            <h3>⚠️ Honest Limitations</h3>
            <ul>
                <li><strong>Acted studio speech vs. natural emotion:</strong> RAVDESS features theatrical, clean studio recordings. Spontaneous real-world speech (calls, noisy rooms, subtle emotions) is harder and typically yields lower accuracy.</li>
                <li><strong>Language & accent scope:</strong> All 24 actors speak English with a North American accent. Cross-lingual or differently accented speech may reduce confidence and accuracy.</li>
                <li><strong>Single-speaker, short utterances:</strong> Performance assumes one speaker talking for roughly 2–5 seconds; overlapping voices, music, or heavy background noise degrade predictions.</li>
                <li><strong>Small test cohort:</strong> Only 4 actors (240 clips) are in the held-out test set, so individual speaker traits can noticeably shift accuracy (expected variance on speaker-independent SER).</li>
                <li><strong>Neutral class size:</strong> Neutral has half as many recordings as other emotions; balanced class weights help, though Neutral/Calm confusion remains a classic RAVDESS challenge.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="info-card">
            <h3>📜 Dataset Credit, Citation & License</h3>
            <p>
                <strong>RAVDESS Citation:</strong> Livingstone SR, Russo FA (2018).
                <em>The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS): A dynamic, multimodal set of
                facial and vocal expressions in North American English.</em> PLoS ONE 13(5): e0196391.
                <a href="https://doi.org/10.1371/journal.pone.0196391" target="_blank" style="color:#2DD4BF;">https://doi.org/10.1371/journal.pone.0196391</a>
            </p>
            <p>
                <strong>Official Zenodo Archive:</strong>
                <a href="https://zenodo.org/records/1188976" target="_blank" style="color:#2DD4BF;">https://zenodo.org/records/1188976</a>
                (DOI: <code>10.5281/zenodo.1188976</code>)
            </p>
            <p>
                <strong>License:</strong> Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International
                (<strong>CC BY-NC-SA 4.0</strong>). Raw dataset files are excluded from this GitHub repository;
                only model weights, metrics, and small sample test WAV clips are bundled for demonstration.
            </p>
            <div style="margin-top:0.65rem;">
                <span class="chip violet">TensorFlow / Keras</span>
                <span class="chip">librosa</span>
                <span class="chip violet">Streamlit</span>
                <span class="chip">Plotly</span>
                <span class="chip violet">scikit-learn</span>
                <span class="chip">RAVDESS</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Sidebar & App Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    metrics = load_metrics()
    bundle = load_inference_bundle()

    with st.sidebar:
        st.markdown(
            '''<style>
            section[data-testid="stSidebar"] div[role="radiogroup"] { gap: 0.4rem; }
            section[data-testid="stSidebar"] div[role="radiogroup"] label {
                width: 100%; margin: 0; padding: 0.6rem 0.8rem;
                border: 1px solid #24324D; border-radius: 10px; background: #131C2E;
            }
            section[data-testid="stSidebar"] div[role="radiogroup"] label:hover { border-color: #7C5CFC; }
            section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
                border-color: #7C5CFC; background: rgba(124, 92, 252, 0.25);
            }
            </style>''',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="sidebar-brand">'
            '<p class="sidebar-brand-title">🎙️ Emotion AI</p>'
            '<p class="sidebar-brand-sub">CodeAlpha ML • Task 2</p>'
            '</div>',
            unsafe_allow_html=True,
        )

        icons = {"Overview": "🏠", "Predict": "🔍", "Model Performance": "📈", "About": "ℹ️"}
        page = st.radio(
            "Navigation",
            options=list(icons),
            format_func=lambda name: f"{icons[name]}  {name}",
            label_visibility="collapsed",
        )

        if metrics:
            best = metrics["models"][metrics["selected_model_key"]]
            st.markdown(
                '<div class="info-card" style="margin-top:1.2rem; font-size:0.82rem; line-height:1.9;">'
                f'<b>Model:</b> {metrics["selected_model_name"]}<br>'
                f'<b>Test Accuracy:</b> {best["test"]["accuracy"]*100:.1f}%<br>'
                f'<b>Test Macro F1:</b> {best["test"]["macro_f1"]*100:.1f}%<br>'
                '<b>Dataset:</b> RAVDESS'
                '</div>',
                unsafe_allow_html=True,
            )

    if metrics is None:
        st.error(
            "`models/metrics.json` not found. Please run `python src/train.py` after downloading RAVDESS."
        )
        return

    if page == "Overview":
        render_overview(metrics)
    elif page == "Predict":
        render_predict(metrics, bundle)
    elif page == "Model Performance":
        render_performance(metrics)
    elif page == "About":
        render_about(metrics)


if __name__ == "__main__":
    main()

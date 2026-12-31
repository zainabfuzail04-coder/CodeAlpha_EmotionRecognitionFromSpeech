"""Train and compare CNN, LSTM, and CNN+LSTM models on real RAVDESS speech audio.

Strict ML hygiene:
- Actor-disjoint split: 16 train / 4 validation / 4 test actors (gender-balanced).
- Augmentation (noise, pitch shift, time stretch) applied ONLY to training data.
- Feature standardization (mean/std) fit ONLY on the training set.
- Early stopping, dropout, class weights, and fixed random seeds.
- Best model chosen strictly using the VALIDATION set (never the test set).
- Test metrics, per-class precision/recall/F1, confusion matrix, and training
  curves are saved to ``models/`` as real artifacts.
"""

from __future__ import annotations

import json
import os
import random
import shutil
import time
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

# Deterministic settings BEFORE importing TensorFlow
SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras
from tensorflow.keras import layers

# Allow running both as `python src/train.py` and `python -m src.train`
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import (
    EMOTION_LABELS,
    MAX_FRAMES,
    NUM_CHANNELS,
    NUM_CLASSES,
    SAMPLE_RATE,
    apply_scaler,
    augment_noise,
    augment_pitch_shift,
    augment_time_stretch,
    extract_mfcc_features,
    fit_scaler,
    load_and_validate_audio,
    pad_or_crop,
    parse_ravdess_filename,
    save_scaler,
)

# ---------------------------------------------------------------------------
# Paths and fixed actor-disjoint split (12 male odd, 12 female even)
# ---------------------------------------------------------------------------
RAW_DIR = PROJECT_ROOT / "data" / "raw"
ZIP_PATH = RAW_DIR / "Audio_Speech_Actors_01-24.zip"
EXTRACT_DIR = RAW_DIR / "ravdess_speech"
MODELS_DIR = PROJECT_ROOT / "models"
SAMPLES_DIR = PROJECT_ROOT / "assets" / "samples"

TRAIN_ACTORS = list(range(1, 17))   # 16 actors: 8M, 8F (960 original clips)
VAL_ACTORS = [17, 18, 19, 20]       # 4 actors:  2M, 2F (240 clips)
TEST_ACTORS = [21, 22, 23, 24]      # 4 actors:  2M, 2F (240 clips)

# Dark theme palette for saved Matplotlib figures
BG_COLOR = "#0B1220"
CARD_COLOR = "#131C2E"
ACCENT_VIOLET = "#7C5CFC"
ACCENT_TEAL = "#2DD4BF"
ACCENT_AMBER = "#F59E0B"
TEXT_COLOR = "#E6EDF7"
MUTED_COLOR = "#94A3B8"
GRID_COLOR = "#24324D"

BATCH_SIZE = 32
MAX_EPOCHS = 65
PATIENCE = 12


def set_seeds(seed: int = SEED) -> None:
    """Fix random seeds across Python, NumPy, and TensorFlow."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


# ---------------------------------------------------------------------------
# Dataset preparation
# ---------------------------------------------------------------------------
def ensure_ravdess_extracted() -> Path:
    """Extract RAVDESS Audio_Speech_Actors_01-24.zip if not already extracted."""
    wav_files = list(EXTRACT_DIR.rglob("*.wav")) if EXTRACT_DIR.exists() else []
    if len(wav_files) >= 1440:
        return EXTRACT_DIR

    if not ZIP_PATH.exists():
        raise FileNotFoundError(
            f"RAVDESS archive not found at {ZIP_PATH}. "
            "Please download Audio_Speech_Actors_01-24.zip from "
            "https://zenodo.org/records/1188976 and place it in data/raw/."
        )

    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Extracting {ZIP_PATH.name} to {EXTRACT_DIR} ...")
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(EXTRACT_DIR)
    return EXTRACT_DIR


def load_metadata(data_dir: Path) -> list[dict]:
    """Scan extracted RAVDESS directory and parse valid audio-only speech clips."""
    records: list[dict] = []
    for wav_path in sorted(data_dir.rglob("*.wav")):
        meta = parse_ravdess_filename(wav_path)
        if meta is not None:
            records.append(meta)

    if len(records) == 0:
        raise RuntimeError(f"No valid RAVDESS speech WAV files found in {data_dir}.")

    actors = sorted({int(r["actor"]) for r in records})
    print(
        f"Discovered {len(records)} RAVDESS speech clips across {len(actors)} actors "
        f"(emotions: {sorted({r['emotion'] for r in records})})."
    )
    return records


def split_by_actor(
    records: list[dict],
) -> tuple[list[dict], list[dict], list[dict]]:
    """Split metadata strictly by actor ID and assert zero overlap."""
    train = [r for r in records if int(r["actor"]) in TRAIN_ACTORS]
    val = [r for r in records if int(r["actor"]) in VAL_ACTORS]
    test = [r for r in records if int(r["actor"]) in TEST_ACTORS]

    s_train = {int(r["actor"]) for r in train}
    s_val = {int(r["actor"]) for r in val}
    s_test = {int(r["actor"]) for r in test}

    assert s_train.isdisjoint(s_val), "Leakage detected: actor in both train and val!"
    assert s_train.isdisjoint(s_test), "Leakage detected: actor in both train and test!"
    assert s_val.isdisjoint(s_test), "Leakage detected: actor in both val and test!"

    print(
        f"Actor-disjoint split -> Train: {len(train)} ({len(s_train)} actors) | "
        f"Val: {len(val)} ({len(s_val)} actors) | Test: {len(test)} ({len(s_test)} actors)"
    )
    return train, val, test


def export_sample_audio(test_records: list[dict]) -> list[dict]:
    """Copy real unseen-actor sample clips (one per selected emotion) to assets/samples/."""
    if SAMPLES_DIR.exists():
        for old in SAMPLES_DIR.glob("*.wav"):
            old.unlink()
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    target_emotions = ["Happy", "Angry", "Sad", "Fearful", "Surprised", "Calm", "Disgust", "Neutral"]
    exported: list[dict] = []
    for emotion in target_emotions:
        # Prefer strong intensity (2) when available so demo clips are expressive
        candidates = [
            r for r in test_records if r["emotion"] == emotion
        ]
        if not candidates:
            continue
        candidates.sort(key=lambda r: (-int(r["intensity"]), int(r["actor"])))
        chosen = candidates[0]
        dst_name = f"sample_{emotion.lower()}_actor{int(chosen['actor']):02d}.wav"
        dst_path = SAMPLES_DIR / dst_name
        shutil.copy2(chosen["path"], dst_path)
        exported.append(
            {
                "file": dst_name,
                "emotion": emotion,
                "actor": int(chosen["actor"]),
                "gender": chosen["gender"],
                "intensity": "Strong" if int(chosen["intensity"]) == 2 else "Normal",
                "original_filename": chosen["filename"],
            }
        )
    print(f"Exported {len(exported)} real unseen-actor sample clips to {SAMPLES_DIR}")
    return exported


# ---------------------------------------------------------------------------
# Feature extraction with train-only augmentation
# ---------------------------------------------------------------------------
def build_feature_arrays(
    train_records: list[dict],
    val_records: list[dict],
    test_records: list[dict],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Extract MFCC+Delta+Delta-Delta features; augment ONLY the training split."""
    rng = np.random.default_rng(SEED)

    x_train_list: list[np.ndarray] = []
    y_train_list: list[int] = []

    aug_counts = {"original": 0, "noise": 0, "pitch_shift": 0, "time_stretch": 0}

    print("Extracting training features (original + noise + pitch shift + time stretch) ...")
    t0 = time.time()
    for i, rec in enumerate(train_records, start=1):
        audio = load_and_validate_audio(rec["path"], trim_silence=True)
        base_sig = audio.signal
        label = int(rec["emotion_idx"])

        # 1. Original
        x_train_list.append(extract_mfcc_features(base_sig, SAMPLE_RATE))
        y_train_list.append(label)
        aug_counts["original"] += 1

        # 2. Gaussian noise
        noisy = pad_or_crop(augment_noise(base_sig, rng))
        x_train_list.append(extract_mfcc_features(noisy, SAMPLE_RATE))
        y_train_list.append(label)
        aug_counts["noise"] += 1

        # 3. Pitch shift
        pitched = pad_or_crop(augment_pitch_shift(base_sig, SAMPLE_RATE, rng))
        x_train_list.append(extract_mfcc_features(pitched, SAMPLE_RATE))
        y_train_list.append(label)
        aug_counts["pitch_shift"] += 1

        # 4. Time stretch
        stretched = pad_or_crop(augment_time_stretch(base_sig, rng))
        x_train_list.append(extract_mfcc_features(stretched, SAMPLE_RATE))
        y_train_list.append(label)
        aug_counts["time_stretch"] += 1

        if i % 160 == 0 or i == len(train_records):
            print(f"  Train progress: {i}/{len(train_records)} base clips ({time.time() - t0:.1f}s)")

    def _extract_clean(records: list[dict], split_name: str) -> tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        t_start = time.time()
        for rec in records:
            audio = load_and_validate_audio(rec["path"], trim_silence=True)
            xs.append(extract_mfcc_features(audio.signal, SAMPLE_RATE))
            ys.append(int(rec["emotion_idx"]))
        print(f"  {split_name} extracted: {len(xs)} unaugmented clips ({time.time() - t_start:.1f}s)")
        return np.stack(xs, axis=0), np.asarray(ys, dtype=np.int32)

    x_val, y_val = _extract_clean(val_records, "Validation")
    x_test, y_test = _extract_clean(test_records, "Test")

    x_train = np.stack(x_train_list, axis=0)
    y_train = np.asarray(y_train_list, dtype=np.int32)

    # Shuffle training set deterministically
    perm = rng.permutation(len(y_train))
    x_train = x_train[perm]
    y_train = y_train[perm]

    return x_train, y_train, x_val, y_val, x_test, y_test, aug_counts


# ---------------------------------------------------------------------------
# Model architectures (all accept identical input shape: (173, 120))
# ---------------------------------------------------------------------------
def build_cnn_model(input_shape: tuple[int, int] = (MAX_FRAMES, NUM_CHANNELS)) -> keras.Model:
    """2D CNN operating over the (time, MFCC+Δ+ΔΔ) spectro-temporal map."""
    inputs = keras.Input(shape=input_shape, name="mfcc_input")
    x = layers.Reshape((input_shape[0], input_shape[1], 1), name="add_channel")(inputs)

    x = layers.Conv2D(32, (3, 3), padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Conv2D(64, (3, 3), padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.30)(x)

    x = layers.Conv2D(128, (3, 3), padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.35)(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu", kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x = layers.Dropout(0.45)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax", name="emotion_probs")(x)

    model = keras.Model(inputs, outputs, name="CNN")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_lstm_model(input_shape: tuple[int, int] = (MAX_FRAMES, NUM_CHANNELS)) -> keras.Model:
    """Stacked Bidirectional LSTM over time-major MFCC+Δ+ΔΔ frames."""
    inputs = keras.Input(shape=input_shape, name="mfcc_input")
    x = layers.SpatialDropout1D(0.20)(inputs)
    x = layers.Bidirectional(layers.LSTM(96, return_sequences=True))(x)
    x = layers.Dropout(0.35)(x)
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=True))(x)
    x = layers.Dropout(0.35)(x)

    # Combine mean and max temporal pooling for richer utterance summary
    avg_pool = layers.GlobalAveragePooling1D()(x)
    max_pool = layers.GlobalMaxPooling1D()(x)
    x = layers.Concatenate()([avg_pool, max_pool])
    x = layers.BatchNormalization()(x)
    x = layers.Dense(96, activation="relu", kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x = layers.Dropout(0.40)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax", name="emotion_probs")(x)

    model = keras.Model(inputs, outputs, name="LSTM")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=8e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_cnn_lstm_model(input_shape: tuple[int, int] = (MAX_FRAMES, NUM_CHANNELS)) -> keras.Model:
    """Hybrid 1D-CNN + Bidirectional LSTM capturing local and long-range prosody."""
    inputs = keras.Input(shape=input_shape, name="mfcc_input")

    x = layers.Conv1D(64, kernel_size=5, padding="same", use_bias=False)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling1D(pool_size=2)(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Conv1D(128, kernel_size=3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling1D(pool_size=2)(x)
    x = layers.Dropout(0.30)(x)

    x = layers.Bidirectional(layers.LSTM(64, return_sequences=True))(x)
    x = layers.Dropout(0.35)(x)
    x = layers.Bidirectional(layers.LSTM(32, return_sequences=False))(x)
    x = layers.Dropout(0.35)(x)

    x = layers.Dense(96, activation="relu", kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x = layers.Dropout(0.40)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax", name="emotion_probs")(x)

    model = keras.Model(inputs, outputs, name="CNN_LSTM")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=8e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------
def evaluate_split(
    model: keras.Model, x: np.ndarray, y_true: np.ndarray
) -> dict:
    """Compute loss, accuracy, macro/weighted precision/recall/F1, per-class metrics, CM."""
    probs = model.predict(x, batch_size=BATCH_SIZE, verbose=0)
    y_pred = np.argmax(probs, axis=1)

    loss_val = float(
        -np.mean(np.log(np.clip(probs[np.arange(len(y_true)), y_true], 1e-7, 1.0)))
    )
    acc = float(accuracy_score(y_true, y_pred))
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    p_wt, r_wt, f1_wt, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    report = classification_report(
        y_true,
        y_pred,
        target_names=EMOTION_LABELS,
        output_dict=True,
        zero_division=0,
    )
    per_class = {
        label: {
            "precision": round(float(report[label]["precision"]), 4),
            "recall": round(float(report[label]["recall"]), 4),
            "f1": round(float(report[label]["f1-score"]), 4),
            "support": int(report[label]["support"]),
        }
        for label in EMOTION_LABELS
    }
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES))).tolist()

    return {
        "loss": round(loss_val, 4),
        "accuracy": round(acc, 4),
        "macro_precision": round(float(p_macro), 4),
        "macro_recall": round(float(r_macro), 4),
        "macro_f1": round(float(f1_macro), 4),
        "weighted_precision": round(float(p_wt), 4),
        "weighted_recall": round(float(r_wt), 4),
        "weighted_f1": round(float(f1_wt), 4),
        "per_class": per_class,
        "confusion_matrix": cm,
    }


# ---------------------------------------------------------------------------
# Visualization export (dark-navy theme matching Streamlit dashboard)
# ---------------------------------------------------------------------------
def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor(CARD_COLOR)
    ax.tick_params(colors=TEXT_COLOR, labelsize=9)
    ax.xaxis.label.set_color(TEXT_COLOR)
    ax.yaxis.label.set_color(TEXT_COLOR)
    ax.title.set_color(TEXT_COLOR)
    for spine in ax.spines.values():
        spine.set_color(GRID_COLOR)
    ax.grid(color=GRID_COLOR, linestyle="--", linewidth=0.6, alpha=0.7)


def save_training_curves_plot(histories: dict[str, dict], out_path: Path) -> None:
    """Save 2x3 panel figure showing Loss and Accuracy curves for all 3 models."""
    names = list(histories.keys())
    fig, axes = plt.subplots(2, len(names), figsize=(5.2 * len(names), 7.5), facecolor=BG_COLOR)
    for col, name in enumerate(names):
        hist = histories[name]
        epochs = list(range(1, len(hist["loss"]) + 1))

        ax_loss = axes[0, col]
        _style_ax(ax_loss)
        ax_loss.plot(epochs, hist["loss"], color=ACCENT_VIOLET, lw=2.0, label="Train Loss")
        ax_loss.plot(epochs, hist["val_loss"], color=ACCENT_TEAL, lw=2.0, label="Val Loss")
        ax_loss.set_title(f"{name} — Loss", fontsize=11, fontweight="bold")
        ax_loss.set_xlabel("Epoch")
        ax_loss.set_ylabel("Cross-Entropy Loss")
        ax_loss.legend(facecolor=CARD_COLOR, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR, fontsize=8)

        ax_acc = axes[1, col]
        _style_ax(ax_acc)
        ax_acc.plot(epochs, hist["accuracy"], color=ACCENT_VIOLET, lw=2.0, label="Train Acc")
        ax_acc.plot(epochs, hist["val_accuracy"], color=ACCENT_TEAL, lw=2.0, label="Val Acc")
        ax_acc.set_title(f"{name} — Accuracy", fontsize=11, fontweight="bold")
        ax_acc.set_xlabel("Epoch")
        ax_acc.set_ylabel("Accuracy")
        ax_acc.set_ylim(0.0, 1.0)
        ax_acc.legend(facecolor=CARD_COLOR, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR, fontsize=8)

    fig.suptitle(
        "Training vs Validation Curves (Actor-Disjoint RAVDESS Split)",
        color=TEXT_COLOR,
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=150, facecolor=BG_COLOR)
    plt.close(fig)


def save_confusion_matrix_plot(
    cm: list[list[int]], model_name: str, test_acc: float, out_path: Path
) -> None:
    """Save styled confusion matrix heatmap for the selected best model on test set."""
    mat = np.asarray(cm, dtype=np.int32)
    fig, ax = plt.subplots(figsize=(7.6, 6.4), facecolor=BG_COLOR)
    ax.set_facecolor(CARD_COLOR)

    im = ax.imshow(mat, cmap="magma", interpolation="nearest")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color=TEXT_COLOR)
    plt.setp(cbar.ax.get_yticklabels(), color=TEXT_COLOR)

    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(EMOTION_LABELS, rotation=30, ha="right", color=TEXT_COLOR, fontsize=9)
    ax.set_yticklabels(EMOTION_LABELS, color=TEXT_COLOR, fontsize=9)
    ax.set_xlabel("Predicted Emotion", color=TEXT_COLOR, fontsize=11)
    ax.set_ylabel("True Emotion", color=TEXT_COLOR, fontsize=11)
    ax.set_title(
        f"Test Confusion Matrix — {model_name} (Acc: {test_acc * 100:.1f}%)",
        color=TEXT_COLOR,
        fontsize=12,
        fontweight="bold",
        pad=12,
    )

    thresh = mat.max() / 2.0 if mat.size else 0
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            val = mat[i, j]
            text_c = "#0B1220" if val > thresh else TEXT_COLOR
            ax.text(j, i, str(val), ha="center", va="center", color=text_c, fontsize=9.5, fontweight="bold")

    for spine in ax.spines.values():
        spine.set_color(GRID_COLOR)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor=BG_COLOR)
    plt.close(fig)


def save_model_comparison_plot(model_results: dict[str, dict], out_path: Path) -> None:
    """Save grouped bar chart comparing CNN, LSTM, and CNN+LSTM on Val and Test."""
    names = list(model_results.keys())
    x = np.arange(len(names))
    w = 0.2

    val_acc = [model_results[n]["val"]["accuracy"] * 100 for n in names]
    val_f1 = [model_results[n]["val"]["macro_f1"] * 100 for n in names]
    test_acc = [model_results[n]["test"]["accuracy"] * 100 for n in names]
    test_f1 = [model_results[n]["test"]["macro_f1"] * 100 for n in names]

    fig, ax = plt.subplots(figsize=(8.4, 4.8), facecolor=BG_COLOR)
    _style_ax(ax)

    b1 = ax.bar(x - 1.5 * w, val_acc, w, label="Val Accuracy", color=ACCENT_VIOLET)
    b2 = ax.bar(x - 0.5 * w, val_f1, w, label="Val Macro F1", color="#9F85FF")
    b3 = ax.bar(x + 0.5 * w, test_acc, w, label="Test Accuracy", color=ACCENT_TEAL)
    b4 = ax.bar(x + 1.5 * w, test_f1, w, label="Test Macro F1", color="#5EEAD4")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.0,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                color=TEXT_COLOR,
                fontsize=7.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(names, color=TEXT_COLOR, fontsize=10, fontweight="bold")
    ax.set_ylabel("Score (%)", color=TEXT_COLOR)
    ax.set_ylim(0, 100)
    ax.set_title(
        "Model Comparison — Validation (Selection) vs Held-Out Test",
        color=TEXT_COLOR,
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax.legend(facecolor=CARD_COLOR, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR, fontsize=8.5, ncol=2)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor=BG_COLOR)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main training pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    pipeline_start = time.time()
    set_seeds(SEED)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== CodeAlpha Speech Emotion Recognition — Training Pipeline ===")
    print(f"TensorFlow {tf.__version__} | Seed: {SEED}")

    # 1. Dataset verification & actor-disjoint split
    data_dir = ensure_ravdess_extracted()
    records = load_metadata(data_dir)
    train_records, val_records, test_records = split_by_actor(records)
    sample_manifest = export_sample_audio(test_records)

    # Emotion counts across original dataset and splits
    total_dist = dict(Counter(r["emotion"] for r in records))
    train_dist = dict(Counter(r["emotion"] for r in train_records))
    val_dist = dict(Counter(r["emotion"] for r in val_records))
    test_dist = dict(Counter(r["emotion"] for r in test_records))

    # 2. Feature extraction (augment ONLY train; cache under gitignored data/processed/)
    cache_path = PROJECT_ROOT / "data" / "processed" / "ravdess_features_v1.npz"
    if cache_path.exists():
        print(f"Loading cached features from {cache_path} ...")
        cached = np.load(cache_path)
        x_train = cached["x_train"]
        y_train = cached["y_train"]
        x_val = cached["x_val"]
        y_val = cached["y_val"]
        x_test = cached["x_test"]
        y_test = cached["y_test"]
        aug_counts = json.loads(str(cached["aug_counts_json"]))
    else:
        x_train, y_train, x_val, y_val, x_test, y_test, aug_counts = build_feature_arrays(
            train_records, val_records, test_records
        )
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_path,
            x_train=x_train,
            y_train=y_train,
            x_val=x_val,
            y_val=y_val,
            x_test=x_test,
            y_test=y_test,
            aug_counts_json=json.dumps(aug_counts),
        )
        print(f"Cached extracted features to {cache_path}")
    print(
        f"Feature shapes -> X_train: {x_train.shape} | X_val: {x_val.shape} | X_test: {x_test.shape}"
    )

    # 3. Standardization fit strictly on TRAIN set
    mean, std = fit_scaler(x_train)
    x_train_s = apply_scaler(x_train, mean, std)
    x_val_s = apply_scaler(x_val, mean, std)
    x_test_s = apply_scaler(x_test, mean, std)
    scaler_path = MODELS_DIR / "scaler.npz"
    save_scaler(scaler_path, mean, std)
    print(f"Saved train-only scaler to {scaler_path}")

    # Balanced class weights (accounts for Neutral having 50% as many clips)
    cw_values = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(NUM_CLASSES),
        y=y_train,
    )
    class_weight = {int(i): float(w) for i, w in enumerate(cw_values)}
    print("Balanced class weights:", {EMOTION_LABELS[k]: round(v, 3) for k, v in class_weight.items()})

    # 4. Build, train, and evaluate CNN, LSTM, and CNN+LSTM
    builders = {
        "CNN": build_cnn_model,
        "LSTM": build_lstm_model,
        "CNN_LSTM": build_cnn_lstm_model,
    }

    model_results: dict[str, dict] = {}
    histories: dict[str, dict] = {}
    saved_paths: dict[str, Path] = {}

    for name, builder in builders.items():
        print(f"\n--- Training {name} ---")
        set_seeds(SEED)
        model = builder((MAX_FRAMES, NUM_CHANNELS))
        params = int(model.count_params())
        print(f"Parameters: {params:,}")

        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=PATIENCE,
                restore_best_weights=True,
                verbose=1,
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=5,
                min_lr=1e-5,
                verbose=1,
            ),
        ]

        t0 = time.time()
        hist = model.fit(
            x_train_s,
            y_train,
            validation_data=(x_val_s, y_val),
            epochs=MAX_EPOCHS,
            batch_size=BATCH_SIZE,
            class_weight=class_weight,
            callbacks=callbacks,
            verbose=2,
        )
        train_seconds = round(time.time() - t0, 2)

        tmp_model_path = MODELS_DIR / f"{name.lower()}_model.keras"
        model.save(tmp_model_path)
        saved_paths[name] = tmp_model_path
        size_mb = round(tmp_model_path.stat().st_size / (1024 * 1024), 2)

        val_metrics = evaluate_split(model, x_val_s, y_val)
        test_metrics = evaluate_split(model, x_test_s, y_test)

        hist_clean = {
            k: [round(float(v), 5) for v in vals]
            for k, vals in hist.history.items()
        }
        histories[name] = hist_clean

        model_results[name] = {
            "display_name": "CNN + LSTM" if name == "CNN_LSTM" else name,
            "parameters": params,
            "model_size_mb": size_mb,
            "epochs_run": len(hist_clean["loss"]),
            "best_val_epoch": int(np.argmin(hist_clean["val_loss"])) + 1,
            "train_seconds": train_seconds,
            "val": val_metrics,
            "test": test_metrics,
            "history": hist_clean,
        }

        print(
            f"{name} finished in {train_seconds:.1f}s ({len(hist_clean['loss'])} epochs, {size_mb} MB) | "
            f"Val Acc: {val_metrics['accuracy']*100:.2f}%, Val Macro F1: {val_metrics['macro_f1']*100:.2f}% | "
            f"Test Acc: {test_metrics['accuracy']*100:.2f}%, Test Macro F1: {test_metrics['macro_f1']*100:.2f}%"
        )

    # 5. Select BEST model strictly using VALIDATION set (macro F1, tie-break val loss)
    best_name = max(
        model_results.keys(),
        key=lambda n: (
            model_results[n]["val"]["macro_f1"],
            model_results[n]["val"]["accuracy"],
            -model_results[n]["val"]["loss"],
        ),
    )
    best_display = model_results[best_name]["display_name"]
    best_model_path = MODELS_DIR / "best_model.keras"
    shutil.copy2(saved_paths[best_name], best_model_path)

    # Keep repository lightweight: remove non-selected .keras files only if needed,
    # or retain them if small. Check total size (<25 MB per file).
    print(f"\n=== Best Model (selected on VALIDATION only): {best_display} ===")
    print(
        f"  Val Acc: {model_results[best_name]['val']['accuracy']*100:.2f}% | "
        f"Val Macro F1: {model_results[best_name]['val']['macro_f1']*100:.2f}%"
    )
    print(
        f"  Test Acc: {model_results[best_name]['test']['accuracy']*100:.2f}% | "
        f"Test Macro F1: {model_results[best_name]['test']['macro_f1']*100:.2f}%"
    )

    # 6. Save plots
    curves_path = MODELS_DIR / "training_curves.png"
    cm_path = MODELS_DIR / "confusion_matrix.png"
    comp_path = MODELS_DIR / "model_comparison.png"

    save_training_curves_plot(
        {model_results[n]["display_name"]: histories[n] for n in model_results},
        curves_path,
    )
    save_confusion_matrix_plot(
        model_results[best_name]["test"]["confusion_matrix"],
        best_display,
        model_results[best_name]["test"]["accuracy"],
        cm_path,
    )
    save_model_comparison_plot(
        {model_results[n]["display_name"]: model_results[n] for n in model_results},
        comp_path,
    )

    # 7. Save comprehensive real metrics JSON
    metrics_payload = {
        "project": "CodeAlpha_EmotionRecognition",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "tensorflow_version": tf.__version__,
        "total_pipeline_seconds": round(time.time() - pipeline_start, 2),
        "dataset": {
            "name": "RAVDESS (Speech Audio Only)",
            "source_url": "https://zenodo.org/records/1188976",
            "doi": "10.5281/zenodo.1188976",
            "total_clips": len(records),
            "total_actors": 24,
            "emotions": EMOTION_LABELS,
            "distribution_total": {e: int(total_dist.get(e, 0)) for e in EMOTION_LABELS},
            "distribution_train": {e: int(train_dist.get(e, 0)) for e in EMOTION_LABELS},
            "distribution_val": {e: int(val_dist.get(e, 0)) for e in EMOTION_LABELS},
            "distribution_test": {e: int(test_dist.get(e, 0)) for e in EMOTION_LABELS},
        },
        "split": {
            "strategy": "Actor-disjoint, gender-balanced",
            "train_actors": TRAIN_ACTORS,
            "val_actors": VAL_ACTORS,
            "test_actors": TEST_ACTORS,
            "train_original_clips": len(train_records),
            "train_augmented_clips": int(len(y_train)),
            "val_clips": len(val_records),
            "test_clips": len(test_records),
            "augmentation_train_only": aug_counts,
        },
        "features": {
            "type": "MFCC + Delta + Delta-Delta",
            "sample_rate": SAMPLE_RATE,
            "duration_sec": 4.0,
            "n_mfcc": 40,
            "n_channels": NUM_CHANNELS,
            "max_frames": MAX_FRAMES,
            "scaler_fit_on": "train_only",
        },
        "training_config": {
            "batch_size": BATCH_SIZE,
            "max_epochs": MAX_EPOCHS,
            "early_stopping_patience": PATIENCE,
            "selection_metric": "val_macro_f1 (tie-break: val_accuracy, -val_loss)",
            "class_weighting": "balanced",
        },
        "selected_model_key": best_name,
        "selected_model_name": best_display,
        "best_model_file": "best_model.keras",
        "models": model_results,
        "sample_audio": sample_manifest,
    }

    metrics_path = MODELS_DIR / "metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"\nSaved metrics -> {metrics_path}")
    print(f"Saved plots   -> {curves_path.name}, {cm_path.name}, {comp_path.name}")
    print(f"Total pipeline time: {metrics_payload['total_pipeline_seconds']:.1f}s")


if __name__ == "__main__":
    main()

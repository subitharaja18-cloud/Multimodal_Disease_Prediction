
import streamlit as st
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from pathlib import Path

# =====================================================
# MULTIMODAL DISEASE PREDICTION APPLICATION
# =====================================================

PROJECT_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Multimodal Disease Prediction",
    page_icon="🩺",
    layout="wide"
)

# =====================================================
# LOAD TRAINED MODELS
# =====================================================

@st.cache_resource
def load_models():

    models = {}

    models["ECG"] = tf.keras.models.load_model(
        PROJECT_DIR / "ECG" / "Models" /
        "ECG_V2_Final.keras",
        compile=False
    )

    models["EEG"] = tf.keras.models.load_model(
        PROJECT_DIR / "ECG" / "Models" /
        "EEGNet_Seizure_Best.keras",
        compile=False
    )

    models["PPG"] = tf.keras.models.load_model(
        PROJECT_DIR / "ECG" / "PPG_BiGRU_Checkpoints" /
        "Final_PPG_BiGRU.keras",
        compile=False
    )

    return models


# =====================================================
# APPLICATION HEADER
# =====================================================

st.title("🩺 Multimodal Disease Prediction System")

st.subheader(
    "An Explainable Multimodal Deep Learning Approach "
    "for Disease Prediction Using Physiological Signals"
)

st.info(
    "ECG | EEG | PPG - Deep Learning Based Prediction"
)

# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.title("Navigation")

page = st.sidebar.selectbox(
    "Select Module",
    [
        "Home",
        "ECG - AF Prediction",
        "EEG - Seizure Prediction",
        "PPG - Stress Prediction",
        "Performance Dashboard"
    ]
)

try:
    models = load_models()
    st.sidebar.success("All three models loaded successfully")

except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()


# =====================================================
# HOME
# =====================================================

if page == "Home":

    st.header("Project Overview")

    st.write(
        "This application demonstrates three physiological "
        "signal-based prediction models using deep learning."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("ECG Model", "1D-CNN")
    col2.metric("EEG Model", "EEGNet")
    col3.metric("PPG Model", "Bi-GRU")

    st.divider()

    st.subheader("Project Modules")

    st.markdown("""
    - **ECG:** Atrial Fibrillation Detection
    - **EEG:** Seizure Detection
    - **PPG:** Stress Detection
    - **Explainability:** SHAP and Grad-CAM analysis
    """)

    st.warning(
        "Research demonstration only. Predictions are not "
        "a substitute for clinical diagnosis."
    )


# =====================================================
# ECG - AF PREDICTION
# =====================================================

elif page == "ECG - AF Prediction":

    st.header("ECG - Atrial Fibrillation Prediction")

    data_path = PROJECT_DIR / "Datasets" / "ECG" / "X_ecg.npy"
    label_path = PROJECT_DIR / "Datasets" / "ECG" / "y_ecg.npy"

    prep_path = (
        PROJECT_DIR / "ECG" / "Models" /
        "ECG_V2_Preprocessing.npz"
    )

    if not all(p.exists() for p in
               [data_path, label_path, prep_path]):

        st.error("ECG dataset or preprocessing file not found.")

    else:

        X = np.load(data_path, mmap_mode="r")
        y = np.load(label_path)

        prep = np.load(prep_path)
        mean = prep["train_mean"].astype(np.float32)
        std = prep["train_std"].astype(np.float32)

        sample_idx = st.number_input(
            "ECG Sample Index",
            min_value=0,
            max_value=len(X)-1,
            value=3675
        )

        if st.button("Predict ECG Condition"):

            signal = np.asarray(
                X[int(sample_idx)],
                dtype=np.float32
            )

            normalized = (signal - mean) / std

            probability = float(
                models["ECG"].predict(
                    normalized[np.newaxis, ...],
                    verbose=0
                )[0][0]
            )

            predicted = int(probability >= 0.35)
            actual = int(y[int(sample_idx)])

            fig, ax = plt.subplots(figsize=(12, 4))

            ax.plot(signal[:, 0], label="ECG Channel 1")
            ax.plot(signal[:, 1], label="ECG Channel 2")

            ax.set_title("ECG Signal Waveform")
            ax.set_xlabel("Time Samples")
            ax.set_ylabel("Amplitude")
            ax.legend()
            ax.grid()

            st.pyplot(fig)
            plt.close(fig)

            st.subheader("Prediction Result")

            st.metric(
                "AF Probability",
                f"{probability * 100:.2f}%"
            )

            if predicted == 1:
                st.error("Prediction: ATRIAL FIBRILLATION")
            else:
                st.success("Prediction: NORMAL")

            st.write(
                "Actual:",
                "AF" if actual == 1 else "NORMAL"
            )

            st.write(
                "Result:",
                "CORRECT" if predicted == actual
                else "INCORRECT"
            )


# =====================================================
# EEG - SEIZURE PREDICTION
# =====================================================

elif page == "EEG - Seizure Prediction":

    st.header("EEG - Seizure Prediction")

    st.write(
        "Upload one preprocessed EEG sample "
        "with shape (22, 1280, 1) as a .npy file."
    )

    uploaded = st.file_uploader(
        "Upload EEG Signal",
        type=["npy"]
    )

    if uploaded is not None:

        signal = np.load(uploaded).astype(np.float32)

        if signal.shape == (22, 1280):
            signal = signal[..., np.newaxis]

        if signal.shape == (1, 22, 1280, 1):
            signal = signal[0]

        if signal.shape != (22, 1280, 1):

            st.error(
                f"Incorrect shape: {signal.shape}. "
                "Expected (22, 1280, 1)."
            )

        else:

            if st.button("Predict EEG Condition"):

                prediction = models["EEG"].predict(
                    signal[np.newaxis, ...],
                    verbose=0
                )[0]

                predicted = int(np.argmax(prediction))

                st.subheader("EEG Prediction")

                col1, col2 = st.columns(2)

                col1.metric(
                    "Non-Seizure Probability",
                    f"{prediction[0] * 100:.2f}%"
                )

                col2.metric(
                    "Seizure Probability",
                    f"{prediction[1] * 100:.2f}%"
                )

                if predicted == 1:
                    st.error("Prediction: SEIZURE")
                else:
                    st.success("Prediction: NON-SEIZURE")

                fig, ax = plt.subplots(figsize=(12, 5))

                for channel in range(22):
                    ax.plot(
                        signal[channel, :, 0] + channel * 5,
                        linewidth=0.7
                    )

                ax.set_title("EEG Signal - 22 Channels")
                ax.set_xlabel("Time Samples")
                ax.set_ylabel("EEG Channels (Offset)")
                ax.grid()

                st.pyplot(fig)
                plt.close(fig)


# =====================================================
# PPG - STRESS PREDICTION
# =====================================================

elif page == "PPG - Stress Prediction":

    st.header("PPG - Stress Prediction")

    ppg_path = (
        PROJECT_DIR / "Datasets" / "PPG" /
        "Processed" / "HeldOut_Test" /
        "WESAD_PPG_HeldOut_S13_S17_v1.npz"
    )

    if not ppg_path.exists():

        st.error("PPG test dataset not found.")

    else:

        data = np.load(ppg_path, allow_pickle=True)

        X = data["X_test_norm"]
        y = data["y_test"]
        subjects = data["test_subject_ids"]

        sample_idx = st.number_input(
            "PPG Sample Index",
            min_value=0,
            max_value=len(X)-1,
            value=0
        )

        if st.button("Predict PPG Stress"):

            signal = X[int(sample_idx)]

            probability = float(
                models["PPG"].predict(
                    signal[np.newaxis, ...],
                    verbose=0
                ).reshape(-1)[0]
            )

            predicted = int(probability >= 0.55)
            actual = int(y[int(sample_idx)])

            fig, ax = plt.subplots(figsize=(12, 4))

            ax.plot(signal[:, 0])

            ax.set_title("PPG Signal Waveform")
            ax.set_xlabel("Time Samples")
            ax.set_ylabel("Normalized Amplitude")
            ax.grid()

            st.pyplot(fig)
            plt.close(fig)

            st.subheader("Prediction Result")

            st.metric(
                "Stress Probability",
                f"{probability * 100:.2f}%"
            )

            st.write("Subject:", subjects[int(sample_idx)])

            if predicted == 1:
                st.error("Prediction: STRESS")
            else:
                st.success("Prediction: NON-STRESS")

            st.write(
                "Actual:",
                "STRESS" if actual == 1 else "NON-STRESS"
            )

            st.write(
                "Result:",
                "CORRECT" if predicted == actual
                else "INCORRECT"
            )


# =====================================================
# PERFORMANCE DASHBOARD
# =====================================================

elif page == "Performance Dashboard":

    st.header("Model Performance Dashboard")

    st.subheader("ECG - 1D-CNN")

    st.metric("Accuracy", "72.29%")
    st.metric("ROC-AUC", "85.10%")

    st.divider()

    st.subheader("EEG - EEGNet")

    st.metric("Accuracy", "99.51%")
    st.metric("ROC-AUC", "97.68%")

    st.divider()

    st.subheader("PPG - Bi-GRU")

    st.metric("Accuracy", "75.46%")
    st.metric("ROC-AUC", "84.67%")

    st.caption(
        "ECG and EEG values are previously reported results. "
        "PPG values are from the current held-out evaluation."
    )

    st.warning(
        "These models perform separate prediction tasks. "
        "The displayed metrics do not represent a combined "
        "multimodal test accuracy."
    )

# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption(
    "Final Year Project | Multimodal Disease Prediction "
    "| ECG + EEG + PPG"
)

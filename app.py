
import streamlit as st
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from pathlib import Path

# =====================================================
# PROJECT CONFIGURATION
# =====================================================

PROJECT_DIR = Path(__file__).resolve().parent
DEPLOY_DIR = PROJECT_DIR / "Deployment_Files"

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

    model_files = {
        "ECG": "ECG_V2_Final.keras",
        "EEG": "EEGNet_Seizure_Best.keras",
        "PPG": "Final_PPG_BiGRU.keras"
    }

    for name, filename in model_files.items():

        path = DEPLOY_DIR / filename

        if not path.exists():
            raise FileNotFoundError(
                f"Missing model: {path}"
            )

        models[name] = tf.keras.models.load_model(
            path,
            compile=False
        )

    return models


# =====================================================
# LOAD ECG PREPROCESSING PARAMETERS
# =====================================================

@st.cache_data
def load_ecg_preprocessing():

    path = DEPLOY_DIR / "ECG_V2_Preprocessing.npz"

    if not path.exists():
        raise FileNotFoundError(
            "ECG preprocessing file not found."
        )

    prep = np.load(path)

    mean = prep["train_mean"].astype(np.float32)
    std = prep["train_std"].astype(np.float32)

    std = np.where(std == 0, 1.0, std)

    return mean, std


# =====================================================
# APPLICATION HEADER
# =====================================================

st.title("🩺 Multimodal Disease Prediction System")

st.subheader(
    "An Explainable Multimodal Deep Learning Approach "
    "for Disease Prediction Using Physiological Signals"
)

st.info(
    "ECG | EEG | PPG | Deep Learning | Explainable AI"
)

# =====================================================
# SIDEBAR NAVIGATION
# =====================================================

st.sidebar.title("Navigation")

page = st.sidebar.selectbox(
    "Select Module",
    [
        "Home",
        "ECG - AF Prediction",
        "EEG - Seizure Prediction",
        "PPG - Stress Prediction",
        "Multimodal Fusion",
        "Performance Dashboard"
    ]
)

try:

    models = load_models()

    st.sidebar.success(
        "All three trained models loaded successfully"
    )

except Exception as e:

    st.error(f"Model loading error: {e}")
    st.stop()


# =====================================================
# HOME
# =====================================================

if page == "Home":

    st.header("Project Overview")

    st.write(
        "This research application demonstrates "
        "physiological signal-based disease prediction "
        "using three deep learning architectures."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("ECG Architecture", "1D-CNN")
    col2.metric("EEG Architecture", "EEGNet")
    col3.metric("PPG Architecture", "Bi-GRU")

    st.divider()

    st.subheader("Project Modules")

    st.markdown("""
    - **ECG:** Atrial Fibrillation Detection
    - **EEG:** Seizure Detection
    - **PPG:** Stress Detection
    - **Multimodal Fusion:** Gated Attention Fusion architecture
    - **Explainability:** SHAP and Grad-CAM research analysis
    """)

    st.info(
        "The individual prediction models are trained "
        "separately. The multimodal fusion architecture "
        "is presented separately as a research design."
    )

    st.warning(
        "Research demonstration only. Predictions are "
        "not a substitute for clinical diagnosis."
    )


# =====================================================
# ECG - AF PREDICTION
# =====================================================

elif page == "ECG - AF Prediction":

    st.header("ECG - Atrial Fibrillation Prediction")

    st.write(
        "Upload one segmented ECG sample as a .npy file."
    )

    st.caption(
        "Expected input shape: (2500, 2). "
        "The two channels must follow the same preprocessing "
        "and channel order used during model training."
    )

    uploaded = st.file_uploader(
        "Upload ECG Signal",
        type=["npy"],
        key="ecg_upload"
    )

    if uploaded is not None:

        try:

            signal = np.load(
                uploaded,
                allow_pickle=False
            ).astype(np.float32)

            if signal.shape == (1, 2500, 2):
                signal = signal[0]

            if signal.shape != (2500, 2):

                st.error(
                    f"Incorrect ECG shape: {signal.shape}. "
                    "Expected (2500, 2)."
                )

            elif not np.isfinite(signal).all():

                st.error("ECG contains invalid values.")

            else:

                fig, ax = plt.subplots(figsize=(12, 4))

                ax.plot(
                    signal[:, 0],
                    label="ECG Channel 1"
                )

                ax.plot(
                    signal[:, 1],
                    label="ECG Channel 2"
                )

                ax.set_title("ECG Signal Waveform")
                ax.set_xlabel("Time Samples")
                ax.set_ylabel("Amplitude")
                ax.legend()
                ax.grid()

                st.pyplot(fig)
                plt.close(fig)

                if st.button("Predict ECG Condition"):

                    mean, std = load_ecg_preprocessing()

                    normalized = (signal - mean) / std

                    probability = float(
                        models["ECG"].predict(
                            normalized[np.newaxis, ...],
                            verbose=0
                        ).reshape(-1)[0]
                    )

                    predicted = int(probability >= 0.14)

                    st.divider()
                    st.subheader("ECG Prediction Result")

                    st.metric(
                        "AF Probability",
                        f"{probability * 100:.2f}%"
                    )

                    if predicted == 1:
                        st.error(
                            "Prediction: ATRIAL FIBRILLATION"
                        )
                    else:
                        st.success(
                            "Prediction: NORMAL"
                        )

        except Exception as e:

            st.error(f"ECG processing error: {e}")


# =====================================================
# EEG - SEIZURE PREDICTION
# =====================================================

elif page == "EEG - Seizure Prediction":

    st.header("EEG - Seizure Prediction")

    st.write(
        "Upload one preprocessed EEG sample."
    )

    st.caption(
        "Expected shape: (22, 1280, 1)."
    )

    uploaded = st.file_uploader(
        "Upload EEG Signal",
        type=["npy"],
        key="eeg_upload"
    )

    if uploaded is not None:

        try:

            signal = np.load(
                uploaded,
                allow_pickle=False
            ).astype(np.float32)

            if signal.shape == (22, 1280):
                signal = signal[..., np.newaxis]

            if signal.shape == (1, 22, 1280, 1):
                signal = signal[0]

            if signal.shape != (22, 1280, 1):

                st.error(
                    f"Incorrect EEG shape: {signal.shape}. "
                    "Expected (22, 1280, 1)."
                )

            elif not np.isfinite(signal).all():

                st.error("EEG contains invalid values.")

            else:

                if st.button("Predict EEG Condition"):

                    prediction = models["EEG"].predict(
                        signal[np.newaxis, ...],
                        verbose=0
                    )[0]

                    predicted = int(np.argmax(prediction))

                    st.subheader("EEG Prediction Result")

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
                        st.success(
                            "Prediction: NON-SEIZURE"
                        )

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

        except Exception as e:

            st.error(f"EEG processing error: {e}")


# =====================================================
# PPG - STRESS PREDICTION
# =====================================================

elif page == "PPG - Stress Prediction":

    st.header("PPG - Stress Prediction")

    st.write(
        "Upload one preprocessed PPG sample or "
        "select a sample from the held-out test dataset."
    )

    st.caption(
        "Expected input shape: (640, 1). "
        "Uploaded signals must use the same normalization "
        "as the training data."
    )

    ppg_path = (
        DEPLOY_DIR /
        "WESAD_PPG_HeldOut_S13_S17_v1.npz"
    )

    st.subheader("Option 1 - Upload PPG File")

    uploaded_ppg = st.file_uploader(
        "Upload PPG Signal (.npy)",
        type=["npy"],
        key="ppg_upload"
    )

    signal = None
    actual = None
    subject = None

    if uploaded_ppg is not None:

        try:

            signal = np.load(
                uploaded_ppg,
                allow_pickle=False
            ).astype(np.float32)

            if signal.shape == (1, 640, 1):
                signal = signal[0]

            elif signal.shape == (640,):
                signal = signal[:, np.newaxis]

            if signal.shape != (640, 1):

                st.error(
                    f"Incorrect PPG shape: {signal.shape}. "
                    "Expected (640, 1)."
                )
                signal = None

            elif not np.isfinite(signal).all():

                st.error("PPG contains invalid values.")
                signal = None

            else:

                st.success("PPG file uploaded successfully!")

        except Exception as e:

            st.error(f"PPG file error: {e}")
            signal = None

    st.divider()

    st.subheader("Option 2 - Use Held-Out Dataset")

    if uploaded_ppg is None:

        if ppg_path.exists():

            try:

                data = np.load(
                    ppg_path,
                    allow_pickle=False
                )

                X = data["X_test_norm"]
                y = data["y_test"]
                subjects = data["test_subject_ids"]

                sample_idx = st.number_input(
                    "PPG Sample Index",
                    min_value=0,
                    max_value=len(X) - 1,
                    value=0,
                    step=1
                )

                signal = np.asarray(
                    X[int(sample_idx)],
                    dtype=np.float32
                )

                actual = int(y[int(sample_idx)])
                subject = str(subjects[int(sample_idx)])

            except Exception as e:

                st.error(f"Dataset loading error: {e}")

        else:

            st.info(
                "Held-out dataset not found. "
                "You can still upload a PPG .npy file above."
            )

    if signal is not None:

        fig, ax = plt.subplots(figsize=(12, 4))

        ax.plot(signal[:, 0])

        ax.set_title("PPG Signal Waveform")
        ax.set_xlabel("Time Samples")
        ax.set_ylabel("Normalized Amplitude")
        ax.grid()

        st.pyplot(fig)
        plt.close(fig)

        if st.button("Predict PPG Stress"):

            probability = float(
                models["PPG"].predict(
                    signal[np.newaxis, ...],
                    verbose=0
                ).reshape(-1)[0]
            )

            predicted = int(probability >= 0.55)

            st.divider()
            st.subheader("PPG Prediction Result")

            col1, col2 = st.columns(2)

            col1.metric(
                "Stress Probability",
                f"{probability * 100:.2f}%"
            )

            col2.metric(
                "Non-Stress Probability",
                f"{(1 - probability) * 100:.2f}%"
            )

            if subject is not None:
                st.write("Subject:", subject)

            if predicted == 1:
                st.error("Prediction: STRESS")
            else:
                st.success("Prediction: NON-STRESS")

            if actual is not None:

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
# MULTIMODAL FUSION ARCHITECTURE
# =====================================================


elif page == "Multimodal Fusion":

    st.header("Multimodal Gated Attention Fusion")

    st.write(
        "Proposed architecture for integrating ECG, EEG and PPG "
        "physiological signal features for disease prediction."
    )

    st.info(
        "Architecture demonstration: The three modality-specific "
        "models are trained independently. Joint multimodal fusion "
        "is currently a proposed design."
    )

    st.divider()

    # 1. Individual Feature Extraction
    st.subheader("1. Individual Feature Extraction")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### ECG")
        st.success("**1D-CNN**")
        st.caption("Heart activity")
        st.caption("Input: ECG signal")

    with col2:
        st.markdown("### EEG")
        st.success("**EEGNet**")
        st.caption("Brain activity")
        st.caption("Input: EEG signal")

    with col3:
        st.markdown("### PPG")
        st.success("**Bi-GRU**")
        st.caption("Blood flow")
        st.caption("Input: PPG signal")

    st.markdown(
        "<div style='text-align:center;font-size:30px'>"
        "↓ &nbsp;&nbsp;&nbsp;&nbsp;&nbsp; ↓ "
        "&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; ↓"
        "</div>",
        unsafe_allow_html=True
    )

    st.divider()

    # 2. Fusion Layer
    st.subheader("2. Gated Attention Fusion Layer")

    st.markdown("""
    <div style="
        border: 2px solid #4A90E2;
        padding: 22px;
        border-radius: 12px;
        text-align: center;
    ">
        <h3>Gated Attention Fusion</h3>
        <p>Feature Representation Alignment</p>
        <p>Gated Attention Mechanism</p>
        <p>Softmax Attention Weights</p>
        <p>Missing-Signal Mask</p>
    </div>
    """, unsafe_allow_html=True)

    st.caption(
        "Proposed stage: This layer is intended to combine "
        "the learned representations from the three modalities."
    )

    st.markdown(
        "<div style='text-align:center;font-size:30px'>↓</div>",
        unsafe_allow_html=True
    )

    st.divider()

    # 3. Disease Prediction Heads
    st.subheader("3. Disease-Specific Prediction Heads")

    col1, col2, col3 = st.columns(3)

    col1.metric("ECG Head", "Atrial Fibrillation")
    col2.metric("EEG Head", "Seizure")
    col3.metric("PPG Head", "Stress")

    st.divider()

    # 4. Implementation Status
    st.subheader("4. Current Implementation Status")

    status_data = [
        ("ECG 1D-CNN", "Independently trained"),
        ("EEGNet", "Independently trained"),
        ("PPG Bi-GRU", "Independently trained"),
        ("Gated Attention Fusion", "Proposed - not jointly trained"),
        ("Cross-modal Interaction", "Not evaluated"),
    ]

    for model_name, status in status_data:
        col1, col2 = st.columns([1, 1])
        col1.write(f"**{model_name}**")
        col2.write(status)

    st.warning(
        "A jointly trained fusion checkpoint is not currently "
        "available. Therefore, combined multimodal predictions "
        "and learned attention weights are not displayed."
    )

    st.caption(
        "The individual modality-specific predictions and their "
        "performance metrics are available in their respective pages."
    )


# =====================================================
# PERFORMANCE DASHBOARD
# =====================================================

elif page == "Performance Dashboard":

    st.header("Model Performance Dashboard")

    st.subheader("ECG - 1D-CNN")

    col1, col2 = st.columns(2)

    col1.metric("Accuracy", "72.29%")
    col2.metric("ROC-AUC", "85.10%")

    st.divider()

    st.subheader("EEG - EEGNet")

    col1, col2 = st.columns(2)

    col1.metric("Accuracy", "99.51%")
    col2.metric("ROC-AUC", "97.68%")

    st.divider()

    st.subheader("PPG - Bi-GRU")

    col1, col2 = st.columns(2)

    col1.metric("Accuracy", "75.14%")
    col2.metric("ROC-AUC", "83.22%")

    st.warning(
        "These are independently evaluated modality-specific "
        "results. They do not represent multimodal fusion "
        "performance."
    )


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption(
    "Final Year Project | Multimodal Disease Prediction "
    "| ECG + EEG + PPG"
)

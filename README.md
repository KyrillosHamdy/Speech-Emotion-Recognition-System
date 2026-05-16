# Speech Emotion Recognition System (SER)

This project is a comprehensive Speech Emotion Recognition system that leverages deep learning and traditional machine learning to classify human emotions from audio signals. The system includes a complete pipeline from audio preprocessing and feature extraction to model training, evaluation, and deployment via a FastAPI dashboard.

## 🚀 Overview

I have developed this system to explore the complexities of audio signal processing and deep learning. Throughout this journey, I have learned a lot about audio signals and audio processing, augmentation, feature extractions, mel-spectrograms and MFCCs and how they are built up. I have also gained deep knowledge of PyTorch, including how to create and finetune a hybrid model, combine multiple datasets, and build custom dataset classes.

## 🧠 Key Learnings & Features

### 1. Audio Processing & Augmentation
*   **Signal Preprocessing**: Implemented a robust pipeline using `torchaudio` and `librosa` for resampling (16kHz), converting to mono, trimming silence, and Z-score normalization.
*   **Unified Duration**: Developed techniques to unify audio lengths to a fixed 3-second window using padding and interpolation to ensure consistent input shapes for the neural network.
*   **Data Augmentation**: Explored various augmentation techniques such as noise injection, time shifting, and pitch scaling to improve model generalization and robustness.

### 2. Feature Extraction (Spectrograms & MFCCs)
*   **Mel-Spectrograms**: Learned how to convert raw waveforms into Mel-scaled spectrograms (128 Mels), capturing the frequency content of the audio as perceived by the human ear.
*   **MFCCs (Mel-Frequency Cepstral Coefficients)**: Extracted 40 MFCC coefficients to capture the spectral envelope and timbre of the speech.
*   **Feature Concatenation**: Experimented with combining Mel-spectrograms and MFCCs into a single feature representation (168 features per time step) to provide the model with a richer understanding of the audio signal.

### 3. PyTorch Deep Learning & Hybrid Modeling
*   **Hybrid CNN-LSTM Architecture**: Designed and implemented a hybrid model using PyTorch. The model uses:
    *   **4 CNN Layers**: To extract spatial features from the spectrogram-MFCC input.
    *   **Bidirectional LSTM**: To capture the temporal dependencies and long-term patterns in the audio sequence.
*   **Finetuning**: Learned how to optimize model parameters, apply dropout for regularization, and implement Early Stopping to prevent overfitting.
*   **Custom Dataset Class**: Built a high-performance PyTorch `Dataset` class to handle on-the-fly feature extraction and preprocessing during training.

### 4. Dataset Integration & Processing
*   **Combining Datasets**: Successfully merged the **RAVDESS** and **CREMA-D** datasets to create a larger, more diverse training set. This involved:
    *   Aligning emotion labels across different dataset conventions.
    *   Balancing class distributions to ensure fair model performance across all emotions.
    *   Filtering and cleaning data to remove inconsistencies.

### 5. Performance Comparison
*   **CNN-LSTM vs. Baseline**: Compared the performance of the complex hybrid deep learning model against a **Logistic Regression** model that utilized a CNN as a high-level feature extractor.
*   **Metrics**: Evaluated models using accuracy, precision, recall, and F1-score, gaining insights into which emotions are harder to classify (e.g., distinguishing 'calm' from 'neutral').

## 🛠️ System Architecture

```mermaid
graph LR
    A[Audio Input] --> B[Preprocessing]
    B --> C[Feature Extraction]
    C --> D[Mel-Spectrogram + MFCC]
    D --> E[CNN-LSTM Model]
    E --> F[Emotion Classification]
    F --> G[FastAPI Dashboard]
```

## 💻 Tech Stack
*   **Logic**: Python, PyTorch, Torchaudio, Librosa, Scikit-learn
*   **Web App**: FastAPI, Uvicorn
*   **Frontend**: HTML, CSS, JavaScript (Dashboard)
*   **Data**: Pandas, NumPy, Matplotlib, Seaborn

## 📊 Results & Insights
The Logistic Regression model, using a CNN as a feature extractor, achieved an impressive accuracy of **97%**. In comparison, the complex hybrid CNN-LSTM model reached an accuracy of **94%**. This highlight how effective CNN-based feature extraction is for audio classification tasks. The addition of the CREMA-D dataset was also crucial in reducing overfitting that was initially observed when training solely on RAVDESS.

---
*Created as part of a deep dive into Pattern Recognition and Audio Signal Processing.*
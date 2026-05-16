import torch
import torchaudio
import torchaudio.transforms as T
import numpy as np

SAMPLE_RATE = 16000
NUM_SAMPLES = 48000 # 3 seconds

from scipy.io import wavfile

def preprocess_audio(file_path):
    """
    Loads and preprocesses audio for the SER model to match the notebook's pipeline.
    """
    # Try torchaudio load, fallback to scipy if needed
    try:
        waveform, sr = torchaudio.load(file_path)
    except:
        sr, signal = wavfile.read(file_path)
        waveform = torch.from_numpy(signal).float()
        if len(waveform.shape) == 1:
            waveform = waveform.unsqueeze(0)
        else:
            # Handle multi-channel if scipy returns (samples, channels)
            waveform = waveform.T
    
    # 1. Resample if needed
    if sr != SAMPLE_RATE:
        resampler = T.Resample(sr, SAMPLE_RATE)
        waveform = resampler(waveform)
        
    # 2. Mix down to mono
    if waveform.shape[0] > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)
        
    # 3. Trimming silence (Threshold 0.01)
    non_silent_indices = torch.where(torch.abs(waveform) > 0.01)[1]
    if len(non_silent_indices) > 0:
        waveform = waveform[:, non_silent_indices[0]:non_silent_indices[-1]]
        
    # 4. Normalization (Z-score on signal)
    waveform = (waveform - waveform.mean()) / (waveform.std() + 1e-6)
    
    # 5. Unify Duration (Pad or Interpolate to 48000 samples)
    if waveform.shape[1] > NUM_SAMPLES:
        # Notebook uses interpolation for speed up/squeeze if too long
        waveform = torch.nn.functional.interpolate(
            waveform.unsqueeze(0), size=NUM_SAMPLES, mode='linear', align_corners=False
        ).squeeze(0)
    elif waveform.shape[1] < NUM_SAMPLES:
        padding = NUM_SAMPLES - waveform.shape[1]
        waveform = torch.nn.functional.pad(waveform, (0, padding))
        
    # 6. Extract Features
    # Mel Spectrogram
    mel_transform = T.MelSpectrogram(
        sample_rate=SAMPLE_RATE,
        n_fft=1024,
        hop_length=256,
        n_mels=128
    )
    mel = mel_transform(waveform)
    mel = T.AmplitudeToDB()(mel)
    
    # MFCC
    mfcc_transform = T.MFCC(
        sample_rate=SAMPLE_RATE,
        n_mfcc=40,
        melkwargs={'n_fft': 1024, 'hop_length': 256, 'n_mels': 128}
    )
    mfcc = mfcc_transform(waveform)
    
    # 7. Concatenate and Normalize Features
    combined_features = torch.cat((mel, mfcc), dim=1) # Shape: (1, 168, time_steps)
    combined_features = (combined_features - combined_features.mean()) / (combined_features.std() + 1e-6)
    
    return combined_features.unsqueeze(0) # Shape: (1, 1, 168, time_steps)

def get_emotion_label(index):
    EMOTIONS = ['angry', 'calm', 'disgust', 'fearful', 'happy', 'neutral', 'sad', 'surprised']
    if index < len(EMOTIONS):
        return EMOTIONS[index]
    return "unknown"

def feature_extraction():
    model.eval()
    features = []
    labels = []

    with torch.no_grad():
        for signals, _, encoded_labels in loader:
            signals = signals.to(device)

            x = model.conv1(signals)
            x = model.conv2(x)
            x = model.conv3(x)
            x = model.conv4(x)


            x = model.global_pool(x)
            x = x.view(x.size(0), -1)  # flatten

            features.append(x.cpu().numpy())
            labels.append(encoded_labels.numpy())

    X = np.concatenate(features, axis=0)
    y = np.concatenate(labels, axis=0)

    return X, y
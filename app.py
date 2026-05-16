import os
import torch
import uvicorn
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from model_architecture import CNNFeatureExtractor
from utils import preprocess_audio, get_emotion_label, SAMPLE_RATE, NUM_SAMPLES
import shutil
import tempfile
import torchaudio
import torchaudio.transforms as T
import joblib
import numpy as np

app = FastAPI(title="SupportSense AI - Emotion Recognition API")

# Enable CORS for frontend dashboard
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configuration
FEATURE_EXTRACTOR_PATH = "models/CNN_Feature_extractor.pth"
LOGREG_PATH = "models/logreg.joblib"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Global variables
feature_extractor = None
logreg_model = None

@app.on_event("startup")
async def load_model():
    global feature_extractor, logreg_model
    try:
        # Load CNN Feature Extractor
        feature_extractor = CNNFeatureExtractor()
        checkpoint = torch.load(FEATURE_EXTRACTOR_PATH, map_location=DEVICE)
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            feature_extractor.load_state_dict(checkpoint["state_dict"], strict=False)
        else:
            feature_extractor.load_state_dict(checkpoint, strict=False)
        
        feature_extractor.to(DEVICE)
        feature_extractor.eval()
        print(f"Feature Extractor loaded successfully on {DEVICE}")

        # Load Logistic Regression model
        logreg_model = joblib.load(LOGREG_PATH)
        print(f"Logistic Regression model loaded successfully from {LOGREG_PATH}")

    except Exception as e:
        print(f"Error loading models: {e}")

@app.post("/analyze")
async def analyze_sentiment(file: UploadFile = File(...)):
    if not file.filename.endswith(('.wav', '.mp3', '.m4a')):
        raise HTTPException(status_code=400, detail="Unsupported audio format")
    
    # Save uploaded file to temp
    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(file.filename)[1]) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name
        
    try:
        # Load full audio for sliding window
        try:
            waveform, sr = torchaudio.load(tmp_path)
        except:
            from scipy.io import wavfile
            sr, signal = wavfile.read(tmp_path)
            waveform = torch.from_numpy(signal).float()
            if len(waveform.shape) == 1:
                waveform = waveform.unsqueeze(0)
            else:
                waveform = waveform.T
        
        # Resample to 16kHz
        if sr != SAMPLE_RATE:
            resampler = T.Resample(sr, SAMPLE_RATE)
            waveform = resampler(waveform)
            
        # Mono
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
            
        # Sliding Window Parameters
        win_size = NUM_SAMPLES # 3 seconds
        step_size = SAMPLE_RATE # 1 second overlap
        
        results = []
        duration = waveform.shape[1]
        
        # Mapping for 8 classes (alphabetical)
        EMOTIONS = ['angry', 'calm', 'disgust', 'fearful', 'happy', 'neutral', 'sad', 'surprised']
        
        # If audio is shorter than 3s, pad it once
        if duration < win_size:
            padded_waveform = torch.nn.functional.pad(waveform, (0, win_size - duration))
            # Save temp segment
            segment_path = tmp_path + "_seg.wav"
            from scipy.io import wavfile
            wavfile.write(segment_path, SAMPLE_RATE, padded_waveform.squeeze(0).numpy())
            
            # Predict
            feature = preprocess_audio(segment_path).to(DEVICE)
            with torch.no_grad():
                # Extract features using CNN
                cnn_features = feature_extractor(feature).cpu().numpy()
                # Predict using Logistic Regression
                probs = logreg_model.predict_proba(cnn_features)
                prediction = np.argmax(probs, axis=1)[0]
                confidence = np.max(probs)
            
            results.append({
                "start": 0,
                "end": duration / SAMPLE_RATE,
                "emotion": EMOTIONS[prediction],
                "confidence": confidence
            })
        else:
            # Sliding window over the audio
            from scipy.io import wavfile
            for start in range(0, duration - win_size + 1, step_size):
                segment = waveform[:, start : start + win_size]
                
                # Save temp segment
                segment_path = tmp_path + f"_seg_{start}.wav"
                wavfile.write(segment_path, SAMPLE_RATE, segment.squeeze(0).numpy())
                
                # Predict
                feature = preprocess_audio(segment_path).to(DEVICE)
                with torch.no_grad():
                    # Extract features using CNN
                    cnn_features = feature_extractor(feature).cpu().numpy()
                    # Predict using Logistic Regression
                    probs = logreg_model.predict_proba(cnn_features)
                    prediction = np.argmax(probs, axis=1)[0]
                    confidence = np.max(probs)
                
                results.append({
                    "timestamp": start / SAMPLE_RATE,
                    "emotion": EMOTIONS[prediction],
                    "confidence": confidence
                })
                
                # Cleanup segment
                if os.path.exists(segment_path):
                    os.remove(segment_path)

        # Cleanup original temp file
        os.remove(tmp_path)
        
        # Aggregate results for dashboard
        summary = {}
        for r in results:
            emo = r["emotion"]
            summary[emo] = summary.get(emo, 0) + 1
            
        dominant_emotion = max(summary, key=summary.get) if summary else "unknown"
        
        return {
            "filename": file.filename,
            "dominant_emotion": dominant_emotion,
            "timeline": results,
            "distribution": summary
        }
        
    except Exception as e:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

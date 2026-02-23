import sys
import joblib
import librosa
import numpy as np

def extract_mfcc(file):
    audio, sr = librosa.load(file, sr=None)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
    return np.mean(mfcc.T, axis=0)

if len(sys.argv) < 2:
    print("Usage: python predict.py path_to_audio_file")
    sys.exit(1)

audio_path = sys.argv[1]

model = joblib.load("audio_real_fake_model.pkl")

features = extract_mfcc(audio_path).reshape(1, -1)
prediction = model.predict(features)[0]

if prediction == 1:
    print("Prediction: FAKE (AI-generated) audio")
else:
    print("Prediction: REAL (human) audio")
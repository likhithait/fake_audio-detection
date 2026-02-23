import glob
import random
import numpy as np
import librosa
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# 1. Load dataset paths
real_files = glob.glob("dataset/combined_folder/real/*.flac")
fake_files = glob.glob("dataset/combined_folder/fake/*.flac")

print("Total REAL files:", len(real_files))
print("Total FAKE files:", len(fake_files))

# 2. Shuffle and limit
random.shuffle(real_files)
random.shuffle(fake_files)

real_files = real_files[:5000]
fake_files = fake_files[:5000]

print("Using REAL:", len(real_files))
print("Using FAKE:", len(fake_files))

# 3. Feature extraction
def extract_mfcc(file):
    audio, sr = librosa.load(file, sr=None)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
    return np.mean(mfcc.T, axis=0)

# 4. Build dataset
X, y = [], []

for file in tqdm(real_files, desc="Processing REAL"):
    try:
        X.append(extract_mfcc(file))
        y.append(0)
    except:
        pass

for file in tqdm(fake_files, desc="Processing FAKE"):
    try:
        X.append(extract_mfcc(file))
        y.append(1)
    except:
        pass

X = np.array(X)
y = np.array(y)

print("X shape:", X.shape)
print("y shape:", y.shape)

# 5. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 6. Train model
model = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# 7. Evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy*100:.2f}%")

# 8. Save model
joblib.dump(model, "audio_real_fake_model.pkl")
print("Model saved as audio_real_fake_model.pkl")
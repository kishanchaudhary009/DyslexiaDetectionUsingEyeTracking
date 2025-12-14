import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ============================================================
# 1️ Load Saved Model
# ============================================================

MODEL_PATH = "imp/dyslexia_cnn_model_stable.h5"   # <-- UPDATE path
model = load_model(MODEL_PATH)

print("✅ Model Loaded Successfully!")

# Extract model required sequence length (57007)
MAX_LEN = model.input_shape[1]
print("📏 Model expects sequence length:", MAX_LEN)



# ============================================================
# 2️ Prediction Function
# ============================================================

def predict_dyslexia(csv_path):
    df = pd.read_csv(csv_path)

    # Ensure required columns exist
    try:
        arr = df[['LX', 'LY', 'RX', 'RY']].values.astype('float32')
    except:
        raise ValueError("❌ CSV must contain columns: LX, LY, RX, RY")

    # Pad EXACTLY to model expected length: 57007
    padded = pad_sequences([arr], maxlen=MAX_LEN, padding='post', dtype='float32')

    # Predict
    prob = model.predict(padded)[0][0]
    label = "Dyslexic" if prob > 0.5 else "Control"

    return label, float(prob)


# ============================================================
# 3️ Run Prediction
# ============================================================

CSV_PATH = r"eyetracking\reading_eye_data.csv"   # <-- UPDATE path

label, probability = predict_dyslexia(CSV_PATH)

print("\n===============================")
print("🔍 Prediction Result")
print("===============================")
print(f"Predicted Label : {label}")
print(f"Probability     : {probability:.4f}")
print("===============================")

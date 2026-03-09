import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import normalize
import torch
import os

DATA_PATH = "mining_dataset.csv"  
MODEL_PATH = "hybrid_priority_model.pkl"
TFIDF_PATH = "tfidf_vectorizer.pkl"
SVD_PATH = "svd_transformer.pkl"

label_mapping = {
    0: 'Blocker',
    1: 'Critical',
    2: 'Major',
    3: 'Minor',
    4: 'Optional',
    5: 'Trivial'
}

print("🔹 Loading saved LightGBM model and preprocessors...")
lgbm = joblib.load(MODEL_PATH)
tfidf = joblib.load(TFIDF_PATH)
svd = joblib.load(SVD_PATH)

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f" Dataset not found at {DATA_PATH}. Please update the DATA_PATH variable.")

print(f" Loading dataset from: {DATA_PATH}")
df = pd.read_csv(DATA_PATH)

label_col = "p_label" if "p_label" in df.columns else "priority"
if label_col not in df.columns:
    raise ValueError(" Could not find label column (p_label or priority) in dataset!")

priors = df[label_col].value_counts(normalize=True).sort_index().values
print(f" Computed class priors: {priors}")

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f" Loading SentenceTransformer (device = {device})...")
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device=device)

custom_inputs = []
print(f"\n Number of input samples: {len(custom_inputs)}")

custom_inputs = [text.lower().strip() for text in custom_inputs]

print(" Generating TF-IDF + transformer embeddings...")
tfidf_features = svd.transform(tfidf.transform(custom_inputs))
embeddings = model.encode(custom_inputs, batch_size=8, show_progress_bar=False, device=device)
hybrid_features = np.hstack((tfidf_features, embeddings)).astype(np.float32)

print(f" Hybrid feature shape: {hybrid_features.shape}")
print(" Predicting probabilities...")
raw_probs = lgbm.predict_proba(hybrid_features)

print(" Adjusting probabilities using inverse class priors...")
adjusted_probs = raw_probs / priors
adjusted_probs = normalize(adjusted_probs, norm='l1')  # renormalize

preds = np.argmax(adjusted_probs, axis=1)
pred_labels = [label_mapping.get(int(p), "Unknown") for p in preds]

print("\n Final Prediction Results:")
for i, (text, label) in enumerate(zip(custom_inputs, pred_labels)):
    print(f"\n[{i+1}] Description: {text}")
    print(f" → Predicted Priority: {label}")
    print(f" → Adjusted Probabilities: {np.round(adjusted_probs[i], 4)}")
"""
Retrain Model - Fix numpy compatibility issue
This will retrain your model quickly with the correct numpy version
"""

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib
import os

print("="*60)
print("RETRAINING MODEL - FIX NUMPY COMPATIBILITY")
print("="*60)

# Load data
print("\n📂 Loading data...")
X_train = np.load('data/X_train.npy')
X_test = np.load('data/X_test.npy')
y_train = np.load('data/y_train.npy')
y_test = np.load('data/y_test.npy')

print(f"✅ Data loaded")
print(f"   Training: {len(X_train):,} samples")
print(f"   Testing: {len(X_test):,} samples")

# Use only normal transactions for training
print("\n🔍 Filtering normal transactions...")
X_train_normal = X_train[y_train == 0]
print(f"✅ Using {len(X_train_normal):,} normal transactions")

# Build model
print("\n🏗️  Building autoencoder...")
model = MLPRegressor(
    hidden_layer_sizes=(8, 4, 8),
    activation='relu',
    solver='adam',
    max_iter=100,
    random_state=42,
    verbose=False,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=10,
    learning_rate_init=0.001
)

# Train model
print("🎯 Training model...")
model.fit(X_train_normal, X_train_normal)
print("✅ Training complete!")

# Calculate threshold
print("\n📊 Calculating detection threshold...")
train_predictions = model.predict(X_train_normal)
train_errors = np.mean(np.power(X_train_normal - train_predictions, 2), axis=1)
threshold = np.percentile(train_errors, 95)
print(f"✅ Threshold: {threshold:.4f}")

# Test model
print("\n🧪 Testing model...")
test_predictions = model.predict(X_test)
test_errors = np.mean(np.power(X_test - test_predictions, 2), axis=1)
y_pred = (test_errors > threshold).astype(int)

# Calculate metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

print("\n📈 Model Performance:")
print(f"   Accuracy:  {accuracy*100:.2f}%")
print(f"   Precision: {precision*100:.2f}%")
print(f"   Recall:    {recall*100:.2f}%")
print(f"   F1-Score:  {f1*100:.2f}%")

# Save models
print("\n💾 Saving models...")
os.makedirs('models', exist_ok=True)

joblib.dump(model, 'models/autoencoder_model.pkl')
joblib.dump(threshold, 'models/fraud_threshold.pkl')

metrics = {
    'accuracy': accuracy,
    'precision': precision,
    'recall': recall,
    'f1_score': f1,
    'threshold': threshold
}
joblib.dump(metrics, 'models/performance_metrics.pkl')

print("✅ Models saved:")
print("   - autoencoder_model.pkl")
print("   - fraud_threshold.pkl")
print("   - performance_metrics.pkl")

print("\n" + "="*60)
print("✅ MODEL RETRAINED SUCCESSFULLY!")
print("="*60)
print("\n🎉 Now restart your Streamlit app:")
print("   streamlit run streamlit_app.py")
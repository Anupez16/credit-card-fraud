"""
Create performance_metrics.pkl file manually
Simple script to fix the missing file
"""

import joblib
import os

# Create models folder if it doesn't exist
os.makedirs('models', exist_ok=True)

# Define the metrics from Step 4 results
metrics = {
    'accuracy': 0.9479,      # 94.79%
    'precision': 0.2774,     # 27.74%
    'recall': 1.0,           # 100%
    'f1_score': 0.4343,      # 43.43%
    'threshold': 0.5982      # Detection threshold
}

# Save the metrics
joblib.dump(metrics, 'models/performance_metrics.pkl')

print("="*60)
print("✅ SUCCESS!")
print("="*60)
print("\nperformance_metrics.pkl created!")
print("\nMetrics saved:")
print(f"   Accuracy:  {metrics['accuracy']*100:.2f}%")
print(f"   Precision: {metrics['precision']*100:.2f}%")
print(f"   Recall:    {metrics['recall']*100:.2f}%")
print(f"   F1-Score:  {metrics['f1_score']*100:.2f}%")
print(f"   Threshold: {metrics['threshold']:.4f}")
print("\n✅ File saved to: models/performance_metrics.pkl")
print("="*60)

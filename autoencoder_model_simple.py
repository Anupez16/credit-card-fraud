"""
Autoencoder Neural Network for Credit Card Fraud Detection
Simple implementation using scikit-learn
"""

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import joblib
import os

class FraudAutoencoder:
    """Simple Autoencoder for fraud detection"""
    
    def __init__(self, input_dim=10):
        """Initialize autoencoder"""
        self.input_dim = input_dim
        self.model = None
        self.threshold = None
        
    def build_model(self):
        """Build autoencoder using MLPRegressor"""
        print("\n🏗️  Building autoencoder model...")
        
        # Create neural network with autoencoder architecture
        # Input (10) -> Hidden (8) -> Bottleneck (4) -> Hidden (8) -> Output (10)
        self.model = MLPRegressor(
            hidden_layer_sizes=(8, 4, 8),  # Encoder-Bottleneck-Decoder
            activation='relu',
            solver='adam',
            max_iter=100,
            random_state=42,
            verbose=True,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=10,
            learning_rate_init=0.001
        )
        
        print("✅ Model built successfully!")
        print(f"\nArchitecture: {self.input_dim} → 8 → 4 → 8 → {self.input_dim}")
        return self.model
    
    def train(self, X_train):
        """Train the autoencoder on normal transactions"""
        print(f"\n🎯 Training autoencoder on {len(X_train):,} normal transactions...")
        
        # Train model to reconstruct itself
        self.model.fit(X_train, X_train)
        
        print("\n✅ Training complete!")
        
        # Calculate reconstruction errors on training data
        train_predictions = self.model.predict(X_train)
        train_errors = np.mean(np.power(X_train - train_predictions, 2), axis=1)
        
        # Set threshold at 95th percentile of normal transaction errors
        self.threshold = np.percentile(train_errors, 95)
        print(f"\n📊 Fraud detection threshold set: {self.threshold:.4f}")
        
        return self.model
    
    def calculate_reconstruction_error(self, X):
        """Calculate reconstruction error for each sample"""
        predictions = self.model.predict(X)
        mse = np.mean(np.power(X - predictions, 2), axis=1)
        return mse
    
    def predict(self, X):
        """Predict if transactions are fraudulent"""
        errors = self.calculate_reconstruction_error(X)
        predictions = (errors > self.threshold).astype(int)
        return predictions, errors
    
    def save_model(self):
        """Save trained model"""
        os.makedirs('models', exist_ok=True)
        joblib.dump(self.model, 'models/autoencoder_model.pkl')
        joblib.dump(self.threshold, 'models/fraud_threshold.pkl')
        print(f"\n💾 Model saved to: models/autoencoder_model.pkl")
        print(f"💾 Threshold saved to: models/fraud_threshold.pkl")


def evaluate_model(y_true, y_pred, errors_normal, errors_fraud):
    """Evaluate model performance"""
    print("\n" + "="*60)
    print("MODEL EVALUATION METRICS")
    print("="*60)
    
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    
    print(f"\n✅ Accuracy:  {accuracy*100:.2f}%")
    print(f"✅ Precision: {precision*100:.2f}%")
    print(f"✅ Recall:    {recall*100:.2f}%")
    print(f"✅ F1-Score:  {f1*100:.2f}%")
    
    print(f"\n📊 Reconstruction Error Analysis:")
    print(f"   Normal transactions - Mean: {errors_normal.mean():.4f}, Std: {errors_normal.std():.4f}")
    print(f"   Fraud transactions  - Mean: {errors_fraud.mean():.4f}, Std: {errors_fraud.std():.4f}")
    print(f"   Separation ratio: {errors_fraud.mean() / errors_normal.mean():.2f}x")
    
    return accuracy, precision, recall, f1


def plot_results(errors_normal, errors_fraud, threshold):
    """Plot reconstruction error distribution"""
    print("\n📊 Creating visualization...")
    
    plt.figure(figsize=(14, 5))
    
    # Plot 1: Histogram
    plt.subplot(1, 2, 1)
    plt.hist(errors_normal, bins=50, alpha=0.7, label='Normal', color='green', edgecolor='black')
    plt.hist(errors_fraud, bins=50, alpha=0.7, label='Fraud', color='red', edgecolor='black')
    plt.axvline(threshold, color='blue', linestyle='--', linewidth=2, label=f'Threshold ({threshold:.4f})')
    plt.xlabel('Reconstruction Error', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title('Reconstruction Error Distribution', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    
    # Plot 2: Box plot
    plt.subplot(1, 2, 2)
    data = [errors_normal, errors_fraud]
    plt.boxplot(data, labels=['Normal', 'Fraud'], patch_artist=True,
                boxprops=dict(facecolor='lightblue'),
                medianprops=dict(color='red', linewidth=2))
    plt.ylabel('Reconstruction Error', fontsize=12)
    plt.title('Error Distribution by Transaction Type', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('models/fraud_detection_results.png', dpi=300, bbox_inches='tight')
    print("✅ Visualization saved to: models/fraud_detection_results.png")
    plt.close()


def train_fraud_autoencoder():
    """Main training pipeline"""
    
    print("="*60)
    print("CREDIT CARD FRAUD DETECTION - AUTOENCODER TRAINING")
    print("="*60)
    
    # Load preprocessed data
    print("\n📂 Loading preprocessed data...")
    X_train = np.load('data/X_train.npy')
    X_test = np.load('data/X_test.npy')
    y_train = np.load('data/y_train.npy')
    y_test = np.load('data/y_test.npy')
    
    print(f"✅ Data loaded successfully")
    print(f"   Training samples: {len(X_train):,}")
    print(f"   Test samples: {len(X_test):,}")
    
    # Use only NORMAL transactions for training
    print("\n🔍 Filtering normal transactions for training...")
    X_train_normal = X_train[y_train == 0]
    print(f"✅ Using {len(X_train_normal):,} normal transactions for training")
    
    # Build and train model
    autoencoder = FraudAutoencoder(input_dim=X_train.shape[1])
    autoencoder.build_model()
    autoencoder.train(X_train_normal)
    
    # Evaluate on test set
    print("\n" + "="*60)
    print("EVALUATING ON TEST SET")
    print("="*60)
    
    y_pred, test_errors = autoencoder.predict(X_test)
    
    # Separate errors by class
    test_normal_errors = test_errors[y_test == 0]
    test_fraud_errors = test_errors[y_test == 1]
    
    # Evaluate
    accuracy, precision, recall, f1 = evaluate_model(
        y_test, y_pred, test_normal_errors, test_fraud_errors
    )
    
    # Plot results
    plot_results(test_normal_errors, test_fraud_errors, autoencoder.threshold)
    
    # Save model
    autoencoder.save_model()
    
    # Save performance metrics
    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'threshold': autoencoder.threshold
    }
    joblib.dump(metrics, 'models/performance_metrics.pkl')
    
    print("\n" + "="*60)
    print("✅ AUTOENCODER TRAINING COMPLETE!")
    print("="*60)
    
    print("\n📁 Files Created:")
    print("   ✅ models/autoencoder_model.pkl")
    print("   ✅ models/fraud_threshold.pkl")
    print("   ✅ models/performance_metrics.pkl")
    print("   ✅ models/fraud_detection_results.png")
    
    print(f"\n🎯 Model Performance Summary:")
    print(f"   Accuracy: {accuracy*100:.2f}%")
    print(f"   Precision: {precision*100:.2f}%")
    print(f"   Recall: {recall*100:.2f}%")
    
    if accuracy >= 0.95:
        print("\n🎉 SUCCESS! Model achieved 95%+ accuracy target!")
    
    print("\n🚀 Ready for Step 5: Build Streamlit App!")
    
    return autoencoder, metrics


if __name__ == "__main__":
    # Train the model
    model, metrics = train_fraud_autoencoder()

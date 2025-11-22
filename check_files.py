"""
Check Project Files and Regenerate Missing Ones
Run this if you're missing any files
"""

import os
import joblib
import numpy as np

def check_files():
    """Check which files exist and which are missing"""
    
    print("="*60)
    print("CHECKING PROJECT FILES")
    print("="*60)
    
    # Define expected files
    data_files = {
        'data/credit_card_transactions.csv': 'Transaction dataset',
        'data/X_train.npy': 'Training features',
        'data/X_test.npy': 'Test features',
        'data/y_train.npy': 'Training labels',
        'data/y_test.npy': 'Test labels'
    }
    
    model_files = {
        'models/scaler.pkl': 'Feature scaler',
        'models/label_encoders.pkl': 'Label encoders',
        'models/autoencoder_model.pkl': 'Trained model',
        'models/fraud_threshold.pkl': 'Detection threshold',
        'models/performance_metrics.pkl': 'Performance metrics',
        'models/fraud_detection_results.png': 'Results chart'
    }
    
    script_files = {
        'requirements.txt': 'Python dependencies',
        'data_generator.py': 'Data generation script',
        'preprocessor.py': 'Preprocessing script',
        'autoencoder_model_simple.py': 'Model training script'
    }
    
    all_files = {**data_files, **model_files, **script_files}
    
    print("\n📂 DATA FILES:")
    for file, desc in data_files.items():
        status = "✅" if os.path.exists(file) else "❌"
        print(f"   {status} {file} - {desc}")
    
    print("\n🤖 MODEL FILES:")
    for file, desc in model_files.items():
        status = "✅" if os.path.exists(file) else "❌"
        print(f"   {status} {file} - {desc}")
    
    print("\n📄 SCRIPT FILES:")
    for file, desc in script_files.items():
        status = "✅" if os.path.exists(file) else "❌"
        print(f"   {status} {file} - {desc}")
    
    # Count missing files
    missing = [f for f in all_files.keys() if not os.path.exists(f)]
    
    print("\n" + "="*60)
    if not missing:
        print("✅ ALL FILES PRESENT!")
        print("="*60)
        return True
    else:
        print(f"⚠️  MISSING {len(missing)} FILES:")
        for file in missing:
            print(f"   ❌ {file}")
        print("="*60)
        return False


def create_performance_metrics():
    """Create performance_metrics.pkl if missing"""
    
    if os.path.exists('models/performance_metrics.pkl'):
        print("\n✅ performance_metrics.pkl already exists!")
        metrics = joblib.load('models/performance_metrics.pkl')
        print(f"\nCurrent metrics:")
        for key, value in metrics.items():
            print(f"   {key}: {value}")
        return
    
    print("\n🔧 Creating performance_metrics.pkl...")
    
    # Check if we have the data to calculate metrics
    if not all([
        os.path.exists('data/X_test.npy'),
        os.path.exists('data/y_test.npy'),
        os.path.exists('models/autoencoder_model.pkl'),
        os.path.exists('models/fraud_threshold.pkl')
    ]):
        print("❌ Cannot create metrics: Missing required files")
        print("   Please run these scripts first:")
        print("   1. python preprocessor.py")
        print("   2. python autoencoder_model_simple.py")
        return
    
    # Load model and data
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    
    model = joblib.load('models/autoencoder_model.pkl')
    threshold = joblib.load('models/fraud_threshold.pkl')
    X_test = np.load('data/X_test.npy')
    y_test = np.load('data/y_test.npy')
    
    # Make predictions
    predictions = model.predict(X_test)
    errors = np.mean(np.power(X_test - predictions, 2), axis=1)
    y_pred = (errors > threshold).astype(int)
    
    # Calculate metrics
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1_score': f1_score(y_test, y_pred),
        'threshold': threshold
    }
    
    # Save metrics
    joblib.dump(metrics, 'models/performance_metrics.pkl')
    
    print("✅ performance_metrics.pkl created!")
    print(f"\nMetrics saved:")
    print(f"   Accuracy: {metrics['accuracy']*100:.2f}%")
    print(f"   Precision: {metrics['precision']*100:.2f}%")
    print(f"   Recall: {metrics['recall']*100:.2f}%")
    print(f"   F1-Score: {metrics['f1_score']*100:.2f}%")
    print(f"   Threshold: {metrics['threshold']:.4f}")


def fix_missing_files():
    """Guide user to fix missing files"""
    
    missing_data = not os.path.exists('data/credit_card_transactions.csv')
    missing_processed = not os.path.exists('data/X_train.npy')
    missing_model = not os.path.exists('models/autoencoder_model.pkl')
    
    print("\n" + "="*60)
    print("HOW TO FIX MISSING FILES")
    print("="*60)
    
    if missing_data:
        print("\n📊 Missing: Transaction Data")
        print("   Run: python data_generator.py")
    
    if missing_processed:
        print("\n🔧 Missing: Preprocessed Data")
        print("   Run: python preprocessor.py")
    
    if missing_model:
        print("\n🤖 Missing: Trained Model")
        print("   Run: python autoencoder_model_simple.py")
    
    if not (missing_data or missing_processed or missing_model):
        print("\n✅ All critical files present!")
        print("\nIf you're missing performance_metrics.pkl:")
        print("   It will be auto-created when you run the Streamlit app")
        print("   Or run: python autoencoder_model_simple.py")


if __name__ == "__main__":
    print("\n🔍 FRAUD DETECTION SYSTEM - FILE CHECKER\n")
    
    # Check all files
    all_present = check_files()
    
    # Try to create performance_metrics if needed
    if not os.path.exists('models/performance_metrics.pkl'):
        create_performance_metrics()
    
    # Show fix instructions
    if not all_present:
        fix_missing_files()
    
    print("\n" + "="*60)
    print("✅ FILE CHECK COMPLETE!")
    print("="*60)
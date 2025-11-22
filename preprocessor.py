"""
Data Preprocessor for Credit Card Fraud Detection
Cleans, scales, and prepares data for neural network training
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import joblib
import os

class DataPreprocessor:
    """Handle all data preprocessing tasks"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        
    def load_data(self, filepath='data/credit_card_transactions.csv'):
        """Load transaction data from CSV"""
        print(f"📂 Loading data from {filepath}...")
        df = pd.read_csv(filepath)
        print(f"✅ Loaded {len(df):,} transactions")
        return df
    
    def prepare_features(self, df):
        """Select and prepare features for model"""
        print("\n🔧 Preparing features...")
        
        # Select numerical features
        numerical_features = [
            'amount',
            'time_of_day',
            'day_of_week',
            'transaction_frequency',
            'distance_from_home',
            'card_present',
            'is_weekend',
            'is_night',
            'amount_log'
        ]
        
        # Select categorical features
        categorical_features = ['merchant_category']
        
        # Encode categorical features
        df_processed = df.copy()
        for col in categorical_features:
            le = LabelEncoder()
            df_processed[col + '_encoded'] = le.fit_transform(df_processed[col])
            self.label_encoders[col] = le
        
        # Combine all features
        feature_columns = numerical_features + [col + '_encoded' for col in categorical_features]
        
        X = df_processed[feature_columns].values
        y = df_processed['is_fraud'].values
        
        print(f"✅ Features prepared: {X.shape[1]} features")
        print(f"   Numerical features: {len(numerical_features)}")
        print(f"   Categorical features: {len(categorical_features)}")
        
        return X, y, feature_columns
    
    def scale_features(self, X_train, X_test):
        """Scale features to 0-1 range"""
        print("\n📊 Scaling features...")
        
        # Fit scaler on training data only
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        print(f"✅ Features scaled")
        print(f"   Training data range: [{X_train_scaled.min():.2f}, {X_train_scaled.max():.2f}]")
        print(f"   Test data range: [{X_test_scaled.min():.2f}, {X_test_scaled.max():.2f}]")
        
        return X_train_scaled, X_test_scaled
    
    def split_data(self, X, y, test_size=0.2, random_state=42):
        """Split data into training and testing sets"""
        print(f"\n✂️  Splitting data (train: {int((1-test_size)*100)}%, test: {int(test_size*100)}%)...")
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=test_size, 
            random_state=random_state,
            stratify=y  # Maintain fraud ratio in both sets
        )
        
        print(f"✅ Data split complete")
        print(f"   Training samples: {len(X_train):,}")
        print(f"   Test samples: {len(X_test):,}")
        print(f"   Training fraud cases: {y_train.sum():,} ({y_train.mean()*100:.2f}%)")
        print(f"   Test fraud cases: {y_test.sum():,} ({y_test.mean()*100:.2f}%)")
        
        return X_train, X_test, y_train, y_test
    
    def save_processed_data(self, X_train, X_test, y_train, y_test):
        """Save preprocessed data for training"""
        print("\n💾 Saving preprocessed data...")
        
        os.makedirs('data', exist_ok=True)
        os.makedirs('models', exist_ok=True)
        
        # Save numpy arrays
        np.save('data/X_train.npy', X_train)
        np.save('data/X_test.npy', X_test)
        np.save('data/y_train.npy', y_train)
        np.save('data/y_test.npy', y_test)
        
        # Save scaler
        joblib.dump(self.scaler, 'models/scaler.pkl')
        joblib.dump(self.label_encoders, 'models/label_encoders.pkl')
        
        print("✅ Data saved:")
        print(f"   data/X_train.npy ({X_train.nbytes / 1024 / 1024:.2f} MB)")
        print(f"   data/X_test.npy ({X_test.nbytes / 1024 / 1024:.2f} MB)")
        print(f"   data/y_train.npy ({y_train.nbytes / 1024:.2f} KB)")
        print(f"   data/y_test.npy ({y_test.nbytes / 1024:.2f} KB)")
        print(f"   models/scaler.pkl")
        print(f"   models/label_encoders.pkl")
    
    def show_statistics(self, X_train, X_test, y_train, y_test):
        """Display data statistics"""
        print("\n" + "="*60)
        print("DATA STATISTICS")
        print("="*60)
        
        print("\n📊 Training Set:")
        print(f"   Shape: {X_train.shape}")
        print(f"   Normal transactions: {(y_train == 0).sum():,}")
        print(f"   Fraudulent transactions: {(y_train == 1).sum():,}")
        print(f"   Fraud ratio: {y_train.mean()*100:.2f}%")
        
        print("\n📊 Test Set:")
        print(f"   Shape: {X_test.shape}")
        print(f"   Normal transactions: {(y_test == 0).sum():,}")
        print(f"   Fraudulent transactions: {(y_test == 1).sum():,}")
        print(f"   Fraud ratio: {y_test.mean()*100:.2f}%")
        
        print("\n📊 Feature Statistics:")
        print(f"   Number of features: {X_train.shape[1]}")
        print(f"   Feature mean: {X_train.mean():.4f}")
        print(f"   Feature std: {X_train.std():.4f}")


def preprocess_data():
    """Main preprocessing pipeline"""
    
    print("="*60)
    print("CREDIT CARD FRAUD DETECTION - DATA PREPROCESSING")
    print("="*60)
    
    # Initialize preprocessor
    preprocessor = DataPreprocessor()
    
    # Load data
    df = preprocessor.load_data()
    
    # Prepare features
    X, y, feature_columns = preprocessor.prepare_features(df)
    
    # Split data
    X_train, X_test, y_train, y_test = preprocessor.split_data(X, y)
    
    # Scale features
    X_train_scaled, X_test_scaled = preprocessor.scale_features(X_train, X_test)
    
    # Save processed data
    preprocessor.save_processed_data(X_train_scaled, X_test_scaled, y_train, y_test)
    
    # Show statistics
    preprocessor.show_statistics(X_train_scaled, X_test_scaled, y_train, y_test)
    
    print("\n" + "="*60)
    print("✅ PREPROCESSING COMPLETE!")
    print("="*60)
    print("\n🎉 Ready for Step 4: Building the Autoencoder Model!")
    
    return X_train_scaled, X_test_scaled, y_train, y_test


if __name__ == "__main__":
    # Run preprocessing
    X_train, X_test, y_train, y_test = preprocess_data()

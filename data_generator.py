"""
Credit Card Transaction Data Generator
Generates 50,000+ realistic transactions with fraud patterns
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random
import os

class TransactionDataGenerator:
    """Generate synthetic credit card transaction data"""
    
    def __init__(self, n_samples=50000, fraud_ratio=0.02):
        """
        Initialize data generator
        
        Args:
            n_samples: Total number of transactions (default: 50,000)
            fraud_ratio: Proportion of fraudulent transactions (default: 2%)
        """
        self.n_samples = n_samples
        self.fraud_ratio = fraud_ratio
        self.n_fraud = int(n_samples * fraud_ratio)
        self.n_normal = n_samples - self.n_fraud
        
        print(f"Generating {n_samples:,} transactions...")
        print(f"Normal transactions: {self.n_normal:,}")
        print(f"Fraudulent transactions: {self.n_fraud:,}")
        
    def generate_data(self):
        """Generate complete transaction dataset"""
        
        print("\n[1/4] Generating normal transactions...")
        normal_transactions = self._generate_normal_transactions()
        
        print("[2/4] Generating fraudulent transactions...")
        fraud_transactions = self._generate_fraud_transactions()
        
        print("[3/4] Combining and shuffling data...")
        all_transactions = pd.concat([normal_transactions, fraud_transactions], ignore_index=True)
        all_transactions = all_transactions.sample(frac=1, random_state=42).reset_index(drop=True)
        
        print("[4/4] Adding transaction IDs and timestamps...")
        all_transactions['transaction_id'] = [f'TXN_{i:08d}' for i in range(len(all_transactions))]
        all_transactions['timestamp'] = self._generate_timestamps(len(all_transactions))
        
        return all_transactions
    
    def _generate_normal_transactions(self):
        """Generate normal transaction patterns"""
        
        data = {
            # Normal spending amounts (log-normal distribution)
            'amount': np.random.lognormal(mean=3.5, sigma=1.2, size=self.n_normal),
            
            # Normal business hours (peak around 2 PM)
            'time_of_day': np.random.normal(loc=14, scale=4, size=self.n_normal) % 24,
            
            # Random day of week
            'day_of_week': np.random.randint(0, 7, size=self.n_normal),
            
            # Common merchant categories
            'merchant_category': np.random.choice(
                ['grocery', 'restaurant', 'gas', 'retail', 'online'], 
                size=self.n_normal, 
                p=[0.3, 0.25, 0.15, 0.2, 0.1]
            ),
            
            # Normal transaction frequency
            'transaction_frequency': np.random.poisson(lam=5, size=self.n_normal),
            
            # Normal distance from home
            'distance_from_home': np.random.exponential(scale=10, size=self.n_normal),
            
            # Mostly card present transactions
            'card_present': np.random.choice([0, 1], size=self.n_normal, p=[0.3, 0.7]),
            
            # Not fraud
            'is_fraud': 0
        }
        
        df = pd.DataFrame(data)
        
        # Add derived features
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        df['is_night'] = ((df['time_of_day'] < 6) | (df['time_of_day'] > 22)).astype(int)
        df['amount_log'] = np.log1p(df['amount'])
        
        # Clip values to realistic ranges
        df['amount'] = df['amount'].clip(1, 5000)
        df['distance_from_home'] = df['distance_from_home'].clip(0, 100)
        
        return df
    
    def _generate_fraud_transactions(self):
        """Generate fraudulent transaction patterns with anomalies"""
        
        # Split fraud into two types
        half = self.n_fraud // 2
        
        data = {
            # Unusual amounts (very high or very low)
            'amount': np.concatenate([
                np.random.uniform(1000, 5000, half),  # Large amounts
                np.random.uniform(1, 10, self.n_fraud - half)  # Multiple small amounts
            ]),
            
            # Unusual times (late night/early morning)
            'time_of_day': np.concatenate([
                np.random.uniform(0, 4, half),
                np.random.uniform(22, 24, self.n_fraud - half)
            ]),
            
            'day_of_week': np.random.randint(0, 7, size=self.n_fraud),
            
            # Different merchant categories for fraud
            'merchant_category': np.random.choice(
                ['online', 'retail', 'gas', 'jewelry', 'electronics'], 
                size=self.n_fraud,
                p=[0.4, 0.25, 0.15, 0.1, 0.1]
            ),
            
            # Higher transaction frequency (rapid succession)
            'transaction_frequency': np.random.poisson(lam=15, size=self.n_fraud),
            
            # Unusual distances (far from home)
            'distance_from_home': np.random.uniform(50, 100, size=self.n_fraud),
            
            # More likely card-not-present (online fraud)
            'card_present': np.random.choice([0, 1], size=self.n_fraud, p=[0.8, 0.2]),
            
            # Is fraud
            'is_fraud': 1
        }
        
        df = pd.DataFrame(data)
        
        # Add derived features
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        df['is_night'] = ((df['time_of_day'] < 6) | (df['time_of_day'] > 22)).astype(int)
        df['amount_log'] = np.log1p(df['amount'])
        
        return df
    
    def _generate_timestamps(self, n):
        """Generate realistic timestamps for transactions"""
        start_date = datetime(2024, 8, 1)
        end_date = datetime(2024, 11, 1)
        
        timestamps = []
        for _ in range(n):
            random_date = start_date + timedelta(
                seconds=random.randint(0, int((end_date - start_date).total_seconds()))
            )
            timestamps.append(random_date)
        
        return sorted(timestamps)


def create_dataset(save_path='data/credit_card_transactions.csv'):
    """Main function to create and save dataset"""
    
    # Create data directory if it doesn't exist
    os.makedirs('data', exist_ok=True)
    
    # Generate data
    generator = TransactionDataGenerator(n_samples=50000, fraud_ratio=0.02)
    df = generator.generate_data()
    
    # Save to CSV
    print(f"\n💾 Saving data to {save_path}...")
    df.to_csv(save_path, index=False)
    
    # Display statistics
    print("\n" + "="*60)
    print("✅ DATA GENERATION COMPLETE!")
    print("="*60)
    print(f"\nTotal transactions: {len(df):,}")
    print(f"Normal transactions: {(df['is_fraud'] == 0).sum():,}")
    print(f"Fraudulent transactions: {(df['is_fraud'] == 1).sum():,}")
    print(f"Fraud percentage: {(df['is_fraud'].mean() * 100):.2f}%")
    print(f"\nFile saved: {save_path}")
    print(f"File size: {os.path.getsize(save_path) / 1024 / 1024:.2f} MB")
    
    # Show sample data
    print("\n" + "="*60)
    print("SAMPLE DATA (First 5 rows)")
    print("="*60)
    print(df.head())
    
    print("\n" + "="*60)
    print("DATA STATISTICS")
    print("="*60)
    print(df.describe())
    
    return df


if __name__ == "__main__":
    # Run data generation
    df = create_dataset()
    print("\n🎉 Ready for Step 3: Data Preprocessing!")

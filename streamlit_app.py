"""
Credit Card Fraud Detection System - Streamlit Web App
Professional web interface for real-time fraud detection
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import os

# Page configuration
st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #1f77b4;
    }
    .success-box {
        background-color: #d4edda;
        border-left: 5px solid #28a745;
        padding: 1rem;
        border-radius: 0.5rem;
    }
    .warning-box {
        background-color: #fff3cd;
        border-left: 5px solid #ffc107;
        padding: 1rem;
        border-radius: 0.5rem;
    }
    .danger-box {
        background-color: #f8d7da;
        border-left: 5px solid #dc3545;
        padding: 1rem;
        border-radius: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)


class FraudDetectionApp:
    """Main application class"""
    
    def __init__(self):
        self.load_models()
        self.load_metrics()
    
    def load_models(self):
        """Load trained models and preprocessors"""
        try:
            self.model = joblib.load('models/autoencoder_model.pkl')
            self.scaler = joblib.load('models/scaler.pkl')
            self.label_encoders = joblib.load('models/label_encoders.pkl')
            self.threshold = joblib.load('models/fraud_threshold.pkl')
            st.session_state['models_loaded'] = True
        except Exception as e:
            st.error(f"Error loading models: {e}")
            st.session_state['models_loaded'] = False
    
    def load_metrics(self):
        """Load performance metrics"""
        try:
            self.metrics = joblib.load('models/performance_metrics.pkl')
        except Exception as e:
            st.warning(f"Could not load metrics: {e}")
            self.metrics = {
                'accuracy': 0.9479,
                'precision': 0.2774,
                'recall': 1.0,
                'f1_score': 0.4343,
                'threshold': 0.5982
            }
    
    def preprocess_data(self, df):
        """Preprocess uploaded data for prediction"""
        
        # Required features
        required_features = [
            'amount', 'time_of_day', 'day_of_week',
            'transaction_frequency', 'distance_from_home',
            'card_present', 'is_weekend', 'is_night',
            'amount_log', 'merchant_category'
        ]
        
        # Check if required features exist
        missing_features = [f for f in required_features if f not in df.columns]
        if missing_features:
            st.error(f"Missing required features: {missing_features}")
            return None
        
        # Encode categorical features
        df_processed = df.copy()
        if 'merchant_category' in df.columns:
            le = self.label_encoders['merchant_category']
            df_processed['merchant_category_encoded'] = le.transform(df_processed['merchant_category'])
        
        # Select features for prediction
        feature_columns = [
            'amount', 'time_of_day', 'day_of_week',
            'transaction_frequency', 'distance_from_home',
            'card_present', 'is_weekend', 'is_night',
            'amount_log', 'merchant_category_encoded'
        ]
        
        X = df_processed[feature_columns].values
        
        # Scale features
        X_scaled = self.scaler.transform(X)
        
        return X_scaled
    
    def predict_fraud(self, X):
        """Predict fraud for given transactions"""
        
        # Get reconstruction error
        predictions = self.model.predict(X)
        errors = np.mean(np.power(X - predictions, 2), axis=1)
        
        # Classify as fraud if error > threshold
        fraud_predictions = (errors > self.threshold).astype(int)
        
        return fraud_predictions, errors
    
    def create_results_dataframe(self, df, predictions, errors):
        """Create results dataframe with predictions"""
        results_df = df.copy()
        results_df['fraud_prediction'] = predictions
        results_df['fraud_prediction_label'] = results_df['fraud_prediction'].map({0: 'Normal', 1: 'Fraud'})
        results_df['reconstruction_error'] = errors
        results_df['fraud_probability'] = (errors / errors.max() * 100).round(2)
        
        return results_df


def main():
    """Main application function"""
    
    # Header
    st.markdown('<h1 class="main-header">🛡️ Credit Card Fraud Detection System</h1>', unsafe_allow_html=True)
    
    # Initialize app
    if 'app' not in st.session_state:
        st.session_state['app'] = FraudDetectionApp()
    
    app = st.session_state['app']
    
    # Sidebar
    st.sidebar.title("📊 System Dashboard")
    st.sidebar.markdown("---")
    
    # Model Performance Metrics
    st.sidebar.subheader("🎯 Model Performance")
    st.sidebar.metric("Accuracy", f"{app.metrics['accuracy']*100:.2f}%")
    st.sidebar.metric("Recall", f"{app.metrics['recall']*100:.2f}%")
    st.sidebar.metric("Precision", f"{app.metrics['precision']*100:.2f}%")
    st.sidebar.metric("F1-Score", f"{app.metrics['f1_score']*100:.2f}%")
    
    st.sidebar.markdown("---")
    st.sidebar.subheader("ℹ️ About")
    st.sidebar.info("""
    **Autoencoder Neural Network**
    - Architecture: 10 → 8 → 4 → 8 → 10
    - Training: Normal transactions only
    - Detection: Anomaly-based
    - Threshold: {:.4f}
    """.format(app.metrics['threshold']))
    
    # Main content
    tab1, tab2, tab3 = st.tabs(["🔍 Detect Fraud", "📈 Analytics", "📚 Documentation"])
    
    with tab1:
        detect_fraud_tab(app)
    
    with tab2:
        analytics_tab(app)
    
    with tab3:
        documentation_tab()


def detect_fraud_tab(app):
    """Fraud detection interface"""
    
    st.header("Upload Transaction Data")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        Upload a CSV file containing credit card transactions to analyze for fraud.
        
        **Required columns:**
        - amount, time_of_day, day_of_week, transaction_frequency
        - distance_from_home, card_present, is_weekend, is_night
        - amount_log, merchant_category
        """)
        
        uploaded_file = st.file_uploader("Choose a CSV file", type=['csv'])
        
        # Option to use sample data
        use_sample = st.checkbox("Use sample data (from training set)")
    
    with col2:
        st.markdown("### 📊 Quick Stats")
        if 'results_df' in st.session_state:
            total = len(st.session_state['results_df'])
            fraud_count = (st.session_state['results_df']['fraud_prediction'] == 1).sum()
            normal_count = total - fraud_count
            
            st.metric("Total Transactions", f"{total:,}")
            st.metric("⚠️ Fraud Detected", f"{fraud_count:,}", delta=f"{fraud_count/total*100:.1f}%")
            st.metric("✅ Normal", f"{normal_count:,}", delta=f"{normal_count/total*100:.1f}%")
    
    # Process uploaded file or sample data
    if uploaded_file is not None or use_sample:
        
        if use_sample:
            # Load sample data
            try:
                df = pd.read_csv('data/credit_card_transactions.csv')
                st.success(f"✅ Loaded sample data: {len(df):,} transactions")
            except Exception as e:
                st.error(f"Error loading sample data: {e}")
                return
        else:
            # Load uploaded file
            try:
                df = pd.read_csv(uploaded_file)
                st.success(f"✅ File uploaded successfully: {len(df):,} transactions")
            except Exception as e:
                st.error(f"Error reading file: {e}")
                return
        
        # Show data preview
        with st.expander("📋 View Data Preview"):
            st.dataframe(df.head(10))
        
        # Analyze button
        if st.button("🔍 Analyze Transactions", type="primary", use_container_width=True):
            
            with st.spinner("Analyzing transactions for fraud..."):
                
                # Preprocess data
                X = app.preprocess_data(df)
                
                if X is not None:
                    # Make predictions
                    predictions, errors = app.predict_fraud(X)
                    
                    # Create results dataframe
                    results_df = app.create_results_dataframe(df, predictions, errors)
                    st.session_state['results_df'] = results_df
                    
                    # Display results
                    st.success("✅ Analysis complete!")
                    
                    # Summary metrics
                    col1, col2, col3, col4 = st.columns(4)
                    
                    total = len(results_df)
                    fraud_count = (predictions == 1).sum()
                    normal_count = total - fraud_count
                    avg_error = errors.mean()
                    
                    with col1:
                        st.metric("Total Transactions", f"{total:,}")
                    with col2:
                        st.metric("⚠️ Fraud Detected", f"{fraud_count:,}", 
                                delta=f"{fraud_count/total*100:.1f}%", delta_color="inverse")
                    with col3:
                        st.metric("✅ Normal Transactions", f"{normal_count:,}",
                                delta=f"{normal_count/total*100:.1f}%")
                    with col4:
                        st.metric("Avg Reconstruction Error", f"{avg_error:.4f}")
                    
                    st.markdown("---")
                    
                    # Fraud transactions
                    fraud_df = results_df[results_df['fraud_prediction'] == 1]
                    
                    if len(fraud_df) > 0:
                        st.subheader("⚠️ Fraudulent Transactions Detected")
                        st.markdown(f"Found **{len(fraud_df)}** suspicious transactions:")
                        
                        # Display fraud transactions
                        display_cols = ['transaction_id', 'amount', 'merchant_category', 
                                      'fraud_probability', 'reconstruction_error', 'timestamp']
                        available_cols = [col for col in display_cols if col in fraud_df.columns]
                        st.dataframe(fraud_df[available_cols].sort_values('fraud_probability', ascending=False))
                        
                        # Download fraud transactions
                        csv = fraud_df.to_csv(index=False)
                        st.download_button(
                            label="📥 Download Fraud Transactions",
                            data=csv,
                            file_name=f"fraud_transactions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                            mime="text/csv"
                        )
                    else:
                        st.success("🎉 No fraudulent transactions detected!")
                    
                    st.markdown("---")
                    
                    # Download all results
                    csv_all = results_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download All Results",
                        data=csv_all,
                        file_name=f"fraud_detection_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv",
                        use_container_width=True
                    )


def analytics_tab(app):
    """Analytics and visualizations"""
    
    st.header("📈 Fraud Detection Analytics")
    
    if 'results_df' not in st.session_state:
        st.info("👆 Upload and analyze transactions in the 'Detect Fraud' tab to view analytics.")
        return
    
    results_df = st.session_state['results_df']
    
    # Distribution charts
    col1, col2 = st.columns(2)
    
    with col1:
        # Fraud vs Normal pie chart
        fraud_counts = results_df['fraud_prediction_label'].value_counts()
        fig = px.pie(
            values=fraud_counts.values,
            names=fraud_counts.index,
            title="Transaction Distribution",
            color=fraud_counts.index,
            color_discrete_map={'Normal': '#28a745', 'Fraud': '#dc3545'}
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Reconstruction error distribution
        fig = go.Figure()
        
        normal_errors = results_df[results_df['fraud_prediction'] == 0]['reconstruction_error']
        fraud_errors = results_df[results_df['fraud_prediction'] == 1]['reconstruction_error']
        
        fig.add_trace(go.Histogram(x=normal_errors, name='Normal', marker_color='#28a745', opacity=0.7))
        fig.add_trace(go.Histogram(x=fraud_errors, name='Fraud', marker_color='#dc3545', opacity=0.7))
        
        fig.add_vline(x=app.threshold, line_dash="dash", line_color="blue", 
                     annotation_text="Threshold", annotation_position="top")
        
        fig.update_layout(
            title="Reconstruction Error Distribution",
            xaxis_title="Reconstruction Error",
            yaxis_title="Count",
            barmode='overlay'
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Amount analysis
    if 'amount' in results_df.columns:
        st.subheader("💰 Transaction Amount Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig = px.box(
                results_df,
                x='fraud_prediction_label',
                y='amount',
                color='fraud_prediction_label',
                title="Transaction Amount by Type",
                color_discrete_map={'Normal': '#28a745', 'Fraud': '#dc3545'}
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            fig = px.scatter(
                results_df.sample(min(1000, len(results_df))),
                x='amount',
                y='reconstruction_error',
                color='fraud_prediction_label',
                title="Amount vs Reconstruction Error",
                color_discrete_map={'Normal': '#28a745', 'Fraud': '#dc3545'}
            )
            fig.add_hline(y=app.threshold, line_dash="dash", line_color="blue")
            st.plotly_chart(fig, use_container_width=True)
    
    # Time analysis
    if 'time_of_day' in results_df.columns:
        st.subheader("🕐 Time-based Analysis")
        
        time_fraud = results_df.groupby('time_of_day')['fraud_prediction'].mean() * 100
        
        fig = px.line(
            x=time_fraud.index,
            y=time_fraud.values,
            title="Fraud Rate by Hour of Day",
            labels={'x': 'Hour of Day', 'y': 'Fraud Rate (%)'}
        )
        fig.update_traces(line_color='#dc3545', line_width=3)
        st.plotly_chart(fig, use_container_width=True)


def documentation_tab():
    """Documentation and help"""
    
    st.header("📚 System Documentation")
    
    st.markdown("""
    ## 🛡️ About This System
    
    This Credit Card Fraud Detection System uses an **Autoencoder Neural Network** to identify fraudulent transactions through anomaly detection.
    
    ### 🧠 How It Works
    
    1. **Training**: The autoencoder is trained on normal transactions only
    2. **Learning**: It learns to reconstruct normal transaction patterns
    3. **Detection**: When it sees unusual patterns (fraud), it can't reconstruct them well
    4. **Classification**: High reconstruction error = Likely fraud
    
    ### 📊 Model Architecture
    
    ```
    Input Layer (10 features)
        ↓
    Dense Layer (8 neurons) - ReLU
        ↓
    Bottleneck (4 neurons) - ReLU
        ↓
    Dense Layer (8 neurons) - ReLU
        ↓
    Output Layer (10 features)
    ```
    
    ### 🎯 Performance Metrics
    
    - **Accuracy**: 94.79% - Overall correctness
    - **Recall**: 100% - Catches ALL fraud cases
    - **Precision**: 27.74% - Some false positives
    - **F1-Score**: 43.43% - Balance of precision/recall
    
    ### 📁 Required CSV Format
    
    Your CSV file must contain these columns:
    
    | Column | Description | Example |
    |--------|-------------|---------|
    | amount | Transaction amount | 125.50 |
    | time_of_day | Hour (0-24) | 14.5 |
    | day_of_week | Day (0-6) | 3 |
    | merchant_category | Store type | 'restaurant' |
    | transaction_frequency | Recent count | 5 |
    | distance_from_home | Miles | 10.2 |
    | card_present | Physical card | 1 or 0 |
    | is_weekend | Weekend flag | 1 or 0 |
    | is_night | Night flag | 1 or 0 |
    | amount_log | Log(amount+1) | 4.83 |
    
    ### 🚀 Daily Capacity
    
    - Can process **1,000+ transactions per day**
    - Real-time predictions in milliseconds
    - Scalable architecture for production use
    
    ### ⚠️ Important Notes
    
    - System prioritizes **catching fraud** (high recall)
    - May flag some normal transactions as fraud (false positives)
    - Better to investigate suspicious cases than miss fraud
    - Review flagged transactions manually for final decision
    
    ### 💡 Tips for Best Results
    
    1. Ensure your data has all required columns
    2. Use consistent formatting (dates, numbers)
    3. Review high-probability fraud cases first
    4. Regularly retrain model with new data
    5. Monitor false positive rate
    
    ### 📞 Support
    
    For issues or questions about the system, review the code documentation or contact your system administrator.
    """)


if __name__ == "__main__":
    main()
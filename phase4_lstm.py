# phase4_lstm.py
"""
Phase 4: Deep Learning with LSTM
Predicts next 6 hours based on previous 24 hours
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import joblib
import warnings
warnings.filterwarnings('ignore')

class LSTMForecaster:
    def __init__(self, data_path='data/processed_data.csv'):
        """Initialize with processed data"""
        self.df = pd.read_csv(data_path, index_col='Datetime', parse_dates=True)
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.model = None
        
    def prepare_sequences(self, target_col='PJME_MW', 
                         lookback=24, forecast_horizon=6, test_days=30):
        """
        Create sequences for LSTM training
        lookback: number of hours to look back
        forecast_horizon: number of hours to predict ahead
        """
        print("\n" + "="*60)
        print("PREPARING LSTM SEQUENCES")
        print("="*60)
        
        # Extract and scale data
        data = self.df[target_col].values.reshape(-1, 1)
        scaled_data = self.scaler.fit_transform(data)
        
        # Create sequences
        X, y = [], []
        for i in range(lookback, len(scaled_data) - forecast_horizon + 1):
            X.append(scaled_data[i-lookback:i, 0])
            y.append(scaled_data[i:i+forecast_horizon, 0])
        
        X = np.array(X)
        y = np.array(y)
        
        # Reshape for LSTM [samples, timesteps, features]
        X = X.reshape(X.shape[0], X.shape[1], 1)
        
        # Split train/test
        test_size = test_days * 24
        split_idx = len(X) - test_size
        
        self.X_train = X[:split_idx]
        self.X_test = X[split_idx:]
        self.y_train = y[:split_idx]
        self.y_test = y[split_idx:]
        
        # Store parameters
        self.lookback = lookback
        self.forecast_horizon = forecast_horizon
        
        print(f"Lookback window: {lookback} hours")
        print(f"Forecast horizon: {forecast_horizon} hours")
        print(f"Training sequences: {len(self.X_train)}")
        print(f"Test sequences: {len(self.X_test)}")
        print(f"Input shape: {self.X_train.shape}")
        print(f"Output shape: {self.y_train.shape}")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def build_model(self, units=64, dropout_rate=0.2):
        """Build LSTM architecture"""
        print("\n" + "="*60)
        print("BUILDING LSTM MODEL")
        print("="*60)
        
        self.model = Sequential([
            # First LSTM layer
            LSTM(units, return_sequences=True, 
                 input_shape=(self.lookback, 1)),
            Dropout(dropout_rate),
            
            # Second LSTM layer
            LSTM(units // 2, return_sequences=False),
            Dropout(dropout_rate),
            
            # Dense layers
            Dense(32, activation='relu'),
            Dropout(dropout_rate / 2),
            Dense(self.forecast_horizon)
        ])
        
        # Compile model
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )
        
        print("✓ Model architecture:")
        self.model.summary()
        
        return self.model
    
    def train_model(self, epochs=50, batch_size=32):
        """Train LSTM model with callbacks"""
        print("\n" + "="*60)
        print("TRAINING LSTM MODEL")
        print("="*60)
        
        # Define callbacks
        early_stop = EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        )
        
        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
        
        # Train model
        print(f"Training for up to {epochs} epochs...")
        self.history = self.model.fit(
            self.X_train, self.y_train,
            validation_split=0.2,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stop, reduce_lr],
            verbose=1
        )
        
        print("✓ Model training completed!")
        
        return self.history
    
    def make_forecast(self):
        """Generate forecasts for test set"""
        print("\n" + "="*60)
        print("GENERATING FORECASTS")
        print("="*60)
        
        # Predict
        y_pred_scaled = self.model.predict(self.X_test, verbose=0)
        
        # Inverse transform to original scale
        y_pred = self.scaler.inverse_transform(y_pred_scaled)
        y_true = self.scaler.inverse_transform(self.y_test)
        
        # Store results (flatten for easier comparison)
        self.predictions = y_pred
        self.actuals = y_true
        
        print(f"✓ Generated predictions for {len(y_pred)} sequences")
        print(f"  Each sequence predicts {self.forecast_horizon} hours ahead")
        
        return y_pred, y_true
    
    def evaluate_model(self):
        """Calculate evaluation metrics"""
        print("\n" + "="*60)
        print("MODEL EVALUATION")
        print("="*60)
        
        # Flatten predictions for overall metrics
        y_true_flat = self.actuals.flatten()
        y_pred_flat = self.predictions.flatten()
        
        # Calculate metrics
        mae = mean_absolute_error(y_true_flat, y_pred_flat)
        rmse = np.sqrt(mean_squared_error(y_true_flat, y_pred_flat))
        mape = np.mean(np.abs((y_true_flat - y_pred_flat) / y_true_flat)) * 100
        
        self.metrics = {
            'MAE': mae,
            'RMSE': rmse,
            'MAPE': mape
        }
        
        print(f"Overall Performance:")
        print(f"Mean Absolute Error (MAE): {mae:.2f} MW")
        print(f"Root Mean Squared Error (RMSE): {rmse:.2f} MW")
        print(f"Mean Absolute Percentage Error (MAPE): {mape:.2f}%")
        
        # Per-horizon metrics
        print(f"\nPer-Horizon Performance:")
        for h in range(self.forecast_horizon):
            mae_h = mean_absolute_error(self.actuals[:, h], self.predictions[:, h])
            print(f"  Hour +{h+1}: MAE = {mae_h:.2f} MW")
        
        return self.metrics
    
    def visualize_results(self):
        """Visualize training history and predictions"""
        print("\n" + "="*60)
        print("CREATING VISUALIZATIONS")
        print("="*60)
        
        # Plot 1: Training history
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        axes[0].plot(self.history.history['loss'], label='Training Loss')
        axes[0].plot(self.history.history['val_loss'], label='Validation Loss')
        axes[0].set_title('Model Loss During Training')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss (MSE)')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        axes[1].plot(self.history.history['mae'], label='Training MAE')
        axes[1].plot(self.history.history['val_mae'], label='Validation MAE')
        axes[1].set_title('Model MAE During Training')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('MAE')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('outputs/lstm_training.png', dpi=300, bbox_inches='tight')
        print("✓ Training history saved to 'outputs/lstm_training.png'")
        
        # Plot 2: Predictions vs Actuals (sample sequences)
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        axes = axes.flatten()
        
        # Show first 6 sequences
        for i in range(min(6, len(self.predictions))):
            axes[i].plot(range(1, self.forecast_horizon + 1), 
                        self.actuals[i], 
                        marker='o', label='Actual', linewidth=2)
            axes[i].plot(range(1, self.forecast_horizon + 1), 
                        self.predictions[i], 
                        marker='s', label='Predicted', linewidth=2)
            axes[i].set_title(f'Sequence {i+1}')
            axes[i].set_xlabel('Hours Ahead')
            axes[i].set_ylabel('Energy (MW)')
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('outputs/lstm_predictions.png', dpi=300, bbox_inches='tight')
        print("✓ Predictions plot saved to 'outputs/lstm_predictions.png'")
        
        # Plot 3: Continuous prediction visualization
        fig, ax = plt.subplots(figsize=(16, 6))
        
        # Take first 100 predictions and plot them continuously
        n_show = min(100, len(self.predictions))
        continuous_actual = []
        continuous_pred = []
        
        for i in range(n_show):
            continuous_actual.extend(self.actuals[i])
            continuous_pred.extend(self.predictions[i])
        
        ax.plot(continuous_actual[:200], label='Actual', alpha=0.7, linewidth=2)
        ax.plot(continuous_pred[:200], label='LSTM Prediction', alpha=0.7, linewidth=2)
        ax.set_title('LSTM Continuous Predictions (First 200 hours)')
        ax.set_xlabel('Hours')
        ax.set_ylabel('Energy Consumption (MW)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('outputs/lstm_continuous.png', dpi=300, bbox_inches='tight')
        print("✓ Continuous plot saved to 'outputs/lstm_continuous.png'")
    
    def compare_all_models(self):
        """Compare LSTM with SARIMA and Prophet"""
        print("\n" + "="*60)
        print("COMPARING ALL MODELS")
        print("="*60)
        
        try:
            sarima_metrics = pd.read_csv('outputs/sarima_metrics.csv')
            prophet_metrics = pd.read_csv('outputs/prophet_metrics.csv')
            
            comparison = pd.DataFrame({
                'Model': ['SARIMA', 'Prophet', 'LSTM'],
                'MAE': [
                    sarima_metrics['MAE'].values[0],
                    prophet_metrics['MAE'].values[0],
                    self.metrics['MAE']
                ],
                'RMSE': [
                    sarima_metrics['RMSE'].values[0],
                    prophet_metrics['RMSE'].values[0],
                    self.metrics['RMSE']
                ],
                'MAPE': [
                    sarima_metrics['MAPE'].values[0],
                    prophet_metrics['MAPE'].values[0],
                    self.metrics['MAPE']
                ]
            })
            
            print("\nFinal Model Comparison:")
            print(comparison.to_string(index=False))
            
            # Visualize
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            metrics_names = ['MAE', 'RMSE', 'MAPE']
            colors = ['steelblue', 'coral', 'lightgreen']
            
            for idx, metric in enumerate(metrics_names):
                axes[idx].bar(comparison['Model'], 
                            comparison[metric], 
                            color=colors)
                axes[idx].set_title(f'{metric} Comparison')
                axes[idx].set_ylabel(metric)
                axes[idx].grid(True, alpha=0.3, axis='y')
                axes[idx].tick_params(axis='x', rotation=15)
            
            plt.tight_layout()
            plt.savefig('outputs/all_models_comparison.png', dpi=300, bbox_inches='tight')
            print("✓ Final comparison saved to 'outputs/all_models_comparison.png'")
            
            # Save comparison
            comparison.to_csv('outputs/final_model_comparison.csv', index=False)
            
            return comparison
            
        except FileNotFoundError as e:
            print(f"⚠ Could not load all model metrics: {e}")
            return None
    
    def save_model(self, model_path='models/lstm_model.h5'):
        """Save trained model"""
        import os
        os.makedirs('models', exist_ok=True)
        
        self.model.save(model_path)
        joblib.dump(self.scaler, 'models/lstm_scaler.pkl')
        
        # Save metrics
        metrics_df = pd.DataFrame([self.metrics])
        metrics_df.to_csv('outputs/lstm_metrics.csv', index=False)
        
        print(f"\n✓ Model saved to '{model_path}'")
        print(f"✓ Scaler saved to 'models/lstm_scaler.pkl'")
        print(f"✓ Metrics saved to 'outputs/lstm_metrics.csv'")


# Main execution
if __name__ == "__main__":
    # Set random seeds for reproducibility
    np.random.seed(42)
    tf.random.set_seed(42)
    
    # Initialize forecaster
    forecaster = LSTMForecaster('data/processed_data.csv')
    
    # Execute pipeline
    forecaster.prepare_sequences(lookback=24, forecast_horizon=6, test_days=30)
    forecaster.build_model(units=64, dropout_rate=0.2)
    forecaster.train_model(epochs=50, batch_size=32)
    forecaster.make_forecast()
    forecaster.evaluate_model()
    forecaster.visualize_results()
    forecaster.compare_all_models()
    forecaster.save_model()
    
    print("\n" + "="*60)
    print("PHASE 4 COMPLETED SUCCESSFULLY!")
    print("="*60)
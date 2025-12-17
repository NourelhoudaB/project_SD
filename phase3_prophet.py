# phase3_prophet.py
"""
Phase 3: Multivariate Forecasting with Prophet
Adds temperature as external regressor
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error
import requests
import joblib
import warnings
warnings.filterwarnings('ignore')

class ProphetForecaster:
    def __init__(self, data_path='data/processed_data.csv'):
        """Initialize with processed data"""
        self.df = pd.read_csv(data_path, index_col='Datetime', parse_dates=True)
        self.model = None
        self.forecast_results = None
        
    def add_temperature_data(self, method='synthetic'):
        """
        Add temperature data as external regressor
        Options: 'synthetic' (for demo) or 'api' (requires API key)
        """
        print("\n" + "="*60)
        print("ADDING TEMPERATURE DATA")
        print("="*60)
        
        if method == 'synthetic':
            # Generate synthetic temperature with realistic patterns
            # Base temperature with seasonal variation
            hours = np.arange(len(self.df))
            
            # Daily cycle (cooler at night, warmer during day)
            daily_cycle = 10 * np.sin(2 * np.pi * hours / 24 - np.pi/2)
            
            # Annual cycle (summer/winter)
            annual_cycle = 15 * np.sin(2 * np.pi * hours / (24 * 365) - np.pi/2)
            
            # Base temperature + cycles + random noise
            base_temp = 15  # ~15°C average
            noise = np.random.normal(0, 3, len(self.df))
            
            self.df['temperature'] = base_temp + daily_cycle + annual_cycle + noise
            
            print("✓ Synthetic temperature data generated")
            print(f"  Temperature range: {self.df['temperature'].min():.1f}°C to {self.df['temperature'].max():.1f}°C")
            print(f"  Temperature mean: {self.df['temperature'].mean():.1f}°C")
        
        return self.df
    
    def prepare_prophet_data(self, test_days=30, target_col='PJME_MW'):
        """Prepare data in Prophet format (ds, y, and regressors)"""
        print("\n" + "="*60)
        print("PREPARING DATA FOR PROPHET")
        print("="*60)
        
        # Prophet requires specific column names
        prophet_df = pd.DataFrame({
            'ds': self.df.index,
            'y': self.df[target_col].values,
            'temperature': self.df['temperature'].values
        })
        
        # Split train/test
        test_size = test_days * 24
        self.train_prophet = prophet_df[:-test_size].copy()
        self.test_prophet = prophet_df[-test_size:].copy()
        
        print(f"Training samples: {len(self.train_prophet)}")
        print(f"Test samples: {len(self.test_prophet)}")
        
        return self.train_prophet, self.test_prophet
    
    def train_model(self):
        """Train Prophet model with temperature regressor"""
        print("\n" + "="*60)
        print("TRAINING PROPHET MODEL")
        print("="*60)
        
        # Initialize Prophet with custom settings
        self.model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=True,
            seasonality_mode='multiplicative',  # or 'additive'
            changepoint_prior_scale=0.05,
            seasonality_prior_scale=10
        )
        
        # Add temperature as external regressor
        self.model.add_regressor('temperature')
        
        # Fit model
        print("Training model (this may take a minute)...")
        self.model.fit(self.train_prophet)
        
        print("✓ Prophet model trained successfully!")
        
        return self.model
    
    def make_forecast(self):
        """Generate forecasts for test period"""
        print("\n" + "="*60)
        print("GENERATING FORECASTS")
        print("="*60)
        
        # Create future dataframe with temperature values
        future = self.test_prophet[['ds', 'temperature']].copy()
        
        # Make predictions
        forecast = self.model.predict(future)
        
        # Store results
        self.forecast_results = pd.DataFrame({
            'ds': self.test_prophet['ds'].values,
            'actual': self.test_prophet['y'].values,
            'forecast': forecast['yhat'].values,
            'lower_bound': forecast['yhat_lower'].values,
            'upper_bound': forecast['yhat_upper'].values,
            'temperature': self.test_prophet['temperature'].values
        })
        self.forecast_results.set_index('ds', inplace=True)
        
        print(f"✓ Generated {len(forecast)} forecasts")
        
        return self.forecast_results
    
    def evaluate_model(self):
        """Calculate evaluation metrics"""
        print("\n" + "="*60)
        print("MODEL EVALUATION")
        print("="*60)
        
        actual = self.forecast_results['actual']
        forecast = self.forecast_results['forecast']
        
        # Calculate metrics
        mae = mean_absolute_error(actual, forecast)
        rmse = np.sqrt(mean_squared_error(actual, forecast))
        mape = np.mean(np.abs((actual - forecast) / actual)) * 100
        
        self.metrics = {
            'MAE': mae,
            'RMSE': rmse,
            'MAPE': mape
        }
        
        print(f"Mean Absolute Error (MAE): {mae:.2f} MW")
        print(f"Root Mean Squared Error (RMSE): {rmse:.2f} MW")
        print(f"Mean Absolute Percentage Error (MAPE): {mape:.2f}%")
        
        return self.metrics
    
    def visualize_results(self):
        """Visualize forecast results"""
        print("\n" + "="*60)
        print("CREATING VISUALIZATIONS")
        print("="*60)
        
        fig, axes = plt.subplots(3, 1, figsize=(16, 12))
        
        # Plot 1: Forecast with confidence intervals
        axes[0].plot(self.forecast_results.index, 
                    self.forecast_results['actual'], 
                    label='Actual', linewidth=2, alpha=0.7, color='blue')
        axes[0].plot(self.forecast_results.index, 
                    self.forecast_results['forecast'], 
                    label='Prophet Forecast', linewidth=2, alpha=0.7, color='red')
        axes[0].fill_between(self.forecast_results.index,
                            self.forecast_results['lower_bound'],
                            self.forecast_results['upper_bound'],
                            alpha=0.2, color='red', label='Confidence Interval')
        axes[0].set_title('Prophet Forecast vs Actual with Confidence Intervals')
        axes[0].set_xlabel('Date')
        axes[0].set_ylabel('Energy Consumption (MW)')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Plot 2: Temperature overlay
        ax2 = axes[1].twinx()
        axes[1].plot(self.forecast_results.index, 
                    self.forecast_results['actual'], 
                    label='Energy Consumption', linewidth=2, alpha=0.7, color='blue')
        ax2.plot(self.forecast_results.index, 
                self.forecast_results['temperature'], 
                label='Temperature', linewidth=2, alpha=0.7, color='orange')
        axes[1].set_title('Energy Consumption vs Temperature')
        axes[1].set_xlabel('Date')
        axes[1].set_ylabel('Energy Consumption (MW)', color='blue')
        ax2.set_ylabel('Temperature (°C)', color='orange')
        axes[1].legend(loc='upper left')
        ax2.legend(loc='upper right')
        axes[1].grid(True, alpha=0.3)
        
        # Plot 3: First 7 days detailed view
        sample_days = min(7, len(self.forecast_results) // 24)
        sample_data = self.forecast_results.head(sample_days * 24)
        
        axes[2].plot(sample_data.index, sample_data['actual'], 
                    label='Actual', linewidth=2, alpha=0.7, marker='o', markersize=3)
        axes[2].plot(sample_data.index, sample_data['forecast'], 
                    label='Prophet Forecast', linewidth=2, alpha=0.7, marker='s', markersize=3)
        axes[2].fill_between(sample_data.index,
                            sample_data['lower_bound'],
                            sample_data['upper_bound'],
                            alpha=0.2)
        axes[2].set_title(f'Detailed View - First {sample_days} Days')
        axes[2].set_xlabel('Date')
        axes[2].set_ylabel('Energy Consumption (MW)')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('outputs/prophet_forecast.png', dpi=300, bbox_inches='tight')
        print("✓ Forecast plot saved to 'outputs/prophet_forecast.png'")
        
        # Prophet components plot
        fig = self.model.plot_components(self.model.predict(self.train_prophet))
        plt.savefig('outputs/prophet_components.png', dpi=300, bbox_inches='tight')
        print("✓ Components plot saved to 'outputs/prophet_components.png'")
        plt.close()
    
    def compare_with_sarima(self, sarima_metrics_path='outputs/sarima_metrics.csv'):
        """Compare Prophet performance with SARIMA"""
        print("\n" + "="*60)
        print("COMPARING WITH SARIMA")
        print("="*60)
        
        try:
            sarima_metrics = pd.read_csv(sarima_metrics_path)
            
            comparison = pd.DataFrame({
                'Model': ['SARIMA', 'Prophet'],
                'MAE': [sarima_metrics['MAE'].values[0], self.metrics['MAE']],
                'RMSE': [sarima_metrics['RMSE'].values[0], self.metrics['RMSE']],
                'MAPE': [sarima_metrics['MAPE'].values[0], self.metrics['MAPE']]
            })
            
            print("\nPerformance Comparison:")
            print(comparison.to_string(index=False))
            
            # Visualize comparison
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            metrics_names = ['MAE', 'RMSE', 'MAPE']
            
            for idx, metric in enumerate(metrics_names):
                axes[idx].bar(['SARIMA', 'Prophet'], 
                            comparison[metric], 
                            color=['steelblue', 'coral'])
                axes[idx].set_title(f'{metric} Comparison')
                axes[idx].set_ylabel(metric)
                axes[idx].grid(True, alpha=0.3, axis='y')
            
            plt.tight_layout()
            plt.savefig('outputs/model_comparison.png', dpi=300, bbox_inches='tight')
            print("✓ Comparison plot saved to 'outputs/model_comparison.png'")
            
            return comparison
            
        except FileNotFoundError:
            print("⚠ SARIMA metrics not found. Run Phase 2 first.")
            return None
    
    def save_model(self, model_path='models/prophet_model.pkl'):
        """Save trained model"""
        import os
        os.makedirs('models', exist_ok=True)
        
        joblib.dump(self.model, model_path)
        
        # Save results
        self.forecast_results.to_csv('outputs/prophet_predictions.csv')
        
        # Save metrics
        metrics_df = pd.DataFrame([self.metrics])
        metrics_df.to_csv('outputs/prophet_metrics.csv', index=False)
        
        print(f"\n✓ Model saved to '{model_path}'")
        print(f"✓ Predictions saved to 'outputs/prophet_predictions.csv'")
        print(f"✓ Metrics saved to 'outputs/prophet_metrics.csv'")


# Main execution
if __name__ == "__main__":
    # Initialize forecaster
    forecaster = ProphetForecaster('data/processed_data.csv')
    
    # Execute pipeline
    forecaster.add_temperature_data(method='synthetic')
    forecaster.prepare_prophet_data(test_days=30)
    forecaster.train_model()
    forecaster.make_forecast()
    forecaster.evaluate_model()
    forecaster.visualize_results()
    forecaster.compare_with_sarima()
    forecaster.save_model()
    
    print("\n" + "="*60)
    print("PHASE 3 COMPLETED SUCCESSFULLY!")
    print("="*60)
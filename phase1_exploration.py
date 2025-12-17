# phase1_exploration.py
"""
Phase 1: Data Exploration and Preparation
Handles data loading, stationarity testing, decomposition, and cleaning
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
import warnings
warnings.filterwarnings('ignore')

class DataExplorer:
    def __init__(self, filepath):
        """Initialize with data filepath"""
        self.filepath = filepath
        self.df = None
        self.decomposition = None
        
    def load_data(self):
        """Load and prepare the energy consumption data"""
        print("Loading data...")
        self.df = pd.read_csv(self.filepath)
        
        # Convert Datetime column to datetime type
        self.df['Datetime'] = pd.to_datetime(self.df['Datetime'])
        self.df.set_index('Datetime', inplace=True)
        
        # Sort by date
        self.df.sort_index(inplace=True)
        
        print(f"Data loaded successfully!")
        print(f"Shape: {self.df.shape}")
        print(f"Date range: {self.df.index.min()} to {self.df.index.max()}")
        print(f"\nFirst few rows:\n{self.df.head()}")
        
        return self.df
    
    def explore_data(self):
        """Basic data exploration"""
        print("\n" + "="*60)
        print("DATA EXPLORATION")
        print("="*60)
        
        # Basic statistics
        print("\nBasic Statistics:")
        print(self.df.describe())
        
        # Missing values
        print(f"\nMissing values:\n{self.df.isnull().sum()}")
        
        # Data types
        print(f"\nData types:\n{self.df.dtypes}")
        
        return self.df.describe()
    
    def check_stationarity(self, column='PJME_MW'):
        """Perform Augmented Dickey-Fuller test for stationarity"""
        print("\n" + "="*60)
        print("STATIONARITY TEST (Augmented Dickey-Fuller)")
        print("="*60)
        
        result = adfuller(self.df[column].dropna())
        
        print(f'\nADF Statistic: {result[0]:.6f}')
        print(f'p-value: {result[1]:.6f}')
        print(f'Critical Values:')
        for key, value in result[4].items():
            print(f'\t{key}: {value:.3f}')
        
        if result[1] <= 0.05:
            print("\n✓ Result: Series is STATIONARY (p-value ≤ 0.05)")
        else:
            print("\n✗ Result: Series is NON-STATIONARY (p-value > 0.05)")
            print("  → Consider differencing or transformation")
        
        return result
    
    def decompose_series(self, column='PJME_MW', period=24, model='additive'):
        """Decompose time series into trend, seasonal, and residual components"""
        print("\n" + "="*60)
        print("TIME SERIES DECOMPOSITION")
        print("="*60)
        
        # Perform decomposition
        self.decomposition = seasonal_decompose(
            self.df[column].dropna(), 
            model=model, 
            period=period
        )
        
        # Plot decomposition
        fig, axes = plt.subplots(4, 1, figsize=(14, 10))
        
        # Original
        axes[0].plot(self.df.index, self.df[column], color='blue')
        axes[0].set_ylabel('Original')
        axes[0].set_title('Time Series Decomposition')
        axes[0].grid(True, alpha=0.3)
        
        # Trend
        axes[1].plot(self.decomposition.trend.index, 
                     self.decomposition.trend, color='red')
        axes[1].set_ylabel('Trend')
        axes[1].grid(True, alpha=0.3)
        
        # Seasonal
        axes[2].plot(self.decomposition.seasonal.index, 
                     self.decomposition.seasonal, color='green')
        axes[2].set_ylabel('Seasonal')
        axes[2].grid(True, alpha=0.3)
        
        # Residual
        axes[3].plot(self.decomposition.resid.index, 
                     self.decomposition.resid, color='purple')
        axes[3].set_ylabel('Residual')
        axes[3].set_xlabel('Date')
        axes[3].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('outputs/decomposition.png', dpi=300, bbox_inches='tight')
        print("✓ Decomposition plot saved to 'outputs/decomposition.png'")
        
        return self.decomposition
    
    def handle_missing_values(self, method='interpolate'):
        """Handle missing values in the dataset"""
        print("\n" + "="*60)
        print("HANDLING MISSING VALUES")
        print("="*60)
        
        missing_before = self.df.isnull().sum().sum()
        print(f"Missing values before: {missing_before}")
        
        if method == 'interpolate':
            self.df = self.df.interpolate(method='time')
        elif method == 'ffill':
            self.df = self.df.fillna(method='ffill')
        elif method == 'drop':
            self.df = self.df.dropna()
        
        missing_after = self.df.isnull().sum().sum()
        print(f"Missing values after: {missing_after}")
        print(f"✓ Method used: {method}")
        
        return self.df
    
    def detect_outliers(self, column='PJME_MW', method='iqr', threshold=3):
        """Detect outliers using IQR or Z-score method"""
        print("\n" + "="*60)
        print("OUTLIER DETECTION")
        print("="*60)
        
        if method == 'iqr':
            Q1 = self.df[column].quantile(0.25)
            Q3 = self.df[column].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outliers = self.df[(self.df[column] < lower_bound) | 
                              (self.df[column] > upper_bound)]
            
        elif method == 'zscore':
            z_scores = np.abs((self.df[column] - self.df[column].mean()) / 
                             self.df[column].std())
            outliers = self.df[z_scores > threshold]
        
        print(f"Method: {method.upper()}")
        print(f"Total outliers detected: {len(outliers)}")
        print(f"Percentage: {len(outliers)/len(self.df)*100:.2f}%")
        
        return outliers
    
    def visualize_data(self, column='PJME_MW', sample_days=30):
        """Create comprehensive visualizations"""
        print("\n" + "="*60)
        print("CREATING VISUALIZATIONS")
        print("="*60)
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
        
        # 1. Time series plot (sample)
        sample_data = self.df[column].tail(sample_days * 24)
        axes[0, 0].plot(sample_data.index, sample_data, linewidth=1)
        axes[0, 0].set_title(f'Energy Consumption - Last {sample_days} Days')
        axes[0, 0].set_xlabel('Date')
        axes[0, 0].set_ylabel('MW')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Distribution
        axes[0, 1].hist(self.df[column], bins=50, edgecolor='black', alpha=0.7)
        axes[0, 1].set_title('Distribution of Energy Consumption')
        axes[0, 1].set_xlabel('MW')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Box plot by hour
        self.df['hour'] = self.df.index.hour
        hourly_data = [self.df[self.df['hour'] == h][column].values 
                       for h in range(24)]
        axes[1, 0].boxplot(hourly_data, labels=range(24))
        axes[1, 0].set_title('Energy Consumption by Hour of Day')
        axes[1, 0].set_xlabel('Hour')
        axes[1, 0].set_ylabel('MW')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Monthly average
        monthly_avg = self.df[column].resample('M').mean()
        axes[1, 1].plot(monthly_avg.index, monthly_avg, marker='o')
        axes[1, 1].set_title('Monthly Average Energy Consumption')
        axes[1, 1].set_xlabel('Month')
        axes[1, 1].set_ylabel('MW')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('outputs/data_exploration.png', dpi=300, bbox_inches='tight')
        print("✓ Visualizations saved to 'outputs/data_exploration.png'")
        
    def save_processed_data(self, output_path='data/processed_data.csv'):
        """Save processed data"""
        self.df.to_csv(output_path)
        print(f"\n✓ Processed data saved to '{output_path}'")


# Main execution
if __name__ == "__main__":
    import os
    
    # Create output directory
    os.makedirs('outputs', exist_ok=True)
    os.makedirs('data', exist_ok=True)
    
    # Initialize explorer
    explorer = DataExplorer('data/PJME_hourly.csv')
    
    # Execute pipeline
    explorer.load_data()
    explorer.explore_data()
    explorer.check_stationarity()
    explorer.decompose_series(period=24)  # Daily seasonality
    explorer.handle_missing_values(method='interpolate')
    explorer.detect_outliers(method='iqr')
    explorer.visualize_data(sample_days=30)
    explorer.save_processed_data()
    
    print("\n" + "="*60)
    print("PHASE 1 COMPLETED SUCCESSFULLY!")
    print("="*60)
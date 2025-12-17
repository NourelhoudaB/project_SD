# setup_project.py
"""
Quick setup script for Energy Anomaly Detection Project
Helps with initial project setup and data download
"""

import os
import sys
import subprocess
import urllib.request
from pathlib import Path

def print_header(text):
    """Print formatted header"""
    print("\n" + "="*70)
    print(f"  {text}")
    print("="*70 + "\n")

def check_python_version():
    """Check if Python version is compatible"""
    print_header("Checking Python Version")
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major >= 3 and version.minor >= 8:
        print("✓ Python version is compatible (>= 3.8)")
        return True
    else:
        print("✗ Python 3.8 or higher is required")
        return False

def create_project_structure():
    """Create necessary directories"""
    print_header("Creating Project Structure")
    
    directories = [
        'data',
        'models',
        'outputs',
    ]
    
    for directory in directories:
        Path(directory).mkdir(exist_ok=True)
        print(f"✓ Created: {directory}/")
    
    print("\n✓ All directories created successfully!")

def install_requirements():
    """Install required packages"""
    print_header("Installing Requirements")
    
    print("Installing packages... This may take a few minutes.")
    print("(You can also manually run: pip install -r requirements.txt)\n")
    
    try:
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "-r", "requirements.txt"
        ])
        print("\n✓ All packages installed successfully!")
        return True
    except subprocess.CalledProcessError:
        print("\n✗ Error installing packages")
        print("Please manually install: pip install -r requirements.txt")
        return False

def download_sample_data():
    """Guide user to download data"""
    print_header("Data Download Guide")
    
    print("To run this project, you need the PJM Hourly Energy Consumption dataset.")
    print("\nOption 1: Manual Download")
    print("  1. Visit: https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption")
    print("  2. Download PJME_hourly.csv")
    print("  3. Place it in the 'data/' directory")
    
    print("\nOption 2: Using Kaggle API")
    print("  1. Install Kaggle: pip install kaggle")
    print("  2. Setup API credentials: https://www.kaggle.com/docs/api")
    print("  3. Run: kaggle datasets download -d robikscube/hourly-energy-consumption")
    print("  4. Unzip to data/ directory")
    
    print("\nOption 3: Use Sample Data (for testing)")
    print("  We can create a small synthetic dataset for testing purposes.")
    
    choice = input("\nWould you like to create synthetic test data? (y/n): ").lower()
    
    if choice == 'y':
        create_synthetic_data()
    else:
        print("\nPlease download the data manually and place in data/ directory")

def create_synthetic_data():
    """Create synthetic data for testing"""
    print("\nCreating synthetic test data...")
    
    import pandas as pd
    import numpy as np
    from datetime import datetime, timedelta
    
    # Generate dates (2 years of hourly data)
    start_date = datetime(2021, 1, 1)
    dates = [start_date + timedelta(hours=i) for i in range(365*24*2)]
    
    # Generate synthetic energy consumption
    # Base load with daily and annual patterns
    hours = np.arange(len(dates))
    
    # Base load
    base = 30000
    
    # Daily pattern (higher during day, lower at night)
    daily = 5000 * np.sin(2 * np.pi * hours / 24 - np.pi/2)
    
    # Annual pattern (higher in summer/winter)
    annual = 3000 * np.sin(2 * np.pi * hours / (24 * 365))
    
    # Add noise
    noise = np.random.normal(0, 1000, len(dates))
    
    # Add some anomalies (random spikes)
    anomaly_indices = np.random.choice(len(dates), size=int(len(dates)*0.02), replace=False)
    anomalies = np.zeros(len(dates))
    anomalies[anomaly_indices] = np.random.normal(0, 5000, len(anomaly_indices))
    
    # Combine
    energy = base + daily + annual + noise + anomalies
    
    # Create DataFrame
    df = pd.DataFrame({
        'Datetime': dates,
        'PJME_MW': energy
    })
    
    # Save
    df.to_csv('data/PJME_hourly.csv', index=False)
    
    print(f"✓ Created synthetic dataset: data/PJME_hourly.csv")
    print(f"  - {len(df):,} hourly records")
    print(f"  - Date range: {df['Datetime'].min()} to {df['Datetime'].max()}")
    print(f"  - Energy range: {df['PJME_MW'].min():.2f} to {df['PJME_MW'].max():.2f} MW")
    print("\nNote: This is synthetic data for testing. For real analysis, use actual PJM data.")

def check_data_exists():
    """Check if data file exists"""
    print_header("Checking Data File")
    
    if os.path.exists('data/PJME_hourly.csv'):
        print("✓ Data file found: data/PJME_hourly.csv")
        
        # Read and show info
        import pandas as pd
        df = pd.read_csv('data/PJME_hourly.csv')
        print(f"\nData info:")
        print(f"  - Records: {len(df):,}")
        print(f"  - Columns: {', '.join(df.columns)}")
        return True
    else:
        print("✗ Data file not found: data/PJME_hourly.csv")
        return False

def show_next_steps():
    """Show what to do next"""
    print_header("Setup Complete! Next Steps")
    
    print("Your project is ready! Here's what you can do:\n")
    
    print("1. Run the complete pipeline:")
    print("   python main.py")
    
    print("\n2. Run individual phases:")
    print("   python main.py --phase 1  # Data exploration")
    print("   python main.py --phase 2  # SARIMA forecasting")
    print("   python main.py --phase 3  # Prophet forecasting")
    print("   python main.py --phase 4  # LSTM deep learning")
    print("   python main.py --phase 5  # Anomaly detection")
    
    print("\n3. Launch the interactive dashboard:")
    print("   streamlit run dashboard.py")
    print("   # or")
    print("   python main.py --dashboard")
    
    print("\n4. Read the documentation:")
    print("   Check README.md for detailed information")
    
    print("\n" + "="*70)
    print("  Happy Coding! 🚀")
    print("="*70 + "\n")

def main():
    """Main setup routine"""
    print("\n" + "="*70)
    print("  ⚡ ENERGY ANOMALY DETECTION PROJECT - SETUP")
    print("="*70)
    
    # Check Python version
    if not check_python_version():
        print("\nPlease upgrade Python and try again.")
        return
    
    # Create directories
    create_project_structure()
    
    # Install packages
    install = input("\nInstall required packages now? (y/n): ").lower()
    if install == 'y':
        if not install_requirements():
            print("\nPlease install packages manually before proceeding.")
            return
    else:
        print("\n⚠️ Remember to install packages: pip install -r requirements.txt")
    
    # Data download
    print()
    if not check_data_exists():
        download_sample_data()
    
    # Final check
    print()
    check_data_exists()
    
    # Next steps
    show_next_steps()

if __name__ == "__main__":
    main()
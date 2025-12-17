# main.py
"""
Main execution script for the Energy Anomaly Detection project
Runs all phases sequentially or individually
"""

import os
import sys
import argparse
from datetime import datetime

def setup_directories():
    """Create necessary directories"""
    directories = ['data', 'models', 'outputs']
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
    print("✓ Directories created successfully")

def download_data():
    """Download PJM energy data"""
    print("\n" + "="*60)
    print("DOWNLOADING DATA")
    print("="*60)
    print("\nPlease download the PJM Hourly Energy Consumption dataset:")
    print("1. Visit: https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption")
    print("2. Download PJME_hourly.csv")
    print("3. Place it in the 'data/' directory")
    print("\nAlternatively, you can use the Kaggle API:")
    print("  kaggle datasets download -d robikscube/hourly-energy-consumption")
    print("\nPress Enter when the data is ready...")
    input()
    
    if os.path.exists('data/PJME_hourly.csv'):
        print("✓ Data file found!")
        return True
    else:
        print("✗ Data file not found. Please download it and place in data/ directory")
        return False

def run_phase(phase_number, phase_name, module_name):
    """Run a specific phase"""
    print("\n" + "="*80)
    print(f"STARTING PHASE {phase_number}: {phase_name}")
    print("="*80)
    
    try:
        module = __import__(module_name)
        print(f"\n✓ Phase {phase_number} completed successfully!")
        return True
    except Exception as e:
        print(f"\n✗ Error in Phase {phase_number}: {e}")
        import traceback
        traceback.print_exc()
        return False

def run_all_phases():
    """Run all phases sequentially"""
    start_time = datetime.now()
    
    print("\n" + "="*80)
    print("ENERGY ANOMALY DETECTION PROJECT - FULL PIPELINE")
    print("="*80)
    
    # Setup
    setup_directories()
    
    # Check data
    if not os.path.exists('data/PJME_hourly.csv'):
        if not download_data():
            return
    
    # Define phases
    phases = [
        (1, "Data Exploration & Preparation", "phase1_exploration"),
        (2, "SARIMA Forecasting", "phase2_sarima"),
        (3, "Prophet Multivariate Forecasting", "phase3_prophet"),
        (4, "LSTM Deep Learning", "phase4_lstm"),
        (5, "Anomaly Detection", "phase5_anomaly_detection")
    ]
    
    # Run phases
    results = {}
    for phase_num, phase_name, module_name in phases:
        success = run_phase(phase_num, phase_name, module_name)
        results[phase_name] = success
        
        if not success:
            print(f"\n⚠️ Phase {phase_num} failed. Stopping pipeline.")
            break
    
    # Summary
    end_time = datetime.now()
    duration = end_time - start_time
    
    print("\n" + "="*80)
    print("PIPELINE EXECUTION SUMMARY")
    print("="*80)
    
    for phase_name, success in results.items():
        status = "✓ SUCCESS" if success else "✗ FAILED"
        print(f"{status}: {phase_name}")
    
    print(f"\nTotal execution time: {duration}")
    
    if all(results.values()):
        print("\n🎉 All phases completed successfully!")
        print("\nTo view the dashboard, run:")
        print("  streamlit run dashboard.py")
    else:
        print("\n⚠️ Some phases failed. Please check the error messages above.")

def main():
    parser = argparse.ArgumentParser(
        description="Energy Anomaly Detection Project"
    )
    parser.add_argument(
        '--phase',
        type=int,
        choices=[1, 2, 3, 4, 5, 6],
        help='Run a specific phase (1-6)'
    )
    parser.add_argument(
        '--dashboard',
        action='store_true',
        help='Launch the dashboard'
    )
    parser.add_argument(
        '--setup',
        action='store_true',
        help='Setup directories only'
    )
    
    args = parser.parse_args()
    
    if args.setup:
        setup_directories()
        download_data()
    elif args.dashboard:
        print("Launching dashboard...")
        os.system("streamlit run dashboard.py")
    elif args.phase:
        setup_directories()
        phases = {
            1: ("Data Exploration & Preparation", "phase1_exploration"),
            2: ("SARIMA Forecasting", "phase2_sarima"),
            3: ("Prophet Multivariate Forecasting", "phase3_prophet"),
            4: ("LSTM Deep Learning", "phase4_lstm"),
            5: ("Anomaly Detection", "phase5_anomaly_detection"),
            6: ("Dashboard", "dashboard")
        }
        
        if args.phase == 6:
            os.system("streamlit run dashboard.py")
        else:
            phase_name, module_name = phases[args.phase]
            run_phase(args.phase, phase_name, module_name)
    else:
        run_all_phases()

if __name__ == "__main__":
    main()
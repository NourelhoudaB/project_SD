"""
Phase 5: Anomaly Detection (Optimized)
Methods:
- Statistical (Residual-based using MAD)
- Isolation Forest
- Autoencoder (Fast & Lightweight)
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.callbacks import EarlyStopping
import warnings

# Suppress warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

class AnomalyDetector:
    def __init__(self, data_path="data/processed_data.csv"):
        self.df = pd.read_csv(data_path, index_col="Datetime", parse_dates=True)

    # ============================================================
    # LOAD RESIDUALS
    # ============================================================
    def load_residuals(self):
        print("\n" + "="*60)
        print("LOADING MODEL RESIDUALS")
        print("="*60)
        try:
            sarima = pd.read_csv("outputs/sarima_predictions.csv",
                                 index_col="Datetime", parse_dates=True)
            prophet = pd.read_csv("outputs/prophet_predictions.csv",
                                  index_col="ds", parse_dates=True)

            self.sarima_residuals = sarima["actual"] - sarima["forecast"]
            self.prophet_residuals = prophet["actual"] - prophet["forecast"]

            print("✓ SARIMA & Prophet residuals loaded")
            return True

        except FileNotFoundError:
            print("⚠ Please run Phases 2 & 3 first.")
            return False

    # ============================================================
    # STATISTICAL ANOMALY DETECTION
    # ============================================================
    def statistical_detection(self, threshold=3):
        print("\nSTATISTICAL ANOMALY DETECTION (ROBUST)")
        self.stat_results = {}

        for name, residuals in {"SARIMA": self.sarima_residuals,
                                "Prophet": self.prophet_residuals}.items():

            median = np.median(residuals)
            mad = np.median(np.abs(residuals - median))

            lower = median - threshold * mad
            upper = median + threshold * mad

            anomalies = residuals[(residuals < lower) | (residuals > upper)]

            self.stat_results[name] = {"residuals": residuals, "anomalies": anomalies}

            print(f"{name}: {len(anomalies)} anomalies")

        return self.stat_results

    # ============================================================
    # ISOLATION FOREST
    # ============================================================
    def isolation_forest_detection(self, contamination=0.05):
        print("\n" + "="*60)
        print("ISOLATION FOREST DETECTION")
        print("="*60)

        df = self.df.copy()
        df["hour"] = df.index.hour
        df["dayofweek"] = df.index.dayofweek
        df["month"] = df.index.month

        features = ["PJME_MW", "hour", "dayofweek", "month"]
        X = df[features].dropna()

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        iso = IsolationForest(n_estimators=50,
                              max_samples=0.7,
                              contamination=contamination,
                              random_state=42)

        preds = iso.fit_predict(X_scaled)
        self.iso_anomalies = X.index[preds == -1]

        print(f"✓ Isolation Forest anomalies: {len(self.iso_anomalies)}")
        return self.iso_anomalies

    # ============================================================
    # AUTOENCODER (FAST)
    # ============================================================
    def autoencoder_detection(self, percentile=95):
        print("\n" + "="*60)
        print("AUTOENCODER DETECTION (FAST)")
        print("="*60)

        data = self.df["PJME_MW"].dropna().values.reshape(-1, 1)

        # Use only last 20% for speed
        data = data[int(len(data)*0.8):]

        scaler = StandardScaler()
        data_scaled = scaler.fit_transform(data)

        # Simple autoencoder
        input_layer = Input(shape=(1,))
        encoded = Dense(4, activation="relu")(input_layer)
        decoded = Dense(1, activation="linear")(encoded)

        autoencoder = Model(input_layer, decoded)
        autoencoder.compile(optimizer="adam", loss="mse")

        early_stop = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)

        autoencoder.fit(data_scaled, data_scaled,
                        epochs=20, batch_size=256,
                        validation_split=0.1,
                        callbacks=[early_stop], verbose=0)

        recon = autoencoder.predict(data_scaled, verbose=0)
        mse = np.mean((data_scaled - recon) ** 2, axis=1)

        threshold = np.percentile(mse, percentile)
        ae_index = self.df.index[-len(mse):]
        self.ae_anomalies = ae_index[mse > threshold]

        print(f"✓ Autoencoder anomalies: {len(self.ae_anomalies)}")
        return self.ae_anomalies

    # ============================================================
    # COMPARE METHODS
    # ============================================================
    def compare_methods(self):
        comparison = pd.DataFrame({
            "Method": [
                "Statistical (SARIMA)",
                "Statistical (Prophet)",
                "Isolation Forest",
                "Autoencoder"
            ],
            "Anomalies": [
                len(self.stat_results["SARIMA"]["anomalies"]),
                len(self.stat_results["Prophet"]["anomalies"]),
                len(self.iso_anomalies),
                len(self.ae_anomalies)
            ]
        })

        comparison["Percentage"] = (comparison["Anomalies"] / len(self.df) * 100).round(2)

        print("\nANOMALY COMPARISON")
        print(comparison)

        comparison.to_csv("outputs/anomaly_comparison.csv", index=False)
        return comparison


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    np.random.seed(42)
    tf.random.set_seed(42)

    detector = AnomalyDetector()

    if detector.load_residuals():
        detector.statistical_detection()
        detector.isolation_forest_detection()
        detector.autoencoder_detection()
        detector.compare_methods()

        print("\n" + "="*60)
        print("PHASE 5 COMPLETED SUCCESSFULLY!")
        print("="*60)
    else:
        print("\n⚠ Please run Phases 2 & 3 first.")

"""
================================================================================
PROJECT 2: Predictive Maintenance System for Manufacturing (AIOps)
================================================================================
Author      : MLOps Assessment
Description : ML pipeline to predict machine failures from IoT sensor data,
              with anomaly detection, automated retraining, alert system,
              and a FastAPI endpoint — all in pure Python (no Azure required).
Dataset     : machine_sensor_data.csv
              Columns: Timestamp, MachineID, Temperature, Vibration,
                       Pressure, Humidity, Failure (target: 0/1)
Requirements: pip install fastapi uvicorn scikit-learn pandas numpy
              joblib scipy
Run API     : uvicorn project2_predictive_maintenance:app --reload
              OR python project2_predictive_maintenance.py  (demo mode)
================================================================================
"""

from __future__ import annotations

import json
import logging
import os
import smtplib
import time
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from email.mime.text import MIMEText
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import zscore
from sklearn.ensemble import GradientBoostingClassifier, IsolationForest
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Logging — structured JSON logger for AIOps log monitoring
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("PredictiveMaintenance")


def log_event(event_type: str, payload: dict) -> None:
    """Emit a structured JSON log entry (AIOps log monitoring hook)."""
    entry = {
        "timestamp": datetime.utcnow().isoformat(),
        "event": event_type,
        **payload,
    }
    logger.info("[AIOPS] %s", json.dumps(entry))


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DATA_PATH = Path("machine_sensor_data.csv")
MODEL_STORE_PATH = Path("models/maintenance")
SENSOR_COLUMNS = ["Temperature", "Vibration", "Pressure", "Humidity"]
TARGET_COLUMN = "Failure"
FAILURE_THRESHOLD = 0.5        # probability cutoff for failure alert
ANOMALY_CONTAMINATION = 0.13   # ~13% failure rate in dataset
RETRAIN_INTERVAL_ROWS = 100    # simulate retraining every N new rows
ALERT_HIGH_THRESHOLD = 0.80    # page on call if probability ≥ 80%


# ============================================================================
# STEP 1 — DATA INGESTION
# ============================================================================

class SensorDataIngestion:
    """Loads and validates IoT sensor CSV data."""

    def __init__(self, data_path: str | Path) -> None:
        self.data_path = Path(data_path)

    def load(self) -> pd.DataFrame:
        logger.info("Ingesting sensor data from: %s", self.data_path)
        if not self.data_path.exists():
            raise FileNotFoundError(
                f"Dataset not found at {self.data_path}. "
                "Place machine_sensor_data.csv in the working directory."
            )
        df = pd.read_csv(self.data_path)
        self._validate(df)
        df["Timestamp"] = pd.to_datetime(df["Timestamp"])
        df.sort_values("Timestamp", inplace=True)
        df.reset_index(drop=True, inplace=True)
        log_event("data_ingestion", {"rows": len(df), "failure_rate": df[TARGET_COLUMN].mean()})
        return df

    @staticmethod
    def _validate(df: pd.DataFrame) -> None:
        required = {"Timestamp", "MachineID", "Temperature",
                    "Vibration", "Pressure", "Humidity", "Failure"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Missing columns: {missing}")
        if df.empty:
            raise ValueError("Empty dataset.")


# ============================================================================
# STEP 2 — FEATURE ENGINEERING
# ============================================================================

class FeatureEngineer:
    """
    Creates rolling-window statistics and lag features to capture
    temporal sensor degradation patterns.
    """

    @staticmethod
    def build_features(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        # Rolling statistics per machine (window = 5 readings)
        for col in SENSOR_COLUMNS:
            for machine_id, group in df.groupby("MachineID"):
                idx = group.index
                df.loc[idx, f"{col}_roll_mean"] = (
                    group[col].rolling(window=5, min_periods=1).mean().values
                )
                df.loc[idx, f"{col}_roll_std"] = (
                    group[col].rolling(window=5, min_periods=1).std().fillna(0).values
                )
                df.loc[idx, f"{col}_lag1"] = group[col].shift(1).fillna(group[col].mean()).values

        # Cross-sensor interaction: high temp + high vibration is critical
        df["TempVib_interaction"] = df["Temperature"] * df["Vibration"]
        df["sensor_sum"] = df[SENSOR_COLUMNS].sum(axis=1)
        return df

    @property
    def feature_columns(self) -> list[str]:
        """All feature columns used by the model."""
        base = SENSOR_COLUMNS + ["TempVib_interaction", "sensor_sum"]
        rolling = [
            f"{col}_{stat}"
            for col in SENSOR_COLUMNS
            for stat in ["roll_mean", "roll_std", "lag1"]
        ]
        return base + rolling


# ============================================================================
# STEP 3 — ANOMALY DETECTION (AIOps)
# ============================================================================

class AnomalyDetector:
    """
    Uses Isolation Forest for unsupervised anomaly detection on sensor
    readings. Anomalies are logged as structured AIOps events.
    """

    def __init__(self, contamination: float = ANOMALY_CONTAMINATION) -> None:
        self.model = IsolationForest(
            contamination=contamination,
            n_estimators=100,
            random_state=42,
            n_jobs=-1,
        )
        self._fitted = False

    def fit(self, X: pd.DataFrame) -> "AnomalyDetector":
        self.model.fit(X[SENSOR_COLUMNS])
        self._fitted = True
        logger.info("Anomaly detector fitted on %d samples.", len(X))
        return self

    def detect(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return df with an 'anomaly' column (True = anomalous reading)."""
        if not self._fitted:
            raise RuntimeError("Call fit() first.")
        scores = self.model.decision_function(X[SENSOR_COLUMNS])
        predictions = self.model.predict(X[SENSOR_COLUMNS])  # -1=anomaly, 1=normal
        result = X.copy()
        result["anomaly_score"] = scores
        result["anomaly"] = predictions == -1
        anomaly_count = result["anomaly"].sum()
        log_event("anomaly_detection", {
            "total_readings": len(X),
            "anomalies_found": int(anomaly_count),
            "anomaly_rate": round(anomaly_count / len(X), 4),
        })
        return result


# ============================================================================
# STEP 4 — MODEL TRAINING
# ============================================================================

class MaintenanceModelTrainer:
    """
    Trains a GradientBoosting classifier for failure prediction.
    Supports manual and automated retraining.
    """

    def __init__(self) -> None:
        self.pipeline: Pipeline | None = None
        self.train_timestamp: str = ""
        self.version: int = 1
        self._training_history: list[dict] = []

    # ------------------------------------------------------------------
    def train(
        self,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        y_train: pd.Series,
        y_test: pd.Series,
        feature_cols: list[str],
    ) -> Pipeline:
        logger.info("[v%d] Training failure prediction model...", self.version)

        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", GradientBoostingClassifier(
                n_estimators=150,
                learning_rate=0.08,
                max_depth=4,
                subsample=0.85,
                random_state=42,
            )),
        ])
        pipeline.fit(X_train[feature_cols], y_train)
        metrics = self._evaluate(pipeline, X_test[feature_cols], y_test)

        log_event("model_trained", {
            "version": self.version,
            "roc_auc": metrics["roc_auc"],
            "f1": metrics["f1"],
            "samples": len(X_train),
        })

        self._training_history.append({
            "version": self.version,
            "timestamp": datetime.utcnow().isoformat(),
            **metrics,
        })
        self.pipeline = pipeline
        self.train_timestamp = datetime.utcnow().isoformat()
        return pipeline

    def retrain(
        self,
        new_data: pd.DataFrame,
        feature_cols: list[str],
    ) -> Pipeline:
        """Automated retraining on new incoming sensor data."""
        logger.info("Triggering automated retraining on %d new samples.", len(new_data))
        self.version += 1
        X = new_data[feature_cols]
        y = new_data[TARGET_COLUMN]
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, random_state=self.version
        )
        return self.train(X_tr, X_te, y_tr, y_te, feature_cols)

    # ------------------------------------------------------------------
    @staticmethod
    def _evaluate(model: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict:
        y_prob = model.predict_proba(X)[:, 1]
        y_pred = (y_prob >= FAILURE_THRESHOLD).astype(int)
        report = classification_report(y, y_pred, output_dict=True)
        return {
            "roc_auc": round(roc_auc_score(y, y_prob), 4),
            "f1": round(f1_score(y, y_pred, zero_division=0), 4),
            "precision": round(report["1"]["precision"], 4),
            "recall": round(report["1"]["recall"], 4),
        }

    def print_training_history(self) -> None:
        print("\n" + "=" * 60)
        print("  TRAINING HISTORY")
        print("=" * 60)
        for run in self._training_history:
            print(
                f"  v{run['version']}  {run['timestamp'][:19]}  "
                f"AUC={run['roc_auc']}  F1={run['f1']}"
            )

    def save(self, path: Path) -> Path:
        if self.pipeline is None:
            raise RuntimeError("No model trained.")
        path.mkdir(parents=True, exist_ok=True)
        model_path = path / f"model_v{self.version}.pkl"
        joblib.dump(self.pipeline, model_path)
        logger.info("Model saved → %s", model_path)
        return model_path


# ============================================================================
# STEP 5 — ALERT SYSTEM
# ============================================================================

@dataclass
class AlertConfig:
    """Configuration for the alert notification system."""
    smtp_host: str = "smtp.gmail.com"
    smtp_port: int = 587
    sender_email: str = os.getenv("ALERT_SENDER_EMAIL", "alerts@company.com")
    sender_password: str = os.getenv("ALERT_SMTP_PASSWORD", "")
    recipient_emails: list[str] = field(default_factory=lambda: ["ops@company.com"])
    sms_webhook_url: str = os.getenv("SMS_WEBHOOK_URL", "")


class AlertSystem:
    """
    Sends email/SMS alerts when failure probability exceeds thresholds.
    Integrates with a configurable SMTP server (email) and webhook (SMS).
    Falls back to console logging if credentials are absent.
    """

    def __init__(self, config: AlertConfig | None = None) -> None:
        self.config = config or AlertConfig()

    def evaluate_and_alert(
        self,
        machine_id: str,
        failure_probability: float,
        sensor_readings: dict,
    ) -> str:
        """
        Decide alert severity and dispatch.

        Returns
        -------
        severity : "HIGH" | "MEDIUM" | "NONE"
        """
        if failure_probability >= ALERT_HIGH_THRESHOLD:
            severity = "HIGH"
            message = (
                f"🚨 CRITICAL — Machine {machine_id} has "
                f"{failure_probability:.1%} failure probability.\n"
                f"Sensor readings: {sensor_readings}\n"
                f"Immediate maintenance required!"
            )
        elif failure_probability >= FAILURE_THRESHOLD:
            severity = "MEDIUM"
            message = (
                f"⚠ WARNING — Machine {machine_id} shows elevated "
                f"failure risk ({failure_probability:.1%}).\n"
                f"Sensor readings: {sensor_readings}\n"
                f"Schedule inspection within 24 hours."
            )
        else:
            return "NONE"

        log_event("alert_triggered", {
            "machine_id": machine_id,
            "severity": severity,
            "failure_probability": round(failure_probability, 4),
        })
        self._dispatch(severity, machine_id, message)
        return severity

    def _dispatch(self, severity: str, machine_id: str, message: str) -> None:
        """Dispatch to email; log to console as fallback."""
        subject = f"[{severity}] Predictive Maintenance Alert — {machine_id}"
        if self.config.sender_password:
            self._send_email(subject, message)
        else:
            # Console fallback (no credentials configured)
            logger.warning("ALERT [%s]: %s", severity, message)

    def _send_email(self, subject: str, body: str) -> None:
        """Send via SMTP — wraps errors gracefully."""
        try:
            msg = MIMEText(body)
            msg["Subject"] = subject
            msg["From"] = self.config.sender_email
            msg["To"] = ", ".join(self.config.recipient_emails)
            with smtplib.SMTP(self.config.smtp_host, self.config.smtp_port) as server:
                server.ehlo()
                server.starttls()
                server.login(self.config.sender_email, self.config.sender_password)
                server.sendmail(
                    self.config.sender_email,
                    self.config.recipient_emails,
                    msg.as_string(),
                )
            logger.info("Email alert sent to: %s", self.config.recipient_emails)
        except smtplib.SMTPException as exc:
            logger.error("Email dispatch failed: %s", exc)


# ============================================================================
# STEP 6 — FASTAPI REST ENDPOINT
# ============================================================================

try:
    from fastapi import FastAPI, HTTPException, status
    from pydantic import BaseModel, Field, validator

    class SensorInput(BaseModel):
        """Request schema for /predict-failure."""
        machine_id: str = Field(..., example="M01")
        temperature: float = Field(..., ge=0, le=200, example=85.0)
        vibration: float = Field(..., ge=0.0, le=2.0, example=0.72)
        pressure: float = Field(..., ge=0, le=100, example=42.0)
        humidity: float = Field(..., ge=0, le=100, example=55.0)

    class FailurePredictionResponse(BaseModel):
        """Response schema for /predict-failure."""
        machine_id: str
        failure_probability: float
        failure_predicted: bool
        alert_severity: str
        prediction_timestamp: str

    def create_maintenance_app(
        trainer: MaintenanceModelTrainer,
        feature_engineer: FeatureEngineer,
        alert_system: AlertSystem,
    ) -> "FastAPI":
        app = FastAPI(
            title="Predictive Maintenance API",
            description=(
                "Real-time machine failure prediction from IoT sensor data. "
                "Includes alerting integration."
            ),
            version="1.0.0",
        )

        @app.get("/health", tags=["Monitoring"])
        async def health() -> dict:
            return {
                "status": "healthy",
                "model_version": trainer.version,
                "last_trained": trainer.train_timestamp,
                "timestamp": datetime.utcnow().isoformat(),
            }

        @app.post(
            "/predict-failure",
            response_model=FailurePredictionResponse,
            status_code=status.HTTP_200_OK,
            tags=["Prediction"],
            summary="Predict machine failure probability",
        )
        async def predict_failure(sensor: SensorInput) -> FailurePredictionResponse:
            """
            Predict the probability of machine failure given real-time
            sensor readings. Triggers alerts for high-risk predictions.

            - **machine_id**: Machine identifier (e.g., M01)
            - **temperature**: Sensor temperature reading (°C)
            - **vibration**: Vibration intensity (0.0–2.0)
            - **pressure**: Pressure reading (PSI)
            - **humidity**: Relative humidity (%)
            """
            if trainer.pipeline is None:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Model not loaded. Run training first.",
                )
            try:
                row = pd.DataFrame([{
                    "Temperature": sensor.temperature,
                    "Vibration": sensor.vibration,
                    "Pressure": sensor.pressure,
                    "Humidity": sensor.humidity,
                    "TempVib_interaction": sensor.temperature * sensor.vibration,
                    "sensor_sum": (
                        sensor.temperature + sensor.vibration +
                        sensor.pressure + sensor.humidity
                    ),
                    # Rolling/lag features — set to raw values for single inference
                    **{f"{col}_{stat}": getattr(sensor, col.lower(), 0)
                       for col in SENSOR_COLUMNS
                       for stat in ["roll_mean", "roll_std", "lag1"]},
                }])

                feat_cols = feature_engineer.feature_columns
                X_infer = row[[c for c in feat_cols if c in row.columns]]

                failure_prob = float(
                    trainer.pipeline.predict_proba(X_infer)[0, 1]
                )
                failure_predicted = failure_prob >= FAILURE_THRESHOLD

                sensor_readings = {
                    "temperature": sensor.temperature,
                    "vibration": sensor.vibration,
                    "pressure": sensor.pressure,
                    "humidity": sensor.humidity,
                }
                severity = alert_system.evaluate_and_alert(
                    sensor.machine_id, failure_prob, sensor_readings
                )

                return FailurePredictionResponse(
                    machine_id=sensor.machine_id,
                    failure_probability=round(failure_prob, 4),
                    failure_predicted=failure_predicted,
                    alert_severity=severity,
                    prediction_timestamp=datetime.utcnow().isoformat(),
                )
            except Exception as exc:
                logger.error("Prediction error: %s", exc)
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=str(exc),
                ) from exc

        return app

except ImportError:
    create_maintenance_app = None  # type: ignore[assignment]
    logger.warning("FastAPI not installed. API server unavailable.")


# ============================================================================
# MAIN — DEMO MODE
# ============================================================================

def main() -> None:
    # 1. Data ingestion
    ingestion = SensorDataIngestion(DATA_PATH)
    df = ingestion.load()

    # 2. Feature engineering
    fe = FeatureEngineer()
    df_feat = fe.build_features(df)
    feature_cols = fe.feature_columns
    # Keep only columns that exist after engineering
    feature_cols = [c for c in feature_cols if c in df_feat.columns]

    # 3. Anomaly detection
    detector = AnomalyDetector()
    detector.fit(df_feat)
    df_with_anomalies = detector.detect(df_feat)
    anomaly_pct = df_with_anomalies["anomaly"].mean() * 100
    logger.info("Anomaly rate: %.1f%%", anomaly_pct)

    # 4. Train / test split
    X = df_feat[feature_cols]
    y = df_feat[TARGET_COLUMN]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # 5. Train model
    trainer = MaintenanceModelTrainer()
    trainer.train(
        X_train.reset_index(drop=True),
        X_test.reset_index(drop=True),
        y_train.reset_index(drop=True),
        y_test.reset_index(drop=True),
        feature_cols,
    )

    # 6. Simulate automated retraining on new batch
    new_batch = df_feat.sample(100, random_state=7).reset_index(drop=True)
    trainer.retrain(new_batch, feature_cols)
    trainer.print_training_history()

    # 7. Save model
    model_path = trainer.save(MODEL_STORE_PATH)

    # 8. Alert system demo
    alert = AlertSystem()
    print("\n" + "=" * 60)
    print("  SAMPLE PREDICTIONS + ALERTS")
    print("=" * 60)
    for _, row in X_test.head(5).iterrows():
        prob = float(trainer.pipeline.predict_proba(row.to_frame().T)[0, 1])
        sev = alert.evaluate_and_alert(
            machine_id="M01",
            failure_probability=prob,
            sensor_readings={"temp": row.get("Temperature"), "vib": row.get("Vibration")},
        )
        print(f"  Failure probability: {prob:.3f}  Alert: {sev}")

    # 9. Start API
    if create_maintenance_app is not None:
        import uvicorn
        loaded = joblib.load(model_path)
        trainer.pipeline = loaded
        app = create_maintenance_app(trainer, fe, alert)
        print("\n  Starting FastAPI server on http://127.0.0.1:8001")
        print("  Docs: http://127.0.0.1:8001/docs\n")
        uvicorn.run(app, host="0.0.0.0", port=8001, log_level="info")


if __name__ == "__main__":
    main()

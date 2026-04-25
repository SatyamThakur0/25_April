"""
================================================================================
PROJECT 1: Smart Retail Demand Forecasting System
================================================================================
Author      : MLOps Assessment
Description : End-to-end ML pipeline for retail demand forecasting with
              MLflow versioning, drift detection, and FastAPI REST endpoint.
Dataset     : retail_sales_data.csv
              Columns: Date, ProductID, Category, Region, Price,
                       Discount, Holiday, UnitsSold (target)
Requirements: pip install fastapi uvicorn scikit-learn pandas numpy
              mlflow scipy joblib
Run API     : uvicorn project1_retail_demand_forecasting:app --reload
              OR python project1_retail_demand_forecasting.py  (demo mode)
================================================================================
"""

from __future__ import annotations

import logging
import os
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Logging configuration
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("RetailDemandForecasting")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DATA_PATH = Path("retail_sales_data.csv")          # update if running locally
MODEL_STORE_PATH = Path("models/retail")
MLFLOW_TRACKING_URI = "mlruns"                     # local MLflow tracking
EXPERIMENT_NAME = "retail_demand_forecasting"
DRIFT_THRESHOLD = 0.05                             # KS p-value threshold
TARGET_COLUMN = "UnitsSold"
CATEGORICAL_COLUMNS = ["ProductID", "Category", "Region"]
NUMERIC_COLUMNS = ["Price", "Discount", "Holiday",
                   "DayOfWeek", "Month", "Quarter", "IsWeekend"]


# ============================================================================
# STEP 1 — DATA INGESTION
# ============================================================================

class DataIngestion:
    """Loads and validates the raw retail CSV dataset."""

    def __init__(self, data_path: str | Path) -> None:
        self.data_path = Path(data_path)

    def load(self) -> pd.DataFrame:
        """Read CSV and return a validated DataFrame."""
        logger.info("Ingesting data from: %s", self.data_path)
        if not self.data_path.exists():
            raise FileNotFoundError(
                f"Dataset not found at {self.data_path}. "
                "Place retail_sales_data.csv in the working directory."
            )
        df = pd.read_csv(self.data_path)
        self._validate(df)
        logger.info("Loaded %d rows × %d columns.", *df.shape)
        return df

    @staticmethod
    def _validate(df: pd.DataFrame) -> None:
        """Assert expected columns are present and data is non-empty."""
        required = {"Date", "ProductID", "Category", "Region",
                    "Price", "Discount", "Holiday", "UnitsSold"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
        if df.empty:
            raise ValueError("Dataset is empty.")
        logger.info("Schema validation passed.")


# ============================================================================
# STEP 2 — PREPROCESSING
# ============================================================================

class DataPreprocessor:
    """
    Encodes categoricals, engineers temporal features, and stores
    per-column label encoders for inference-time transformation.
    """

    def __init__(self) -> None:
        self.label_encoders: dict[str, LabelEncoder] = {}

    # ------------------------------------------------------------------
    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit encoders on training data and return feature DataFrame."""
        df = self._engineer_features(df.copy())
        df = self._encode_categoricals(df, fit=True)
        logger.info("Preprocessing complete. Feature columns: %s", NUMERIC_COLUMNS)
        return df

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply already-fitted encoders to new data."""
        df = self._engineer_features(df.copy())
        df = self._encode_categoricals(df, fit=False)
        return df

    # ------------------------------------------------------------------
    @staticmethod
    def _engineer_features(df: pd.DataFrame) -> pd.DataFrame:
        """Extract calendar features from the Date column."""
        df["Date"] = pd.to_datetime(df["Date"])
        df["DayOfWeek"] = df["Date"].dt.dayofweek
        df["Month"] = df["Date"].dt.month
        df["Quarter"] = df["Date"].dt.quarter
        df["IsWeekend"] = (df["DayOfWeek"] >= 5).astype(int)
        return df

    def _encode_categoricals(self, df: pd.DataFrame, fit: bool) -> pd.DataFrame:
        """Label-encode categorical columns."""
        for col in CATEGORICAL_COLUMNS:
            if col not in df.columns:
                continue
            if fit:
                le = LabelEncoder()
                df[col + "_enc"] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
            else:
                le = self.label_encoders.get(col)
                if le is None:
                    raise RuntimeError(f"Encoder for '{col}' not fitted yet.")
                df[col + "_enc"] = df[col].astype(str).map(
                    lambda x, _le=le: (  # noqa: E731
                        _le.transform([x])[0]
                        if x in _le.classes_
                        else -1
                    )
                )
        return df

    @property
    def feature_columns(self) -> list[str]:
        """Ordered list of model input features."""
        return NUMERIC_COLUMNS + [c + "_enc" for c in CATEGORICAL_COLUMNS]


# ============================================================================
# STEP 3 — MODEL TRAINING & VERSIONING (MLflow)
# ============================================================================

class ModelTrainer:
    """
    Trains three candidate regressors, logs each run to MLflow,
    and persists the best model by RMSE.
    """

    CANDIDATES: dict[str, Any] = {
        "ridge": Ridge(alpha=1.0),
        "random_forest": RandomForestRegressor(
            n_estimators=100, max_depth=8, random_state=42, n_jobs=-1
        ),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=100, learning_rate=0.1, max_depth=4, random_state=42
        ),
    }

    def __init__(self, experiment_name: str = EXPERIMENT_NAME) -> None:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(experiment_name)
        self.best_model: Pipeline | None = None
        self.best_model_name: str = ""
        self.best_rmse: float = float("inf")

    # ------------------------------------------------------------------
    def train(
        self,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        y_train: pd.Series,
        y_test: pd.Series,
    ) -> Pipeline:
        """Train all candidates, log to MLflow, return best pipeline."""
        logger.info("Starting model training & MLflow logging.")

        for name, regressor in self.CANDIDATES.items():
            pipeline = Pipeline([
                ("scaler", StandardScaler()),
                ("model", regressor),
            ])
            with mlflow.start_run(run_name=f"{name}_{datetime.now():%Y%m%d_%H%M%S}"):
                pipeline.fit(X_train, y_train)
                metrics = self._evaluate(pipeline, X_test, y_test)

                # Log hyperparams + metrics
                mlflow.log_param("model_type", name)
                mlflow.log_params(regressor.get_params())
                mlflow.log_metrics(metrics)

                # Log model artifact
                mlflow.sklearn.log_model(
                    pipeline,
                    artifact_path="model",
                    registered_model_name=f"retail_{name}",
                )
                logger.info(
                    "[%s] RMSE=%.3f  MAE=%.3f  R²=%.3f",
                    name, metrics["rmse"], metrics["mae"], metrics["r2"],
                )

                if metrics["rmse"] < self.best_rmse:
                    self.best_rmse = metrics["rmse"]
                    self.best_model = pipeline
                    self.best_model_name = name

        logger.info("Best model: %s (RMSE=%.3f)", self.best_model_name, self.best_rmse)
        return self.best_model  # type: ignore[return-value]

    # ------------------------------------------------------------------
    @staticmethod
    def _evaluate(model: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
        """Compute RMSE, MAE, and R² for a fitted pipeline."""
        y_pred = model.predict(X)
        return {
            "rmse": float(np.sqrt(mean_squared_error(y, y_pred))),
            "mae": float(mean_absolute_error(y, y_pred)),
            "r2": float(r2_score(y, y_pred)),
        }

    # ------------------------------------------------------------------
    def save_best_model(self, path: Path) -> Path:
        """Persist the best pipeline to disk with joblib."""
        if self.best_model is None:
            raise RuntimeError("No model trained yet. Call train() first.")
        path.mkdir(parents=True, exist_ok=True)
        model_path = path / "best_model.pkl"
        joblib.dump(self.best_model, model_path)
        logger.info("Best model saved → %s", model_path)
        return model_path


# ============================================================================
# STEP 4 — DRIFT DETECTION
# ============================================================================

class DriftDetector:
    """
    Detects data drift between a reference (training) distribution and
    new (production) data using the Kolmogorov–Smirnov test.
    """

    def __init__(self, reference_data: pd.DataFrame, feature_cols: list[str]) -> None:
        self.reference = reference_data[feature_cols].copy()
        self.feature_cols = feature_cols

    def detect(self, new_data: pd.DataFrame) -> dict[str, dict]:
        """
        Run KS test per feature. Returns a dict of
        {feature: {statistic, p_value, drifted}}.
        """
        results: dict[str, dict] = {}
        drifted_features: list[str] = []

        for col in self.feature_cols:
            if col not in new_data.columns:
                continue
            stat, p_val = ks_2samp(
                self.reference[col].dropna(),
                new_data[col].dropna(),
            )
            drifted = p_val < DRIFT_THRESHOLD
            results[col] = {
                "ks_statistic": round(stat, 4),
                "p_value": round(p_val, 4),
                "drifted": drifted,
            }
            if drifted:
                drifted_features.append(col)

        if drifted_features:
            logger.warning("Drift detected in features: %s", drifted_features)
        else:
            logger.info("No significant drift detected.")

        return results


# ============================================================================
# STEP 5 — FASTAPI REST ENDPOINT
# ============================================================================
# Import guard — FastAPI is optional if running in demo mode
try:
    from fastapi import FastAPI, HTTPException, status
    from fastapi.responses import JSONResponse
    from pydantic import BaseModel, Field, validator

    # ------------------------------------------------------------------
    # Request / Response schemas
    # ------------------------------------------------------------------

    class DemandRequest(BaseModel):
        """Input schema for the /predict-demand endpoint."""
        product_id: str = Field(..., example="P101", description="Product identifier")
        date: str = Field(..., example="2024-06-15", description="Date (YYYY-MM-DD)")
        region: str = Field(..., example="North", description="Geographic region")
        price: float = Field(..., gt=0, example=29999.0, description="Unit price")
        discount: float = Field(0.0, ge=0, le=100, description="Discount percentage")
        holiday: int = Field(0, ge=0, le=1, description="1 if holiday, else 0")
        category: str = Field(..., example="Electronics", description="Product category")

        @validator("date")
        @classmethod
        def validate_date(cls, v: str) -> str:
            try:
                datetime.strptime(v, "%Y-%m-%d")
            except ValueError as exc:
                raise ValueError("Date must be in YYYY-MM-DD format.") from exc
            return v

    class DemandResponse(BaseModel):
        """Output schema for the /predict-demand endpoint."""
        product_id: str
        date: str
        region: str
        predicted_demand: float
        model_version: str
        prediction_timestamp: str

    # ------------------------------------------------------------------
    # FastAPI app factory
    # ------------------------------------------------------------------

    def create_app(pipeline: Pipeline, preprocessor: DataPreprocessor) -> FastAPI:
        """
        Build and return the FastAPI application.

        Parameters
        ----------
        pipeline     : Fitted sklearn Pipeline (scaler + regressor)
        preprocessor : Fitted DataPreprocessor (for inference transforms)
        """
        app = FastAPI(
            title="Retail Demand Forecasting API",
            description=(
                "Predicts product demand using a trained ML model. "
                "Built with FastAPI + MLflow + scikit-learn."
            ),
            version="1.0.0",
        )

        # ----- health check -----------------------------------------------
        @app.get("/health", tags=["Monitoring"])
        async def health_check() -> dict:
            """Liveness probe — returns 200 if the service is up."""
            return {"status": "healthy", "timestamp": datetime.utcnow().isoformat()}

        # ----- prediction endpoint ----------------------------------------
        @app.post(
            "/predict-demand",
            response_model=DemandResponse,
            status_code=status.HTTP_200_OK,
            tags=["Prediction"],
            summary="Predict product demand",
        )
        async def predict_demand(request: DemandRequest) -> DemandResponse:
            """
            Predict the expected units sold for a product on a given date
            in a specific region.

            - **product_id**: Unique product identifier (e.g., P101)
            - **date**: Target date in YYYY-MM-DD format
            - **region**: Sales region (e.g., North, South, East, West)
            - **price**: Product unit price
            - **discount**: Discount percentage (0–100)
            - **holiday**: 1 if the date is a holiday, 0 otherwise
            - **category**: Product category (e.g., Electronics, Furniture)
            """
            try:
                # Build a single-row DataFrame matching training schema
                raw = pd.DataFrame([{
                    "Date": request.date,
                    "ProductID": request.product_id,
                    "Category": request.category,
                    "Region": request.region,
                    "Price": request.price,
                    "Discount": request.discount,
                    "Holiday": request.holiday,
                }])

                # Apply same preprocessing used at training time
                processed = preprocessor.transform(raw)
                feature_cols = preprocessor.feature_columns
                X_infer = processed[feature_cols]

                # Generate prediction
                prediction = float(pipeline.predict(X_infer)[0])
                prediction = max(0.0, round(prediction, 2))  # clip negative

                return DemandResponse(
                    product_id=request.product_id,
                    date=request.date,
                    region=request.region,
                    predicted_demand=prediction,
                    model_version="1.0.0",
                    prediction_timestamp=datetime.utcnow().isoformat(),
                )
            except Exception as exc:
                logger.error("Prediction error: %s", exc)
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=f"Prediction failed: {str(exc)}",
                ) from exc

        return app

except ImportError:
    # FastAPI not installed — demo mode only
    create_app = None  # type: ignore[assignment]
    logger.warning("FastAPI not found. API server unavailable.")


# ============================================================================
# MAIN — DEMO / STANDALONE EXECUTION
# ============================================================================

def main() -> None:
    """
    Full ML lifecycle demo:
    1. Ingest → 2. Preprocess → 3. Train (MLflow) → 4. Evaluate → 5. Drift check
    """
    # 1. Data ingestion
    ingestion = DataIngestion(DATA_PATH)
    df = ingestion.load()

    # 2. Preprocessing
    preprocessor = DataPreprocessor()
    processed_df = preprocessor.fit_transform(df)

    X = processed_df[preprocessor.feature_columns]
    y = processed_df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 3. Train & version models
    trainer = ModelTrainer()
    best_pipeline = trainer.train(X_train, X_test, y_train, y_test)

    # 4. Save best model
    model_path = trainer.save_best_model(MODEL_STORE_PATH)

    # 5. Drift detection — simulate seasonal drift by perturbing Price/Discount
    logger.info("Running drift detection on simulated production data...")
    production_sample = processed_df.sample(50, random_state=99).copy()
    production_sample["Price"] = production_sample["Price"] * np.random.uniform(
        0.8, 1.4, size=len(production_sample)
    )
    drift_detector = DriftDetector(
        reference_data=processed_df,
        feature_cols=NUMERIC_COLUMNS,
    )
    drift_report = drift_detector.detect(production_sample)

    print("\n" + "=" * 60)
    print("  DRIFT DETECTION REPORT")
    print("=" * 60)
    for feature, result in drift_report.items():
        status_flag = "⚠ DRIFT" if result["drifted"] else "✓  OK"
        print(
            f"  {feature:<15} KS={result['ks_statistic']:.4f} "
            f"p={result['p_value']:.4f}  {status_flag}"
        )

    # 6. Sample inference
    print("\n" + "=" * 60)
    print("  SAMPLE PREDICTION")
    print("=" * 60)
    sample_input = pd.DataFrame([{
        "Date": "2024-07-04",
        "ProductID": "P101",
        "Category": "Electronics",
        "Region": "North",
        "Price": 35000,
        "Discount": 10,
        "Holiday": 1,
    }])
    sample_processed = preprocessor.transform(sample_input)
    prediction = best_pipeline.predict(sample_processed[preprocessor.feature_columns])
    print(f"  Predicted demand: {prediction[0]:.1f} units")

    print(f"\n  MLflow runs stored in: {MLFLOW_TRACKING_URI}/")
    print(f"  Best model saved at : {model_path}\n")

    # ------------------------------------------------------------------
    # Start API server if FastAPI available
    # ------------------------------------------------------------------
    if create_app is not None:
        import uvicorn
        best_pipeline_loaded = joblib.load(model_path)
        app = create_app(best_pipeline_loaded, preprocessor)
        print("  Starting FastAPI server on http://127.0.0.1:8000")
        print("  Docs available at http://127.0.0.1:8000/docs\n")
        uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")


if __name__ == "__main__":
    main()

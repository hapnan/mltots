"""
FastAPI application for Lead Scoring Prediction
Menggunakan TensorFlow Deep Learning Model
"""
from typing import Any
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from tensorflow.python import keras
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
import logging
from contextlib import asynccontextmanager
from sklearn.base import BaseEstimator, TransformerMixin

from api.schemas import (
    CustomerData,
    BatchCustomerData,
    PredictionResponse,
    BatchPredictionResponse,
    HealthResponse
)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Custom transformers (diperlukan untuk load preprocessor)
class CustomImputer(BaseEstimator, TransformerMixin):
    """Transformer kustom untuk menerapkan logika imputation rule-based."""
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X_copy = X.copy()

        # Logika Imputasi untuk 'unknown' (Job & Education)
        X_copy.loc[(X_copy['age']>60) & (X_copy['job']=='unknown'), 'job'] = 'retired'
        X_copy.loc[(X_copy['education']=='unknown') & (X_copy['job']=='management'), 'education'] = 'university.degree'
        X_copy.loc[(X_copy['education']=='unknown') & (X_copy['job']=='services'), 'education'] = 'high.school'
        X_copy.loc[(X_copy['education']=='unknown') & (X_copy['job']=='housemaid'), 'education'] = 'basic.4y'
        X_copy.loc[(X_copy['job'] == 'unknown') & (X_copy['education']=='basic.4y'), 'job'] = 'blue-collar'
        X_copy.loc[(X_copy['job'] == 'unknown') & (X_copy['education']=='basic.6y'), 'job'] = 'blue-collar'
        X_copy.loc[(X_copy['job'] == 'unknown') & (X_copy['education']=='basic.9y'), 'job'] = 'blue-collar'
        X_copy.loc[(X_copy['job']=='unknown') & (X_copy['education']=='professional.course'), 'job'] = 'technician'

        return X_copy

class CyclicalFeatureTransformer(BaseEstimator, TransformerMixin):
    """Mengubah fitur siklus (month, day_of_week) menjadi sin dan cos."""
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X_copy = X.copy()

        # Transformasi Bulan
        month_map = {'mar':3, 'apr':4, 'may':5, 'jun':6, 'jul':7, 'aug':8, 'sep':9, 'oct':10, 'nov':11, 'dec':12}
        X_copy['month_num'] = X_copy['month'].map(month_map)
        X_copy['month_sin'] = np.sin(2 * np.pi * X_copy['month_num']/12)
        X_copy['month_cos'] = np.cos(2 * np.pi * X_copy['month_num']/12)
        X_copy.drop(columns=['month', 'month_num'], inplace=True)

        # Transformasi Hari
        day_map = {'mon':1, 'tue':2, 'wed':3, 'thu':4, 'fri':5}
        X_copy['day_num'] = X_copy['day_of_week'].map(day_map)
        X_copy['day_sin'] = np.sin(2 * np.pi * X_copy['day_num']/5)
        X_copy['day_cos'] = np.cos(2 * np.pi * X_copy['day_num']/5)
        X_copy.drop(columns=['day_of_week', 'day_num'], inplace=True)

        return X_copy

    def get_feature_names_out(self, input_features=None):
        return ['month_sin', 'month_cos', 'day_sin', 'day_cos']

# Global variables untuk model dan preprocessor
model: Any = None
preprocessor: Any = None
metadata: Any = None

MODEL_DIR = Path("saved_models")
MODEL_PATH = MODEL_DIR / "lead_scoring_model.keras"
PREPROCESSOR_PATH = MODEL_DIR / "preprocessor.pkl"
METADATA_PATH = MODEL_DIR / "model_metadata.pkl"


def load_model_and_preprocessor():
    """Load model dan preprocessor saat aplikasi startup"""
    global model, preprocessor, metadata
    
    try:
        logger.info("Loading model and preprocessor...")
        
        
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model not found at {MODEL_PATH}")
        
        # Load model dengan custom_objects untuk menghindari masalah compatibility
        # Gunakan safe_mode=False untuk file .keras
        import tensorflow as tf
        model = tf.keras.models.load_model(str(MODEL_PATH), compile=False, safe_mode=False)
        
        # Recompile model dengan metrics yang diperlukan
        model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        logger.info(f"✓ Model loaded from {MODEL_PATH}")
        
        # Load preprocessor
        if not PREPROCESSOR_PATH.exists():
            raise FileNotFoundError(f"Preprocessor not found at {PREPROCESSOR_PATH}")
        preprocessor = joblib.load(PREPROCESSOR_PATH)
        logger.info(f"✓ Preprocessor loaded from {PREPROCESSOR_PATH}")
        
        # Load metadata
        if METADATA_PATH.exists():
            metadata = joblib.load(METADATA_PATH)
            logger.info(f"✓ Metadata loaded from {METADATA_PATH}")
        else:
            metadata = {}
            logger.warning("Metadata file not found, using defaults")
        
        logger.info("All components loaded successfully!")
        
    except Exception as e:
        logger.error(f"Error loading model/preprocessor: {str(e)}")
        raise


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle manager untuk FastAPI"""
    # Startup: Load model
    load_model_and_preprocessor()
    yield
    # Shutdown: Cleanup (jika diperlukan)
    logger.info("Shutting down...")


# Initialize FastAPI app
app = FastAPI(
    title="Lead Scoring API",
    description="REST API untuk prediksi Lead Scoring menggunakan Deep Learning (TensorFlow)",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware (untuk akses dari frontend)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Sesuaikan dengan domain frontend Anda
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_confidence_level(score: float) -> str:
    """Tentukan confidence level berdasarkan score"""
    if score >= 0.7:
        return "High"
    elif score >= 0.4:
        return "Medium"
    else:
        return "Low"


def get_recommendation(score: float, prediction: int) -> str:
    """Berikan rekomendasi untuk sales team"""
    if prediction == 1:
        if score >= 0.8:
            return "High priority - Contact immediately with personalized offer"
        elif score >= 0.6:
            return "Medium-High priority - Contact within 24 hours"
        else:
            return "Medium priority - Follow up within 2-3 days"
    else:
        if score < 0.2:
            return "Low priority - Consider nurturing campaign"
        else:
            return "Low-Medium priority - Add to newsletter list"


def preprocess_customer_data(customer: CustomerData) -> pd.DataFrame:
    """Convert customer data ke DataFrame untuk preprocessing"""
    # Convert Pydantic model to dict
    data_dict = customer.model_dump(by_alias=True)
    
    # Create DataFrame (single row)
    df = pd.DataFrame([data_dict])
    
    return df


@app.get("/", tags=["General"])
async def root():
    """Root endpoint"""
    return {
        "message": "Lead Scoring API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", response_model=HealthResponse, tags=["General"])
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy" if model is not None and preprocessor is not None else "unhealthy",
        model_loaded=model is not None,
        preprocessor_loaded=preprocessor is not None,
        model_type=metadata.get("model_type", "unknown") if metadata else "unknown",
        n_features=metadata.get("n_features", 0) if metadata else 0
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict_single(customer: CustomerData):
    """
    Prediksi lead score untuk satu nasabah
    
    Returns probabilitas deposit dan rekomendasi untuk sales team
    """
    try:
        if model is None or preprocessor is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model or preprocessor not loaded"
            )
        
        # Preprocess data
        df = preprocess_customer_data(customer)
        X_transformed = preprocessor.transform(df)
        X_array = np.array(X_transformed, dtype=np.float32)
        
        # Predict
        score = float(model.predict(X_array, verbose=0)[0][0])
        prediction = int(score > 0.5)
        
        # Generate response
        return PredictionResponse(
            lead_score=round(score, 4),
            prediction=prediction,
            confidence=get_confidence_level(score),
            recommendation=get_recommendation(score, prediction)
        )
        
    except Exception as e:
        logger.error(f"Error during prediction: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction error: {str(e)}"
        )


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Prediction"])
async def predict_batch(batch_data: BatchCustomerData):
    """
    Prediksi lead score untuk multiple nasabah (batch processing)
    
    Maximum 1000 customers per request
    """
    try:
        if model is None or preprocessor is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model or preprocessor not loaded"
            )
        
        predictions = []
        scores = []
        
        # Process each customer
        for customer in batch_data.customers:
            df = preprocess_customer_data(customer)
            X_transformed = preprocessor.transform(df)
            X_array = np.array(X_transformed, dtype=np.float32)
            
            # Predict
            score = float(model.predict(X_array, verbose=0)[0][0])
            prediction = int(score > 0.5)
            
            predictions.append(
                PredictionResponse(
                    lead_score=round(score, 4),
                    prediction=prediction,
                    confidence=get_confidence_level(score),
                    recommendation=get_recommendation(score, prediction)
                )
            )
            scores.append(score)
        
        # Calculate statistics
        high_priority_count = sum(1 for p in predictions if p.confidence == "High")
        avg_score = sum(scores) / len(scores) if scores else 0
        
        return BatchPredictionResponse(
            predictions=predictions,
            total_customers=len(batch_data.customers),
            high_priority_count=high_priority_count,
            average_score=round(avg_score, 4)
        )
        
    except Exception as e:
        logger.error(f"Error during batch prediction: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch prediction error: {str(e)}"
        )


@app.get("/model/info", tags=["Model"])
async def model_info():
    """Get information tentang model yang sedang digunakan"""
    if metadata:
        return {
            "model_metadata": metadata,
            "status": "Model loaded and ready"
        }
    return {
        "status": "Metadata not available"
    }


# Error handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail}
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    logger.error(f"Unhandled exception: {str(exc)}")
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "Internal server error"}
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,  # Auto-reload saat development
        log_level="info"
    )

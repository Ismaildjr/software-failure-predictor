from fastapi import FastAPI, HTTPException, UploadFile, File, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from typing import List, Optional, Dict, Any
import pandas as pd
import numpy as np
import logging
import os
import json
from datetime import datetime
import traceback

# Import the model pipeline components
from modelpipeline import ErrorCriticalPredictor, load_data, train_model
from models import (
    PredictionRequest, 
    PredictionResponse, 
    BatchPredictionRequest,
    BatchPredictionResponse,
    ModelInfo,
    TrainingRequest,
    TrainingResponse
)
from utils import setup_logging, validate_csv_file

# Setup logging
setup_logging()
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Log Error Prediction API",
    description="API for predicting future errors from log data using machine learning",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for model management
predictor = None
model_loaded = False
model_path = "error_critical_predictor.keras"
artifacts_path = "preprocessing_artifacts.joblib"

class ModelManager:
    """Manages model loading and prediction operations"""
    
    def __init__(self):
        self.predictor = None
        self.model_loaded = False
        
    def load_model(self):
        """Load the trained model and artifacts"""
        try:
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Model file not found: {model_path}")
            if not os.path.exists(artifacts_path):
                raise FileNotFoundError(f"Artifacts file not found: {artifacts_path}")
                
            self.predictor = ErrorCriticalPredictor(model_path, artifacts_path)
            self.model_loaded = True
            logger.info("Model loaded successfully")
            return True
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            self.model_loaded = False
            return False
    
    def predict(self, df: pd.DataFrame) -> pd.Series:
        """Make predictions on the given dataframe"""
        if not self.model_loaded or self.predictor is None:
            raise RuntimeError("Model not loaded. Please load the model first.")
        return self.predictor.predict(df)

# Initialize model manager
model_manager = ModelManager()

@app.on_event("startup")
async def startup_event():
    """Initialize the application on startup"""
    logger.info("Starting Log Error Prediction API...")
    # Try to load the model if it exists
    if os.path.exists(model_path) and os.path.exists(artifacts_path):
        model_manager.load_model()
        logger.info("Model loaded on startup")
    else:
        logger.warning("Model files not found. Please train the model first.")

@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Log Error Prediction API",
        "version": "1.0.0",
        "docs": "/docs",
        "status": "running"
    }

@app.get("/health", response_model=Dict[str, Any])
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "model_loaded": model_manager.model_loaded,
        "model_path": model_path if os.path.exists(model_path) else None,
        "artifacts_path": artifacts_path if os.path.exists(artifacts_path) else None
    }

@app.get("/model/info", response_model=ModelInfo)
async def get_model_info():
    """Get information about the loaded model"""
    if not model_manager.model_loaded:
        raise HTTPException(status_code=404, detail="Model not loaded")
    
    model_file_size = os.path.getsize(model_path) if os.path.exists(model_path) else 0
    artifacts_file_size = os.path.getsize(artifacts_path) if os.path.exists(artifacts_path) else 0
    
    return ModelInfo(
        model_loaded=model_manager.model_loaded,
        model_path=model_path,
        artifacts_path=artifacts_path,
        model_file_size=model_file_size,
        artifacts_file_size=artifacts_file_size,
        window_size=model_manager.predictor.window_size if model_manager.predictor else None,
        required_columns=model_manager.predictor.artifacts['required_columns'] if model_manager.predictor else []
    )

@app.post("/model/load")
async def load_model():
    """Load the trained model"""
    try:
        success = model_manager.load_model()
        if success:
            return {"message": "Model loaded successfully", "status": "success"}
        else:
            raise HTTPException(status_code=500, detail="Failed to load model")
    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error loading model: {str(e)}")

@app.post("/predict", response_model=PredictionResponse)
async def predict_single(request: PredictionRequest):
    """Predict error probability for a single log entry"""
    if not model_manager.model_loaded:
        raise HTTPException(status_code=400, detail="Model not loaded. Please load the model first.")
    
    try:
        # Convert request to DataFrame
        df = pd.DataFrame([{
            'Timestamp': request.timestamp,
            'Message': request.message,
            'Level': request.level,
            'Source': request.source,
            'Event ID': request.event_id,
            'Task Category': request.task_category
        }])
        
        # Make prediction
        predictions = model_manager.predict(df)
        
        return PredictionResponse(
            timestamp=request.timestamp,
            message=request.message,
            level=request.level,
            source=request.source,
            event_id=request.event_id,
            task_category=request.task_category,
            error_probability=float(predictions.iloc[0]),
            predicted_issue=int(predictions.iloc[0] > 0.5),
            prediction_timestamp=datetime.now().isoformat()
        )
        
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(request: BatchPredictionRequest):
    """Predict error probabilities for multiple log entries"""
    if not model_manager.model_loaded:
        raise HTTPException(status_code=400, detail="Model not loaded. Please load the model first.")
    
    try:
        # Convert request to DataFrame
        df = pd.DataFrame([
            {
                'Timestamp': entry.timestamp,
                'Message': entry.message,
                'Level': entry.level,
                'Source': entry.source,
                'Event ID': entry.event_id,
                'Task Category': entry.task_category
            }
            for entry in request.log_entries
        ])
        
        # Make predictions
        predictions = model_manager.predict(df)
        
        # Format response
        results = []
        for i, entry in enumerate(request.log_entries):
            results.append({
                "timestamp": entry.timestamp,
                "message": entry.message,
                "level": entry.level,
                "source": entry.source,
                "event_id": entry.event_id,
                "task_category": entry.task_category,
                "error_probability": float(predictions.iloc[i]),
                "predicted_issue": int(predictions.iloc[i] > 0.5)
            })
        
        return BatchPredictionResponse(
            predictions=results,
            total_entries=len(results),
            prediction_timestamp=datetime.now().isoformat()
        )
        
    except Exception as e:
        logger.error(f"Batch prediction error: {str(e)}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")

@app.post("/predict/file")
async def predict_from_file(file: UploadFile = File(...)):
    """Predict error probabilities from uploaded CSV file"""
    if not model_manager.model_loaded:
        raise HTTPException(status_code=400, detail="Model not loaded. Please load the model first.")
    
    try:
        # Validate file
        if not file.filename.endswith('.csv'):
            raise HTTPException(status_code=400, detail="File must be a CSV")
        
        # Read CSV file
        df = pd.read_csv(file.file, encoding='latin-1', on_bad_lines='warn')
        
        # Validate required columns
        required_columns = model_manager.predictor.artifacts['required_columns']
        missing_columns = set(required_columns) - set(df.columns)
        if missing_columns:
            raise HTTPException(
                status_code=400, 
                detail=f"Missing required columns: {list(missing_columns)}"
            )
        
        # Make predictions
        predictions = model_manager.predict(df)
        
        # Add predictions to dataframe
        df['Error_Critical_Probability'] = predictions
        df['Predicted_Issue'] = (predictions > 0.5).astype(int)
        
        # Convert to JSON for response
        result_df = df[['Timestamp', 'Message', 'Level', 'Source', 'Event ID', 'Task Category', 
                       'Error_Critical_Probability', 'Predicted_Issue']].copy()
        
        return {
            "message": "Predictions completed successfully",
            "total_entries": len(df),
            "predictions": result_df.to_dict('records'),
            "prediction_timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"File prediction error: {str(e)}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"File prediction failed: {str(e)}")

@app.post("/train", response_model=TrainingResponse)
async def train_model_endpoint(background_tasks: BackgroundTasks, request: TrainingRequest):
    """Train the model with specified parameters"""
    try:
        # Start training in background
        background_tasks.add_task(train_model)
        
        return TrainingResponse(
            message="Model training started in background",
            status="started",
            timestamp=datetime.now().isoformat()
        )
        
    except Exception as e:
        logger.error(f"Training error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Training failed: {str(e)}")

@app.get("/train/status")
async def get_training_status():
    """Get training status (placeholder for future implementation)"""
    return {
        "status": "completed",  # This would be dynamic in a real implementation
        "message": "Training status endpoint - implement with proper job tracking",
        "timestamp": datetime.now().isoformat()
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000) 
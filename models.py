from pydantic import BaseModel, Field, validator
from typing import List, Optional, Dict, Any
from datetime import datetime
import pandas as pd

class LogEntry(BaseModel):
    """Single log entry for prediction"""
    timestamp: str = Field(..., description="Timestamp of the log entry")
    message: str = Field(..., description="Log message content")
    level: str = Field(..., description="Log level (INFO, WARNING, ERROR, etc.)")
    source: str = Field(..., description="Source of the log entry")
    event_id: str = Field(..., description="Event ID")
    task_category: str = Field(..., description="Task category")

    @validator('timestamp')
    def validate_timestamp(cls, v):
        try:
            pd.to_datetime(v)
            return v
        except:
            raise ValueError('Invalid timestamp format')

    class Config:
        schema_extra = {
            "example": {
                "timestamp": "2024-01-15T10:30:00",
                "message": "Database connection failed",
                "level": "ERROR",
                "source": "Database",
                "event_id": "2001",
                "task_category": "Database"
            }
        }

class PredictionRequest(BaseModel):
    """Request model for single prediction"""
    timestamp: str = Field(..., description="Timestamp of the log entry")
    message: str = Field(..., description="Log message content")
    level: str = Field(..., description="Log level")
    source: str = Field(..., description="Source of the log entry")
    event_id: str = Field(..., description="Event ID")
    task_category: str = Field(..., description="Task category")

class PredictionResponse(BaseModel):
    """Response model for single prediction"""
    timestamp: str
    message: str
    level: str
    source: str
    event_id: str
    task_category: str
    error_probability: float = Field(..., ge=0.0, le=1.0, description="Probability of error")
    predicted_issue: int = Field(..., ge=0, le=1, description="Binary prediction (0 or 1)")
    prediction_timestamp: str

class BatchPredictionRequest(BaseModel):
    """Request model for batch prediction"""
    log_entries: List[LogEntry] = Field(..., min_items=1, max_items=1000, description="List of log entries")

class BatchPredictionResponse(BaseModel):
    """Response model for batch prediction"""
    predictions: List[Dict[str, Any]]
    total_entries: int
    prediction_timestamp: str

class TrainingRequest(BaseModel):
    """Request model for model training"""
    files: Optional[List[str]] = Field(default=None, description="List of training file paths")
    window_size: Optional[int] = Field(default=10, ge=5, le=50, description="Sequence window size")
    epochs: Optional[int] = Field(default=100, ge=10, le=500, description="Training epochs")

class TrainingResponse(BaseModel):
    """Response model for training status"""
    message: str
    status: str
    timestamp: str

class ModelInfo(BaseModel):
    """Model information response"""
    model_loaded: bool
    model_path: Optional[str]
    artifacts_path: Optional[str]
    model_file_size: Optional[int]
    artifacts_file_size: Optional[int]
    window_size: Optional[int]
    required_columns: List[str]

class ErrorResponse(BaseModel):
    """Error response model"""
    detail: str
    timestamp: str
    error_type: str 
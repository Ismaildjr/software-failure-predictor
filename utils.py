import logging
import os
import pandas as pd
from typing import List, Dict, Any
from fastapi import UploadFile, HTTPException
import json
from datetime import datetime

def setup_logging(log_level: str = "INFO") -> None:
    """Setup logging configuration for the application"""
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('api.log'),
            logging.StreamHandler()
        ]
    )

def validate_csv_file(file: UploadFile) -> bool:
    """Validate uploaded CSV file"""
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="File must be a CSV")
    
    # Check file size (max 50MB)
    file.file.seek(0, 2)  # Seek to end
    file_size = file.file.tell()
    file.file.seek(0)  # Reset to beginning
    
    if file_size > 50 * 1024 * 1024:  # 50MB
        raise HTTPException(status_code=400, detail="File size too large. Maximum 50MB allowed.")
    
    return True

def validate_log_data(df: pd.DataFrame, required_columns: List[str]) -> Dict[str, Any]:
    """Validate log data format and content"""
    validation_result = {
        "valid": True,
        "errors": [],
        "warnings": []
    }
    
    # Check required columns
    missing_columns = set(required_columns) - set(df.columns)
    if missing_columns:
        validation_result["valid"] = False
        validation_result["errors"].append(f"Missing required columns: {list(missing_columns)}")
    
    # Check for empty dataframe
    if df.empty:
        validation_result["valid"] = False
        validation_result["errors"].append("DataFrame is empty")
    
    # Check timestamp column
    if 'Timestamp' in df.columns:
        try:
            pd.to_datetime(df['Timestamp'], errors='coerce')
            null_timestamps = df['Timestamp'].isnull().sum()
            if null_timestamps > 0:
                validation_result["warnings"].append(f"Found {null_timestamps} null timestamps")
        except Exception as e:
            validation_result["valid"] = False
            validation_result["errors"].append(f"Invalid timestamp format: {str(e)}")
    
    # Check message column
    if 'Message' in df.columns:
        empty_messages = df['Message'].isnull().sum()
        if empty_messages > 0:
            validation_result["warnings"].append(f"Found {empty_messages} empty messages")
    
    return validation_result

def format_prediction_response(df: pd.DataFrame, predictions: pd.Series) -> List[Dict[str, Any]]:
    """Format prediction results for API response"""
    results = []
    
    for i, (_, row) in enumerate(df.iterrows()):
        result = {
            "timestamp": str(row.get('Timestamp', '')),
            "message": str(row.get('Message', '')),
            "level": str(row.get('Level', '')),
            "source": str(row.get('Source', '')),
            "event_id": str(row.get('Event ID', '')),
            "task_category": str(row.get('Task Category', '')),
            "error_probability": float(predictions.iloc[i]) if i < len(predictions) else 0.0,
            "predicted_issue": int(predictions.iloc[i] > 0.5) if i < len(predictions) else 0
        }
        results.append(result)
    
    return results

def save_prediction_log(request_data: Dict[str, Any], response_data: Dict[str, Any]) -> None:
    """Save prediction request and response for logging purposes"""
    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "request": request_data,
        "response": response_data
    }
    
    try:
        with open('prediction_log.jsonl', 'a') as f:
            f.write(json.dumps(log_entry) + '\n')
    except Exception as e:
        logging.error(f"Failed to save prediction log: {str(e)}")

def get_model_metadata() -> Dict[str, Any]:
    """Get metadata about the trained model"""
    metadata = {
        "model_loaded": False,
        "model_path": None,
        "artifacts_path": None,
        "model_file_size": None,
        "artifacts_file_size": None,
        "last_modified": None
    }
    
    model_path = "error_critical_predictor.keras"
    artifacts_path = "preprocessing_artifacts.joblib"
    
    if os.path.exists(model_path):
        metadata["model_loaded"] = True
        metadata["model_path"] = model_path
        metadata["model_file_size"] = os.path.getsize(model_path)
        metadata["last_modified"] = datetime.fromtimestamp(
            os.path.getmtime(model_path)
        ).isoformat()
    
    if os.path.exists(artifacts_path):
        metadata["artifacts_path"] = artifacts_path
        metadata["artifacts_file_size"] = os.path.getsize(artifacts_path)
    
    return metadata

def create_sample_data() -> List[Dict[str, Any]]:
    """Create sample log data for testing"""
    return [
        {
            "timestamp": "2024-01-15T10:30:00",
            "message": "Application started successfully",
            "level": "INFO",
            "source": "Application",
            "event_id": "1001",
            "task_category": "System"
        },
        {
            "timestamp": "2024-01-15T10:31:00",
            "message": "Database connection failed",
            "level": "ERROR",
            "source": "Database",
            "event_id": "2001",
            "task_category": "Database"
        },
        {
            "timestamp": "2024-01-15T10:32:00",
            "message": "Memory usage high",
            "level": "WARNING",
            "source": "System",
            "event_id": "3001",
            "task_category": "Monitoring"
        }
    ] 
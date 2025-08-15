#!/usr/bin/env python3
"""
Startup script for the Log Error Prediction API
This script handles model training and API startup in the correct order.
"""

import os
import sys
import subprocess
import time
import logging
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def check_dependencies():
    """Check if required dependencies are installed"""
    try:
        import fastapi
        import uvicorn
        import tensorflow
        import sklearn
        import pandas
        import numpy
        logger.info("✅ All required dependencies are installed")
        return True
    except ImportError as e:
        logger.error(f"❌ Missing dependency: {e}")
        logger.info("Please install dependencies with: pip install -r requirements.txt")
        return False

def check_data_files():
    """Check if required data files exist"""
    required_files = [
        'hc.csv',
        'windows performance.csv', 
        'app 1c.csv',
        'sys 1.csv',
        'synthetic_logs.csv',
        'pre.csv',
        'sys 3.csv'
    ]
    
    existing_files = []
    missing_files = []
    
    for file in required_files:
        if os.path.exists(file):
            existing_files.append(file)
        else:
            missing_files.append(file)
    
    if existing_files:
        logger.info(f"✅ Found data files: {existing_files}")
    if missing_files:
        logger.warning(f"⚠️  Missing data files: {missing_files}")
        logger.info("You can still train with available files or add missing files later")
    
    return len(existing_files) > 0

def train_model_if_needed():
    """Train the model if it doesn't exist"""
    model_path = "error_critical_predictor.keras"
    artifacts_path = "preprocessing_artifacts.joblib"
    
    if os.path.exists(model_path) and os.path.exists(artifacts_path):
        logger.info("✅ Model files already exist, skipping training")
        return True
    
    logger.info("🚀 Starting model training...")
    logger.info("This may take several minutes depending on your data size and system performance")
    
    try:
        # Import and run training
        from modelpipeline import train_model
        train_model()
        logger.info("✅ Model training completed successfully")
        return True
    except Exception as e:
        logger.error(f"❌ Model training failed: {str(e)}")
        logger.info("You can still start the API and train later using the /train endpoint")
        return False

def start_api():
    """Start the FastAPI server"""
    logger.info("🚀 Starting FastAPI server...")
    logger.info("API will be available at: http://localhost:8000")
    logger.info("API documentation: http://localhost:8000/docs")
    
    try:
        import uvicorn
        uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
    except KeyboardInterrupt:
        logger.info("🛑 API server stopped by user")
    except Exception as e:
        logger.error(f"❌ Failed to start API server: {str(e)}")

def main():
    """Main startup function"""
    logger.info("=" * 50)
    logger.info("🚀 Log Error Prediction API Startup")
    logger.info("=" * 50)
    
    # Check dependencies
    if not check_dependencies():
        sys.exit(1)
    
    # Check data files
    if not check_data_files():
        logger.warning("⚠️  No data files found. You'll need to add data files before training.")
    
    # Train model if needed
    train_model_if_needed()
    
    # Start API
    start_api()

if __name__ == "__main__":
    main() 
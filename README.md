# Log Error Prediction API

A FastAPI-based REST API for predicting future errors from log data using machine learning. This API wraps a sophisticated log analysis model that uses transformer architecture and advanced text processing to predict error probabilities.

## Features

- **Single Prediction**: Predict error probability for individual log entries
- **Batch Prediction**: Process multiple log entries at once
- **File Upload**: Upload CSV files for bulk prediction
- **Model Training**: Train the model with custom parameters
- **Health Monitoring**: API health checks and model status
- **Comprehensive Logging**: Detailed request/response logging

## Prerequisites

- Python 3.8+
- Required data files (CSV logs)
- Sufficient memory for model training (recommended 8GB+)

## Installation

1. **Clone or download the project files**

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Prepare your log data files** (CSV format with required columns):
   - `Timestamp`: ISO format timestamps
   - `Message`: Log message content
   - `Level`: Log level (INFO, WARNING, ERROR, etc.)
   - `Source`: Source of the log entry
   - `Event ID`: Event identifier
   - `Task Category`: Task category

4. **Train the model** (if not already trained):
   ```bash
   python modelpipeline.py
   ```

## Running the API

### Development Server
```bash
python app.py
```

### Production Server
```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --workers 4
```

The API will be available at:
- **API Documentation**: http://localhost:8000/docs
- **Alternative Docs**: http://localhost:8000/redoc
- **Health Check**: http://localhost:8000/health

## API Endpoints

### 1. Health Check
```http
GET /health
```
Returns API health status and model information.

### 2. Model Information
```http
GET /model/info
```
Returns detailed information about the loaded model.

### 3. Load Model
```http
POST /model/load
```
Loads the trained model and artifacts.

### 4. Single Prediction
```http
POST /predict
```
Predict error probability for a single log entry.

**Request Body**:
```json
{
  "timestamp": "2024-01-15T10:30:00",
  "message": "Database connection failed",
  "level": "ERROR",
  "source": "Database",
  "event_id": "2001",
  "task_category": "Database"
}
```

**Response**:
```json
{
  "timestamp": "2024-01-15T10:30:00",
  "message": "Database connection failed",
  "level": "ERROR",
  "source": "Database",
  "event_id": "2001",
  "task_category": "Database",
  "error_probability": 0.85,
  "predicted_issue": 1,
  "prediction_timestamp": "2024-01-15T10:30:00"
}
```

### 5. Batch Prediction
```http
POST /predict/batch
```
Predict error probabilities for multiple log entries.

**Request Body**:
```json
{
  "log_entries": [
    {
      "timestamp": "2024-01-15T10:30:00",
      "message": "Application started",
      "level": "INFO",
      "source": "Application",
      "event_id": "1001",
      "task_category": "System"
    },
    {
      "timestamp": "2024-01-15T10:31:00",
      "message": "Database error",
      "level": "ERROR",
      "source": "Database",
      "event_id": "2001",
      "task_category": "Database"
    }
  ]
}
```

### 6. File Upload Prediction
```http
POST /predict/file
```
Upload a CSV file for bulk prediction.

**Request**: Multipart form with CSV file

### 7. Train Model
```http
POST /train
```
Start model training in the background.

**Request Body**:
```json
{
  "files": ["hc.csv", "windows performance.csv"],
  "window_size": 10,
  "epochs": 100
}
```

## Usage Examples

### Python Client Example
```python
import requests
import json

# API base URL
base_url = "http://localhost:8000"

# Single prediction
prediction_data = {
    "timestamp": "2024-01-15T10:30:00",
    "message": "Database connection timeout",
    "level": "ERROR",
    "source": "Database",
    "event_id": "2001",
    "task_category": "Database"
}

response = requests.post(f"{base_url}/predict", json=prediction_data)
result = response.json()
print(f"Error probability: {result['error_probability']}")

# Batch prediction
batch_data = {
    "log_entries": [
        {
            "timestamp": "2024-01-15T10:30:00",
            "message": "Application started",
            "level": "INFO",
            "source": "Application",
            "event_id": "1001",
            "task_category": "System"
        },
        {
            "timestamp": "2024-01-15T10:31:00",
            "message": "Memory usage high",
            "level": "WARNING",
            "source": "System",
            "event_id": "3001",
            "task_category": "Monitoring"
        }
    ]
}

response = requests.post(f"{base_url}/predict/batch", json=batch_data)
results = response.json()
for pred in results['predictions']:
    print(f"Message: {pred['message']}, Error prob: {pred['error_probability']}")
```

### cURL Examples
```bash
# Health check
curl http://localhost:8000/health

# Single prediction
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{
       "timestamp": "2024-01-15T10:30:00",
       "message": "Database connection failed",
       "level": "ERROR",
       "source": "Database",
       "event_id": "2001",
       "task_category": "Database"
     }'

# File upload
curl -X POST "http://localhost:8000/predict/file" \
     -F "file=@your_logs.csv"
```

## Model Architecture

The underlying model uses:
- **Transformer Architecture**: Multi-head attention mechanism
- **LSTM Layers**: For sequence modeling
- **Text Processing**: TF-IDF vectorization with SVD dimensionality reduction
- **Feature Engineering**: Temporal features, target encoding, error pattern detection
- **Advanced Preprocessing**: SMOTE-Tomek resampling for imbalanced data
- **Focal Loss**: For handling class imbalance

## Configuration

### Environment Variables
Create a `.env` file for configuration:
```env
LOG_LEVEL=INFO
MODEL_PATH=error_critical_predictor.keras
ARTIFACTS_PATH=preprocessing_artifacts.joblib
MAX_FILE_SIZE=52428800  # 50MB in bytes
```

### Model Parameters
- **Window Size**: Sequence length for prediction (default: 10)
- **Epochs**: Training iterations (default: 100)
- **Batch Size**: Training batch size (default: 128)

## Monitoring and Logging

- **API Logs**: `api.log`
- **Prediction Logs**: `prediction_log.jsonl`
- **Model Training Logs**: TensorBoard logs in `logs/` directory

## Error Handling

The API includes comprehensive error handling:
- Input validation
- Model loading errors
- File format validation
- Memory management
- Graceful degradation

## Performance Considerations

- **Memory**: Model requires ~2-4GB RAM when loaded
- **CPU**: Multi-threaded prediction for batch requests
- **File Size**: Maximum 50MB for uploaded files
- **Batch Size**: Limited to 1000 entries per batch request

## Troubleshooting

### Common Issues

1. **Model not loaded error**:
   - Ensure model files exist: `error_critical_predictor.keras` and `preprocessing_artifacts.joblib`
   - Run training first: `python modelpipeline.py`

2. **Memory errors**:
   - Reduce batch size in requests
   - Increase system memory
   - Use smaller window size

3. **File upload errors**:
   - Ensure CSV format with required columns
   - Check file size (max 50MB)
   - Verify encoding (use UTF-8 or Latin-1)

### Log Analysis
Check the following logs for debugging:
- `api.log`: API application logs
- `prediction_log.jsonl`: Request/response logs
- Console output: Real-time error messages

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details. 
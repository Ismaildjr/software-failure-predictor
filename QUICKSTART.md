# Quick Start Guide

Get your Log Error Prediction API running in minutes!

## 🚀 Quick Setup (3 steps)

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate Sample Data (Optional)
If you don't have log data files, generate sample data:
```bash
python generate_sample_data.py
```

### 3. Start the API
```bash
python start_api.py
```

The API will automatically:
- Check dependencies
- Train the model (if needed)
- Start the server at http://localhost:8000

## 📖 API Documentation

Once running, visit:
- **Interactive Docs**: http://localhost:8000/docs
- **Alternative Docs**: http://localhost:8000/redoc

## 🧪 Test the API

### Quick Test with cURL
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
```

### Run Full Test Suite
```bash
python test_api.py
```

## 📁 File Structure

```
├── app.py                 # Main FastAPI application
├── models.py              # Pydantic models
├── utils.py               # Utility functions
├── modelpipeline.py       # Your ML model
├── start_api.py           # Startup script
├── generate_sample_data.py # Sample data generator
├── test_api.py            # API tests
├── requirements.txt       # Dependencies
├── Dockerfile             # Docker configuration
├── docker-compose.yml     # Docker Compose
└── README.md              # Full documentation
```

## 🔧 Configuration

### Environment Variables
Create `.env` file:
```env
LOG_LEVEL=INFO
MODEL_PATH=error_critical_predictor.keras
ARTIFACTS_PATH=preprocessing_artifacts.joblib
```

### Docker Deployment
```bash
# Build and run with Docker
docker-compose up --build

# Or build manually
docker build -t log-prediction-api .
docker run -p 8000:8000 log-prediction-api

# If you encounter dependency issues, use the troubleshooting script:
chmod +x docker-troubleshoot.sh
./docker-troubleshoot.sh
```

## 📊 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | API info |
| `/health` | GET | Health check |
| `/model/info` | GET | Model information |
| `/model/load` | POST | Load model |
| `/predict` | POST | Single prediction |
| `/predict/batch` | POST | Batch prediction |
| `/predict/file` | POST | File upload prediction |
| `/train` | POST | Train model |

## 🐛 Troubleshooting

### Common Issues

1. **"Model not loaded" error**
   - Run: `python modelpipeline.py` to train the model
   - Or use: `POST /train` endpoint

2. **Missing dependencies**
   - Run: `pip install -r requirements.txt`

3. **Port already in use**
   - Change port in `start_api.py` or use different port

4. **Memory errors**
   - Reduce batch size in requests
   - Use smaller window size

### Logs
- API logs: `api.log`
- Prediction logs: `prediction_log.jsonl`

## 📞 Support

- Check the full [README.md](README.md) for detailed documentation
- Run `python test_api.py` to validate your setup
- Check logs for error details

## 🎯 Next Steps

1. **Customize the model**: Modify `modelpipeline.py`
2. **Add authentication**: Implement JWT tokens
3. **Scale up**: Use Redis for caching
4. **Monitor**: Add metrics and monitoring
5. **Deploy**: Use Docker or cloud platforms

---

**Happy predicting! 🎉** 
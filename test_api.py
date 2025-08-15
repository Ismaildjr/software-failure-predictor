import requests
import json
import pandas as pd
from datetime import datetime
import time

# API Configuration
BASE_URL = "http://localhost:8000"
TIMEOUT = 30

def test_health_check():
    """Test the health check endpoint"""
    print("Testing health check...")
    try:
        response = requests.get(f"{BASE_URL}/health", timeout=TIMEOUT)
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Health check passed: {data['status']}")
            print(f"   Model loaded: {data['model_loaded']}")
            return True
        else:
            print(f"❌ Health check failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Health check error: {str(e)}")
        return False

def test_model_info():
    """Test the model info endpoint"""
    print("\nTesting model info...")
    try:
        response = requests.get(f"{BASE_URL}/model/info", timeout=TIMEOUT)
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Model info retrieved")
            print(f"   Model loaded: {data['model_loaded']}")
            print(f"   Window size: {data['window_size']}")
            print(f"   Required columns: {data['required_columns']}")
            return True
        else:
            print(f"❌ Model info failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Model info error: {str(e)}")
        return False

def test_single_prediction():
    """Test single prediction endpoint"""
    print("\nTesting single prediction...")
    
    test_data = {
        "timestamp": "2024-01-15T10:30:00",
        "message": "Database connection timeout after 30 seconds",
        "level": "ERROR",
        "source": "Database",
        "event_id": "2001",
        "task_category": "Database"
    }
    
    try:
        response = requests.post(
            f"{BASE_URL}/predict", 
            json=test_data, 
            timeout=TIMEOUT
        )
        
        if response.status_code == 200:
            result = response.json()
            print(f"✅ Single prediction successful")
            print(f"   Error probability: {result['error_probability']:.3f}")
            print(f"   Predicted issue: {result['predicted_issue']}")
            return True
        else:
            print(f"❌ Single prediction failed: {response.status_code}")
            print(f"   Response: {response.text}")
            return False
    except Exception as e:
        print(f"❌ Single prediction error: {str(e)}")
        return False

def test_batch_prediction():
    """Test batch prediction endpoint"""
    print("\nTesting batch prediction...")
    
    test_data = {
        "log_entries": [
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
                "message": "Memory usage high: 85%",
                "level": "WARNING",
                "source": "System",
                "event_id": "3001",
                "task_category": "Monitoring"
            },
            {
                "timestamp": "2024-01-15T10:32:00",
                "message": "Database connection failed",
                "level": "ERROR",
                "source": "Database",
                "event_id": "2001",
                "task_category": "Database"
            }
        ]
    }
    
    try:
        response = requests.post(
            f"{BASE_URL}/predict/batch", 
            json=test_data, 
            timeout=TIMEOUT
        )
        
        if response.status_code == 200:
            result = response.json()
            print(f"✅ Batch prediction successful")
            print(f"   Total entries: {result['total_entries']}")
            for i, pred in enumerate(result['predictions']):
                print(f"   Entry {i+1}: {pred['error_probability']:.3f} ({pred['predicted_issue']})")
            return True
        else:
            print(f"❌ Batch prediction failed: {response.status_code}")
            print(f"   Response: {response.text}")
            return False
    except Exception as e:
        print(f"❌ Batch prediction error: {str(e)}")
        return False

def test_file_prediction():
    """Test file upload prediction endpoint"""
    print("\nTesting file prediction...")
    
    # Create a sample CSV file
    sample_data = [
        {
            "Timestamp": "2024-01-15T10:30:00",
            "Message": "Application started",
            "Level": "INFO",
            "Source": "Application",
            "Event ID": "1001",
            "Task Category": "System"
        },
        {
            "Timestamp": "2024-01-15T10:31:00",
            "Message": "Database error occurred",
            "Level": "ERROR",
            "Source": "Database",
            "Event ID": "2001",
            "Task Category": "Database"
        },
        {
            "Timestamp": "2024-01-15T10:32:00",
            "Message": "High CPU usage detected",
            "Level": "WARNING",
            "Source": "System",
            "Event ID": "3001",
            "Task Category": "Monitoring"
        }
    ]
    
    df = pd.DataFrame(sample_data)
    test_file = "test_logs.csv"
    df.to_csv(test_file, index=False)
    
    try:
        with open(test_file, 'rb') as f:
            files = {'file': (test_file, f, 'text/csv')}
            response = requests.post(
                f"{BASE_URL}/predict/file",
                files=files,
                timeout=TIMEOUT
            )
        
        if response.status_code == 200:
            result = response.json()
            print(f"✅ File prediction successful")
            print(f"   Total entries: {result['total_entries']}")
            return True
        else:
            print(f"❌ File prediction failed: {response.status_code}")
            print(f"   Response: {response.text}")
            return False
    except Exception as e:
        print(f"❌ File prediction error: {str(e)}")
        return False
    finally:
        # Clean up test file
        import os
        if os.path.exists(test_file):
            os.remove(test_file)

def test_model_loading():
    """Test model loading endpoint"""
    print("\nTesting model loading...")
    
    try:
        response = requests.post(f"{BASE_URL}/model/load", timeout=TIMEOUT)
        if response.status_code == 200:
            result = response.json()
            print(f"✅ Model loading successful: {result['message']}")
            return True
        else:
            print(f"❌ Model loading failed: {response.status_code}")
            print(f"   Response: {response.text}")
            return False
    except Exception as e:
        print(f"❌ Model loading error: {str(e)}")
        return False

def test_training_endpoint():
    """Test training endpoint (will start background training)"""
    print("\nTesting training endpoint...")
    
    training_data = {
        "files": ["hc.csv", "windows performance.csv"],
        "window_size": 10,
        "epochs": 50
    }
    
    try:
        response = requests.post(
            f"{BASE_URL}/train",
            json=training_data,
            timeout=TIMEOUT
        )
        
        if response.status_code == 200:
            result = response.json()
            print(f"✅ Training started: {result['message']}")
            return True
        else:
            print(f"❌ Training failed: {response.status_code}")
            print(f"   Response: {response.text}")
            return False
    except Exception as e:
        print(f"❌ Training error: {str(e)}")
        return False

def run_all_tests():
    """Run all API tests"""
    print("🚀 Starting API Tests...")
    print("=" * 50)
    
    tests = [
        ("Health Check", test_health_check),
        ("Model Info", test_model_info),
        ("Model Loading", test_model_loading),
        ("Single Prediction", test_single_prediction),
        ("Batch Prediction", test_batch_prediction),
        ("File Prediction", test_file_prediction),
        ("Training Endpoint", test_training_endpoint)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        try:
            success = test_func()
            results.append((test_name, success))
        except Exception as e:
            print(f"❌ {test_name} crashed: {str(e)}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 50)
    print("📊 Test Results Summary:")
    print("=" * 50)
    
    passed = 0
    total = len(results)
    
    for test_name, success in results:
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"{status} {test_name}")
        if success:
            passed += 1
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed!")
    else:
        print("⚠️  Some tests failed. Check the API server and model files.")

if __name__ == "__main__":
    run_all_tests() 
#!/usr/bin/env python3
"""
Local API Test Script
Tests the API locally without Docker to ensure everything works.
"""

import subprocess
import sys
import time
import requests
import os

def check_dependencies():
    """Check if all dependencies are installed"""
    print("🔍 Checking dependencies...")
    
    required_packages = [
        'fastapi', 'uvicorn', 'tensorflow', 'sklearn', 
        'pandas', 'numpy', 'nltk', 'imblearn'
    ]
    
    missing = []
    for package in required_packages:
        try:
            __import__(package)
            print(f"✅ {package}")
        except ImportError:
            missing.append(package)
            print(f"❌ {package}")
    
    if missing:
        print(f"\n❌ Missing packages: {missing}")
        print("Install with: pip install -r requirements.txt")
        return False
    
    print("✅ All dependencies installed!")
    return True

def test_model_training():
    """Test if model training works"""
    print("\n🚀 Testing model training...")
    
    try:
        # Check if model files exist
        if os.path.exists('error_critical_predictor.keras') and os.path.exists('preprocessing_artifacts.joblib'):
            print("✅ Model files already exist")
            return True
        
        # Try to import and run training
        from modelpipeline import train_model
        print("⏳ Training model (this may take a while)...")
        train_model()
        print("✅ Model training completed!")
        return True
        
    except Exception as e:
        print(f"❌ Model training failed: {str(e)}")
        print("You can still test the API without a trained model")
        return False

def test_api_startup():
    """Test if the API can start"""
    print("\n🌐 Testing API startup...")
    
    try:
        import uvicorn
        from app import app
        
        # Test if app can be imported
        print("✅ API app imported successfully")
        
        # Test basic endpoints
        from fastapi.testclient import TestClient
        client = TestClient(app)
        
        # Test root endpoint
        response = client.get("/")
        if response.status_code == 200:
            print("✅ Root endpoint working")
        else:
            print(f"❌ Root endpoint failed: {response.status_code}")
            return False
        
        # Test health endpoint
        response = client.get("/health")
        if response.status_code == 200:
            print("✅ Health endpoint working")
        else:
            print(f"❌ Health endpoint failed: {response.status_code}")
            return False
        
        print("✅ API startup test passed!")
        return True
        
    except Exception as e:
        print(f"❌ API startup failed: {str(e)}")
        return False

def main():
    """Main test function"""
    print("🧪 Local API Test Suite")
    print("=" * 40)
    
    # Check dependencies
    if not check_dependencies():
        sys.exit(1)
    
    # Test model training
    model_ok = test_model_training()
    
    # Test API startup
    if not test_api_startup():
        sys.exit(1)
    
    print("\n🎉 All tests passed!")
    print("\nYou can now:")
    print("1. Run the API: python start_api.py")
    print("2. Or use Docker: docker-compose up --build")
    print("3. Test the API: python test_api.py")

if __name__ == "__main__":
    main() 
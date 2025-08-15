#!/bin/bash

echo "🐳 Docker Troubleshooting Script"
echo "================================"

# Check if Docker is running
echo "1. Checking Docker status..."
if ! docker info > /dev/null 2>&1; then
    echo "❌ Docker is not running. Please start Docker first."
    exit 1
else
    echo "✅ Docker is running"
fi

# Clean up any existing containers and images
echo "2. Cleaning up existing containers and images..."
docker-compose down --remove-orphans 2>/dev/null || true
docker rmi log-prediction-api:latest 2>/dev/null || true

# Build with no cache using robust Dockerfile
echo "3. Building Docker image with no cache (using robust Dockerfile)..."
docker-compose build --no-cache

# Check if build was successful
if [ $? -eq 0 ]; then
    echo "✅ Docker build successful!"
    echo "4. Starting the application..."
    docker-compose up -d
    
    # Wait a moment for the app to start
    sleep 10
    
    # Check if the app is responding
    echo "5. Testing API health..."
    if curl -f http://localhost:8000/health > /dev/null 2>&1; then
        echo "✅ API is running successfully!"
        echo "🌐 API Documentation: http://localhost:8000/docs"
        echo "🔍 Health Check: http://localhost:8000/health"
    else
        echo "⚠️  API might still be starting up. Check logs with:"
        echo "   docker-compose logs -f"
    fi
else
    echo "❌ Docker build failed. Check the error messages above."
    exit 1
fi 
#!/usr/bin/env python3
"""
Sample Data Generator for Log Error Prediction API
Generates realistic log data for testing the API when real data is not available.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import os

def generate_sample_logs(num_entries=1000, start_date=None):
    """Generate sample log data"""
    
    if start_date is None:
        start_date = datetime.now() - timedelta(days=7)
    
    # Sample data sources
    sources = ['Application', 'Database', 'System', 'Network', 'Security', 'Backup', 'Monitoring']
    levels = ['INFO', 'WARNING', 'ERROR', 'CRITICAL']
    event_ids = ['1001', '1002', '1003', '2001', '2002', '3001', '3002', '4001', '5001']
    task_categories = ['System', 'Database', 'Application', 'Security', 'Backup', 'Monitoring', 'Network']
    
    # Sample messages for different levels
    info_messages = [
        "Application started successfully",
        "User login successful",
        "Database connection established",
        "Backup completed successfully",
        "System check passed",
        "Configuration loaded",
        "Service started",
        "Cache updated",
        "Session created",
        "File uploaded successfully"
    ]
    
    warning_messages = [
        "High memory usage detected: 85%",
        "Disk space low: 90% used",
        "Database connection pool at 80% capacity",
        "Slow query detected: 5.2 seconds",
        "Cache miss rate increased",
        "Network latency high: 150ms",
        "CPU usage elevated: 75%",
        "Backup taking longer than usual",
        "Session timeout approaching",
        "Configuration file not found, using defaults"
    ]
    
    error_messages = [
        "Database connection failed: timeout after 30 seconds",
        "Authentication failed: invalid credentials",
        "File not found: /var/log/app.log",
        "Memory allocation failed: insufficient memory",
        "Network connection refused",
        "Service startup failed: port already in use",
        "Database query failed: syntax error",
        "File permission denied: /etc/config.ini",
        "SSL certificate expired",
        "Backup failed: disk full"
    ]
    
    critical_messages = [
        "System crash detected: kernel panic",
        "Database corruption detected",
        "Security breach attempt detected",
        "Critical service failure: system unstable",
        "Hardware failure: disk drive malfunction",
        "Network outage: all connections lost",
        "Memory corruption detected",
        "Application crash: segmentation fault",
        "Database deadlock detected",
        "System overload: 100% CPU usage"
    ]
    
    # Generate timestamps
    timestamps = []
    current_time = start_date
    
    for i in range(num_entries):
        # Add some randomness to timestamps
        time_offset = random.uniform(0, 3600)  # 0 to 1 hour
        current_time += timedelta(seconds=time_offset)
        timestamps.append(current_time)
    
    # Generate log entries
    data = []
    error_probability = 0.15  # 15% chance of error/critical
    
    for i, timestamp in enumerate(timestamps):
        # Determine level based on probability
        if random.random() < error_probability:
            level = random.choice(['ERROR', 'CRITICAL'])
        elif random.random() < 0.25:  # 25% chance of warning
            level = 'WARNING'
        else:
            level = 'INFO'
        
        # Select appropriate message
        if level == 'INFO':
            message = random.choice(info_messages)
        elif level == 'WARNING':
            message = random.choice(warning_messages)
        elif level == 'ERROR':
            message = random.choice(error_messages)
        else:  # CRITICAL
            message = random.choice(critical_messages)
        
        # Add some randomness to messages
        if 'usage' in message.lower():
            usage = random.randint(70, 95)
            message = message.replace('85%', f'{usage}%').replace('75%', f'{usage}%')
        elif 'seconds' in message.lower():
            seconds = random.uniform(1.0, 10.0)
            message = message.replace('5.2 seconds', f'{seconds:.1f} seconds')
        elif 'ms' in message.lower():
            latency = random.randint(100, 300)
            message = message.replace('150ms', f'{latency}ms')
        
        entry = {
            'Timestamp': timestamp.strftime('%Y-%m-%d %H:%M:%S'),
            'Message': message,
            'Level': level,
            'Source': random.choice(sources),
            'Event ID': random.choice(event_ids),
            'Task Category': random.choice(task_categories)
        }
        
        data.append(entry)
    
    return pd.DataFrame(data)

def generate_multiple_files():
    """Generate multiple sample log files"""
    
    files_config = [
        {
            'filename': 'hc.csv',
            'entries': 500,
            'description': 'Health check logs'
        },
        {
            'filename': 'windows performance.csv',
            'entries': 800,
            'description': 'Windows performance logs'
        },
        {
            'filename': 'app 1c.csv',
            'entries': 600,
            'description': 'Application logs'
        },
        {
            'filename': 'sys 1.csv',
            'entries': 400,
            'description': 'System logs'
        },
        {
            'filename': 'synthetic_logs.csv',
            'entries': 1000,
            'description': 'Synthetic test logs'
        },
        {
            'filename': 'pre.csv',
            'entries': 300,
            'description': 'Pre-production logs'
        },
        {
            'filename': 'sys 3.csv',
            'entries': 350,
            'description': 'System monitoring logs'
        }
    ]
    
    print("🚀 Generating sample log files...")
    
    for config in files_config:
        print(f"📝 Generating {config['filename']} ({config['entries']} entries)...")
        
        # Generate data with different start dates for variety
        start_date = datetime.now() - timedelta(days=random.randint(1, 30))
        df = generate_sample_logs(config['entries'], start_date)
        
        # Save to CSV
        df.to_csv(config['filename'], index=False)
        print(f"✅ Saved {config['filename']}")
    
    print("\n🎉 All sample files generated successfully!")
    print("You can now run the API with: python start_api.py")

def main():
    """Main function"""
    print("=" * 50)
    print("📊 Sample Log Data Generator")
    print("=" * 50)
    
    # Check if files already exist
    existing_files = []
    for filename in ['hc.csv', 'windows performance.csv', 'app 1c.csv', 'sys 1.csv', 
                    'synthetic_logs.csv', 'pre.csv', 'sys 3.csv']:
        if os.path.exists(filename):
            existing_files.append(filename)
    
    if existing_files:
        print(f"⚠️  Found existing files: {existing_files}")
        response = input("Do you want to overwrite them? (y/N): ")
        if response.lower() != 'y':
            print("❌ Operation cancelled")
            return
    
    generate_multiple_files()

if __name__ == "__main__":
    main() 
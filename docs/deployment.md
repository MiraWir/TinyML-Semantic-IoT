# Deployment Guide

## Overview

This guide provides step-by-step instructions for deploying the TinyML Semantic Compression system in production environments.

## Prerequisites

### Hardware Requirements

#### Sensor Node (MCU)
- **Microcontroller**: ARM Cortex-M4 (STM32 Nucleo, Arduino Nano 33 BLE, ESP32)
- **Memory**: Minimum 256KB RAM, 1MB Flash
- **Clock Speed**: 64MHz or higher
- **Communication**: NB-IoT module support
- **Power**: 3.3V supply, low power mode support

#### Edge Server
- **Processor**: ARM Cortex-A53 (Raspberry Pi 4) or x86_64
- **Memory**: Minimum 2GB RAM, 16GB storage
- **Network**: Ethernet or WiFi connectivity
- **OS**: Linux (Ubuntu 20.04+ or Raspberry Pi OS)

### Software Requirements

#### Development Environment
- **Python**: 3.8+
- **TensorFlow**: 2.13+
- **Platform Tools**: Arduino IDE or PlatformIO
- **Version Control**: Git

#### Runtime Dependencies
- **TensorFlow Lite**: For MCU inference
- **CoAP Library**: For IoT communication
- **Python Packages**: Listed in requirements.txt

## Installation Steps

### 1. Environment Setup

```bash
# Clone repository
git clone <repository-url>
cd TinyML

# Create Python virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

### 2. Model Training

```bash
# Generate training data
python src/train/data_generator.py

# Train autoencoder
python src/train/train_mlp_ae.py

# Quantize model for deployment
python src/train/quantize_model.py
```

### 3. MCU Deployment

#### 3.1 Arduino IDE Setup

1. Install Arduino IDE 2.0+
2. Install TensorFlow Lite for Microcontrollers library
3. Create new sketch for your target board
4. Copy source files from `src/device/`

#### 3.2 PlatformIO Setup

```bash
# Install PlatformIO
pip install platformio

# Initialize project
pio project init --board stm32 nucleo_f429zi

# Copy source files
cp src/device/* src/
cp models/mlp_dynamic_quantized.* src/

# Build and upload
pio run --target upload
```

#### 3.3 Hardware Configuration

```cpp
// Configure for your specific hardware
#define SENSOR_PIN A0        // Analog sensor pin
#define NB_IOT_SERIAL Serial1  // NB-IoT module serial
#define LED_PIN 13           // Status LED

// Network configuration
#define SERVER_IP "192.168.1.100"
#define SERVER_PORT 5683
#define DEVICE_ID "SENSOR001"
```

### 4. Edge Server Deployment

#### 4.1 Server Setup

```bash
# Create deployment directory
mkdir -p /opt/tinyml-edge
cd /opt/tinyml-edge

# Copy application files
cp src/edge/edge_decoder.py .
cp models/mlp_decoder.keras .
cp models/mlp_preprocessor.pkl .

# Install system dependencies
sudo apt update
sudo apt install python3-pip python3-venv
pip install -r requirements.txt
```

#### 4.2 Service Configuration

Create systemd service file:

```ini
# /etc/systemd/system/tinyml-edge.service
[Unit]
Description=TinyML Edge Decoder
After=network.target

[Service]
Type=simple
User=tinyml
WorkingDirectory=/opt/tinyml-edge
ExecStart=/opt/tinyml-edge/venv/bin/python edge_decoder.py
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
```

Enable and start service:

```bash
sudo systemctl enable tinyml-edge
sudo systemctl start tinyml-edge
```

### 5. Network Configuration

#### 5.1 NB-IoT Setup

```bash
# Configure APN settings
AT+CGDCONT=1,"IP","operator.apn"

# Attach to network
AT+CGATT=1

# Create UDP socket for CoAP
AT+NSOCR="DGRAM",17,5683
```

#### 5.2 Firewall Configuration

```bash
# Open CoAP port on edge server
sudo ufw allow 5683/udp

# Or using iptables
sudo iptables -A INPUT -p udp --dport 5683 -j ACCEPT
```

## Configuration Files

### MCU Configuration

#### config.h
```cpp
#ifndef CONFIG_H
#define CONFIG_H

// Network settings
#define SERVER_IP "192.168.1.100"
#define SERVER_PORT 5683
#define DEVICE_ID "DEVICE001"

// Sensor settings
#define WINDOW_SIZE 50
#define SAMPLE_RATE_MS 5000
#define SENSOR_PIN A0

// Performance settings
#define INFERENCE_TIMEOUT_MS 100
#define MAX_RETRY_COUNT 3
#define HEARTBEAT_INTERVAL_MS 30000

#endif
```

### Edge Server Configuration

#### config.json
```json
{
  "server": {
    "host": "0.0.0.0",
    "port": 5683,
    "max_connections": 100
  },
  "model": {
    "decoder_path": "models/mlp_decoder.keras",
    "preprocessor_path": "models/mlp_preprocessor.pkl",
    "tensor_arena_size": 16384
  },
  "logging": {
    "level": "INFO",
    "file": "logs/edge_decoder.log",
    "max_size_mb": 100
  },
  "data": {
    "output_dir": "data/edge_output",
    "export_format": "json",
    "retention_days": 30
  }
}
```

## Testing and Validation

### 1. Unit Testing

```bash
# Run comprehensive test suite
python tests/test_framework.py

# Check model files
python -c "
import os
required_files = [
    'models/mlp_autoencoder.keras',
    'models/mlp_encoder.keras', 
    'models/mlp_decoder.keras',
    'models/mlp_preprocessor.pkl'
]
for file in required_files:
    assert os.path.exists(file), f'Missing: {file}'
print('✓ All required files present')
"
```

### 2. Integration Testing

```bash
# Test MCU encoder
python -c "
import numpy as np
from src.train.train_mlp_ae import MLPAutoencoder

# Load model
model = MLPAutoencoder()
model.load_model('models')

# Test inference
test_data = np.random.randn(1, 50)
latent = model.get_latent_representation(test_data)
print(f'✓ Latent shape: {latent.shape}')
print(f'✓ Compression ratio: {50*4/8*4:.2f}x')
"
```

### 3. End-to-End Testing

```bash
# Start edge server
python src/edge/edge_decoder.py &

# Send test data
echo "TEST001,1640995200000,0.1,0.2,0.3,0.4,0.5,0.6,0.7" | nc -u localhost 5683

# Check logs
tail -f logs/edge_decoder.log
```

## Monitoring and Maintenance

### 1. Performance Monitoring

#### MCU Metrics
```cpp
// Monitor memory usage
extern "C" char* sbrk(int incr);
int freeMemory() {
    char top;
    return &top - reinterpret_cast<char*>(sbrk(0));
}

// Monitor inference time
unsigned long start_time = micros();
run_inference();
unsigned long inference_time = micros() - start_time;
Serial.print("Inference time: ");
Serial.print(inference_time);
Serial.println(" microseconds");
```

#### Edge Server Metrics
```python
# Monitor system resources
import psutil
import time

def monitor_resources():
    cpu_percent = psutil.cpu_percent()
    memory_mb = psutil.virtual_memory().used / 1024 / 1024
    disk_percent = psutil.disk_usage('/').percent
    
    print(f"CPU: {cpu_percent}%, Memory: {memory_mb}MB, Disk: {disk_percent}%")
```

### 2. Log Analysis

#### MCU Logs
```bash
# Monitor serial output
minicom -D /dev/ttyUSB0 -b 115200

# Or using Arduino Serial Monitor
# Tools -> Serial Monitor
```

#### Edge Server Logs
```bash
# Real-time log monitoring
tail -f logs/edge_decoder.log | grep ERROR

# Performance analysis
grep "Inference time" logs/edge_decoder.log | awk '{print $NF}' | sort -n
```

### 3. Alerting Setup

#### Email Alerts
```python
# Email notification script
import smtplib
from email.mime.text import MIMEText

def send_alert(subject, message):
    msg = MIMEText(message)
    msg['Subject'] = subject
    msg['From'] = 'alerts@tinyml.com'
    msg['To'] = 'admin@tinyml.com'
    
    server = smtplib.SMTP('smtp.gmail.com', 587)
    server.starttls()
    server.login('user', 'password')
    server.send_message(msg)
    server.quit()
```

## Troubleshooting

### Common Issues

#### 1. Model Loading Errors
```
Problem: "Failed to load model"
Solution: 
- Check model file paths
- Verify model compatibility
- Check TensorFlow version
- Ensure sufficient memory
```

#### 2. NB-IoT Connection Issues
```
Problem: "No network attachment"
Solution:
- Check SIM card insertion
- Verify APN settings
- Check signal strength
- Restart NB-IoT module
```

#### 3. High Reconstruction Error
```
Problem: "MSE > 0.01"
Solution:
- Retrain with more data
- Check data preprocessing
- Verify model quantization
- Adjust latent dimension
```

#### 4. Memory Issues
```
Problem: "Out of memory"
Solution:
- Reduce tensor arena size
- Optimize model architecture
- Use memory pooling
- Enable compiler optimizations
```

### Debug Tools

#### MCU Debugging
```cpp
// Debug print statements
#define DEBUG 1
#if DEBUG
    Serial.print("DEBUG: ");
    Serial.println(variable);
#endif

// Performance profiling
#define PROFILE 1
#if PROFILE
    unsigned long start = micros();
    // function call
    unsigned long end = micros();
    Serial.print("Time: ");
    Serial.println(end - start);
#endif
```

#### Edge Server Debugging
```python
# Enable debug logging
import logging
logging.basicConfig(level=logging.DEBUG)

# Profile inference
import cProfile
cProfile.run('edge_decoder.main()')
```

## Scaling Considerations

### Multi-Device Deployment
- Use unique device IDs
- Implement device registration
- Load balance across edge servers
- Monitor aggregate bandwidth

### Security Hardening
- Enable device authentication
- Implement message encryption
- Use secure boot on MCU
- Regular security updates

### Performance Optimization
- Batch multiple sensor readings
- Optimize inference scheduling
- Use hardware acceleration
- Implement adaptive compression

## Backup and Recovery

### Data Backup
```bash
# Backup edge server data
rsync -av /opt/tinyml-edge/data/ backup@backup-server:/tinyml/

# Automated backup script
#!/bin/bash
DATE=$(date +%Y%m%d)
tar -czf /backup/tinyml-edge-$DATE.tar.gz /opt/tinyml-edge/data/
find /backup/ -name "tinyml-edge-*.tar.gz" -mtime +7 -delete
```

### Disaster Recovery
```bash
# Recovery procedures
1. Restore from backup
2. Re-flash MCU firmware
3. Reconfigure network settings
4. Verify system functionality
5. Update monitoring alerts
```

## Maintenance Schedule

### Daily Tasks
- Check system logs for errors
- Monitor device connectivity
- Verify data quality metrics
- Check available disk space

### Weekly Tasks
- Update device firmware
- Rotate log files
- Backup configuration changes
- Performance analysis

### Monthly Tasks
- Security updates
- Model retraining if needed
- Capacity planning
- Documentation updates

## Support

### Documentation Resources
- Architecture Guide: `docs/architecture.md`
- API Reference: `docs/api.md`
- Troubleshooting: `docs/troubleshooting.md`

### Community Support
- GitHub Issues: Report bugs and feature requests
- Forums: Technical discussions
- Wiki: Community knowledge base

### Professional Support
- Email: support@tinyml.com
- SLA Options: Available for enterprise deployments
- Training: On-site and remote options

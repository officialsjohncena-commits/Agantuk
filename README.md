# AI-Based Intruder Detector

Real-time video surveillance system using YOLOv8 for person detection, LSTM/Transformer/TCN for activity classification, and multi-channel alerting.

## Features

- **Person Detection**: YOLOv8 (nano/small/medium/large/XL) via Ultralytics
- **Object Tracking**: ByteTrack (IOU-based) for consistent track IDs across frames
- **Activity Classification**: LSTM / Transformer / TCN models (4 classes: normal, loitering, tailgating, vandalism)
- **Multi-Channel Alerts**: Log, Email (SMTP), SMS (Twilio), Webhook with cooldown prevention
- **Real-Time Processing**: Webcam, video file, or RTSP stream support
- **Recording**: Automatic video recording on alert trigger
- **Configurable**: YAML-based configuration with environment variable overrides

## Architecture

```
Video Source → YOLOv8 Detection → ByteTrack Tracking → Activity Classifier → Alert System
                                                              ↓
                                                        Video Recording
```

## Requirements

- Python 3.10+
- CUDA-capable GPU (optional, for faster inference)

## Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd ai-intruder-detector

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Configuration

Edit `configs/config.yaml` to customize:

```yaml
detection:
  model: "yolov8n.pt"          # YOLO model size
  confidence_threshold: 0.5    # Detection confidence
  device: "auto"               # auto, cpu, cuda, mps

activity_classifier:
  model_type: "lstm"           # lstm, transformer, tcn
  sequence_length: 30          # Frames per sequence
  threshold_suspicious: 0.7    # Suspicious activity threshold

video:
  input_source: 0              # 0=webcam, path=video file, rtsp://=IP camera
  fps_target: 15

alerts:
  enabled: true
  cooldown: 30                 # Seconds between same alerts
  channels:
    log:
      type: "log"
      enabled: true
    # email:
    #   type: "email"
    #   enabled: true
    #   smtp_server: "smtp.gmail.com"
    #   smtp_port: 587
    #   username: "${EMAIL_USERNAME}"
    #   password: "${EMAIL_PASSWORD}"
    #   recipients: ["admin@example.com"]
```

Environment variables (for secrets):
```bash
export EMAIL_USERNAME="your@email.com"
export EMAIL_PASSWORD="your-app-password"
export WEBHOOK_URL="https://your-webhook-endpoint"
```

## Running

### Webcam (default)
```bash
python -m src.pipeline.video_processor
```

### Video File
```bash
python -m src.pipeline.video_processor --source path/to/video.mp4
```

### RTSP Stream
```bash
python -m src.pipeline.video_processor --source rtsp://user:pass@ip:port/stream
```

### Custom Config
```bash
python -m src.pipeline.video_processor --config configs/custom_config.yaml
```

### Controls
- `q` - Quit
- Window shows: FPS, person count, alerts, status

## Testing

Run integration test:
```bash
python test_pipeline.py
```

## Project Structure

```
ai-intruder-detector/
├── configs/
│   └── config.yaml              # Main configuration
├── src/
│   ├── __init__.py
│   ├── utils/
│   │   ├── __init__.py
│   │   └── config.py            # Config manager with env override
│   ├── detection/
│   │   ├── __init__.py
│   │   └── detector.py          # YOLOv8 person detector
│   ├── models/
│   │   ├── __init__.py
│   │   └── activity_classifier.py  # LSTM/Transformer/TCN models
│   ├── tracking/
│   │   ├── __init__.py
│   │   └── tracker.py           # ByteTrack & SimpleTracker
│   ├── alerts/
│   │   ├── __init__.py
│   │   └── alert_system.py      # Multi-channel alert system
│   └── pipeline/
│       └── video_processor.py   # Main processing pipeline
├── test_pipeline.py             # Integration test
├── requirements.txt
└── README.md
```

## Technologies Used

| Component | Library/Framework |
|-----------|-------------------|
| Object Detection | Ultralytics YOLOv8 |
| Deep Learning | PyTorch |
| Computer Vision | OpenCV |
| Tracking | ByteTrack (IOU-based) |
| Activity Classification | Custom LSTM/Transformer/TCN (PyTorch) |
| Configuration | PyYAML |
| Logging | Loguru |
| Email | smtplib (stdlib) |
| SMS | Twilio |
| Webhooks | Requests |

## Model Details

### Activity Classifier
- **Input**: Sequence of frame features (area, aspect ratio, position, etc.)
- **Architecture Options**:
  - **LSTM**: 2-layer bidirectional, 256 hidden units
  - **Transformer**: 4-layer encoder, 8 attention heads
  - **TCN**: 4 residual blocks, dilated convolutions
- **Classes**: normal, loitering, tailgating, vandalism
- **Training**: Requires labeled sequence data (not included)

### Person Detector
- **Model**: YOLOv8n (nano, 6.2MB) by default
- **Classes**: COCO class 0 (person)
- **Tracking**: Built-in YOLO tracking + custom ByteTrack

## Extending

### Add Custom Activity Class
1. Update `num_classes` in `config.yaml`
2. Retrain `activity_classifier.py` with new labels
3. Update `_analyze_detection_suspicion()` in `video_processor.py`

### Add Alert Channel
1. Add channel config to `config.yaml`
2. Implement `_init_*_channel()` and `_send_*()` in `alert_system.py`
3. Register in `initialize_channels()`

## License

MIT License - see LICENSE file for details.

## Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open Pull Request

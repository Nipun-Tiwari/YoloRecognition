# YOLO Object Detection Web Application

This is a web application that performs real-time object detection using YOLO (You Only Look Once). It supports both COCO dataset model and custom trained models, and can work with either a laptop camera or uploaded videos.

## Features

- Real-time object detection using laptop camera
- Video file upload and processing
- Support for COCO dataset model (pre-installed)
- Support for custom trained YOLO models
- Modern and responsive web interface

## Requirements

- Python 3.7+
- Flask
- OpenCV
- PyTorch
- Ultralytics YOLO
- Other dependencies listed in requirements.txt

## Installation

1. Clone this repository:
```bash
git clone <repository-url>
cd <repository-directory>
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install the required packages:
```bash
pip install -r requirements.txt
```

## Usage

1. Start the Flask application:
```bash
python app.py
```

2. Open your web browser and navigate to:
```
http://localhost:5000
```

3. Using the application:
   - To use the laptop camera:
     - Click "Start Camera" to begin real-time detection
     - Click "Stop Camera" to stop
   
   - To use a video file:
     - Click "Choose File" under Video Upload
     - Select a video file (supported formats: .mp4, .avi, .mov)
     - Click "Upload Video"

   - To use a custom model:
     - Select "Custom Model" under Model Selection
     - Upload your trained YOLO model (.pt file)
     - The model will be automatically loaded and used for detection

## Notes

- The COCO dataset model is pre-installed and will be downloaded automatically on first run
- Custom models should be trained using YOLO format
- Maximum video file size is limited to 16MB
- For best performance, use a GPU-enabled system

## License

This project is licensed under the MIT License - see the LICENSE file for details. 
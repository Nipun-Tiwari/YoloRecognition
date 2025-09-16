from flask import Flask, render_template, Response, request, jsonify
import cv2
import numpy as np
from ultralytics import YOLO
import os
from werkzeug.utils import secure_filename
import time
import logging

# Configure logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Create uploads folder if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Initialize YOLO models
try:
    logger.info("Loading COCO model...")
    coco_model = YOLO('yolov8n.pt')  # COCO dataset model
    logger.info("COCO model loaded successfully")
except Exception as e:
    logger.error(f"Error loading COCO model: {str(e)}")
    coco_model = None

custom_model = None  # Will be loaded when custom model is uploaded

# Global variables for video processing
camera = None
video_path = None
is_processing = False
video_cap = None  # Add this for video file handling

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in {'mp4', 'avi', 'mov'}

def process_frame(frame, model_type='coco'):
    try:
        if model_type == 'coco':
            if coco_model is None:
                logger.error("COCO model not loaded")
                return frame
            results = coco_model(frame, conf=0.5)  # Set confidence threshold to 50%
        else:
            if custom_model is None:
                logger.error("Custom model not loaded")
                return frame
            results = custom_model(frame, conf=0.5)  # Set confidence threshold to 50%
        
        # Draw bounding boxes and labels
        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0]
                conf = box.conf[0]
                cls = box.cls[0]
                
                # Draw rectangle
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                
                # Add label
                label = f"{result.names[int(cls)]} {conf:.2f}"
                cv2.putText(frame, label, (int(x1), int(y1) - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        return frame
    except Exception as e:
        logger.error(f"Error processing frame: {str(e)}")
        return frame

def generate_frames():
    global camera, video_path, is_processing, video_cap
    
    while is_processing:
        try:
            if camera is not None:
                success, frame = camera.read()
                if not success:
                    logger.error("Failed to read from camera")
                    break
            elif video_cap is not None:
                success, frame = video_cap.read()
                if not success:
                    # Reset video to beginning
                    video_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
            else:
                logger.error("No video source available")
                break

            # Process frame
            frame = process_frame(frame)
            
            # Convert to jpg
            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
        except Exception as e:
            logger.error(f"Error in generate_frames: {str(e)}")
            break

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/start_camera')
def start_camera():
    global camera, is_processing, video_cap, video_path
    try:
        logger.info("Attempting to start camera...")
        # Stop any existing video playback
        if video_cap is not None:
            video_cap.release()
            video_cap = None
        video_path = None
        
        camera = cv2.VideoCapture(0)
        if not camera.isOpened():
            logger.error("Failed to open camera")
            return jsonify({'status': 'error', 'message': 'Failed to open camera'}), 500
        is_processing = True
        logger.info("Camera started successfully")
        return jsonify({'status': 'success'})
    except Exception as e:
        logger.error(f"Error starting camera: {str(e)}")
        return jsonify({'status': 'error', 'message': str(e)}), 500

@app.route('/stop_camera')
def stop_camera():
    global camera, is_processing, video_cap
    try:
        logger.info("Stopping camera...")
        if camera is not None:
            camera.release()
            camera = None
        if video_cap is not None:
            video_cap.release()
            video_cap = None
        is_processing = False
        logger.info("Camera stopped successfully")
        return jsonify({'status': 'success'})
    except Exception as e:
        logger.error(f"Error stopping camera: {str(e)}")
        return jsonify({'status': 'error', 'message': str(e)}), 500

@app.route('/upload_video', methods=['POST'])
def upload_video():
    global video_path, is_processing, camera, video_cap
    
    try:
        if 'video' not in request.files:
            logger.error("No video file in request")
            return jsonify({'error': 'No video file provided'}), 400
        
        file = request.files['video']
        if file.filename == '':
            logger.error("No selected file")
            return jsonify({'error': 'No selected file'}), 400
        
        if file and allowed_file(file.filename):
            # Stop camera if it's running
            if camera is not None:
                camera.release()
                camera = None
            
            # Stop any existing video playback
            if video_cap is not None:
                video_cap.release()
                video_cap = None
            
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            video_path = filepath
            
            # Open the video file
            video_cap = cv2.VideoCapture(filepath)
            if not video_cap.isOpened():
                logger.error("Failed to open video file")
                return jsonify({'error': 'Failed to open video file'}), 500
            
            is_processing = True
            logger.info(f"Video uploaded successfully: {filename}")
            return jsonify({'status': 'success'})
        
        logger.error("Invalid file type")
        return jsonify({'error': 'Invalid file type'}), 400
    except Exception as e:
        logger.error(f"Error uploading video: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/upload_model', methods=['POST'])
def upload_model():
    global custom_model
    
    try:
        if 'model' not in request.files:
            logger.error("No model file in request")
            return jsonify({'error': 'No model file provided'}), 400
        
        file = request.files['model']
        if file.filename == '':
            logger.error("No selected file")
            return jsonify({'error': 'No selected file'}), 400
        
        if file and file.filename.endswith('.pt'):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            custom_model = YOLO(filepath)
            logger.info(f"Custom model uploaded successfully: {filename}")
            return jsonify({'status': 'success'})
        
        logger.error("Invalid model file")
        return jsonify({'error': 'Invalid model file'}), 400
    except Exception as e:
        logger.error(f"Error uploading model: {str(e)}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True) 
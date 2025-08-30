from flask import Flask, render_template, request, jsonify, session, redirect, url_for
from flask_socketio import SocketIO, emit
import os
import json
import base64
import cv2
import numpy as np
from datetime import datetime
import threading
import queue
import time

# Import our sign language modules
import sys
sys.path.append('..')
from data_preprocessing import SignLanguageDataPreprocessor
from real_time_recognition import RealTimeSignLanguageRecognition
from model import SignLanguageModel

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here'
socketio = SocketIO(app, cors_allowed_origins="*")

# Global variables for real-time processing
recognition_queue = queue.Queue()
avatar_queue = queue.Queue()
current_recognition = None
current_avatar = None

class SignLanguageWebInterface:
    def __init__(self):
        self.recognizer = None
        self.model = None
        self.encoder = None
        self.is_processing = False
        
    def initialize_models(self):
        """Initialize the sign language recognition models"""
        try:
            # Load the trained model and encoder
            self.recognizer = RealTimeSignLanguageRecognition()
            self.model, self.encoder = self.recognizer.load_model_and_encoder()
            return True
        except Exception as e:
            print(f"Error initializing models: {e}")
            return False
    
    def process_sign_to_text(self, image_data):
        """Process sign language image to text"""
        try:
            # Decode base64 image
            image_bytes = base64.b64decode(image_data.split(',')[1])
            nparr = np.frombuffer(image_bytes, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            # Process frame for sign recognition
            processed_frame = self.recognizer.preprocess_frame(frame)
            if processed_frame is not None:
                # Get hand landmarks
                results = self.recognizer.hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if results.multi_hand_landmarks:
                    landmarks = results.multi_hand_landmarks[0]
                    # Predict sign
                    prediction, confidence = self.recognizer.predict_sign(processed_frame, landmarks)
                    return prediction, confidence
            
            return "No sign detected", 0.0
        except Exception as e:
            print(f"Error processing sign: {e}")
            return "Error processing sign", 0.0

# Initialize the web interface
web_interface = SignLanguageWebInterface()

@app.route('/')
def index():
    """Main landing page"""
    return render_template('index.html')

@app.route('/sign-to-text')
def sign_to_text():
    """Sign to text interface"""
    return render_template('sign_to_text.html')

@app.route('/text-to-sign')
def text_to_sign():
    """Text to sign interface"""
    return render_template('text_to_sign.html')

@app.route('/conversation')
def conversation():
    """Two-way conversation interface"""
    return render_template('conversation.html')

@app.route('/about')
def about():
    """About page"""
    return render_template('about.html')

@app.route('/api/initialize-models', methods=['POST'])
def initialize_models():
    """Initialize the sign language recognition models"""
    try:
        success = web_interface.initialize_models()
        return jsonify({'success': success, 'message': 'Models initialized successfully' if success else 'Failed to initialize models'})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})

@app.route('/api/process-sign', methods=['POST'])
def process_sign():
    """Process sign language image to text"""
    try:
        data = request.get_json()
        image_data = data.get('image')
        
        if not image_data:
            return jsonify({'success': False, 'message': 'No image data provided'})
        
        prediction, confidence = web_interface.process_sign_to_text(image_data)
        
        return jsonify({
            'success': True,
            'prediction': prediction,
            'confidence': confidence,
            'timestamp': datetime.now().isoformat()
        })
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})

@app.route('/api/text-to-sign', methods=['POST'])
def text_to_sign_api():
    """Convert text to sign language animation"""
    try:
        data = request.get_json()
        text = data.get('text', '')
        
        if not text:
            return jsonify({'success': False, 'message': 'No text provided'})
        
        # This would integrate with a 3D avatar system
        # For now, we'll return a placeholder response
        avatar_data = {
            'text': text,
            'signs': text.split(),  # Simple word splitting
            'animation_sequence': generate_animation_sequence(text),
            'duration': len(text.split()) * 2  # 2 seconds per word
        }
        
        return jsonify({
            'success': True,
            'avatar_data': avatar_data,
            'timestamp': datetime.now().isoformat()
        })
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})

def generate_animation_sequence(text):
    """Generate animation sequence for text-to-sign conversion"""
    # This is a placeholder - in a real implementation, this would
    # generate actual sign language animations
    words = text.lower().split()
    sequence = []
    
    for word in words:
        sequence.append({
            'word': word,
            'sign_gesture': f'sign_{word}',
            'duration': 2.0,
            'hand_positions': generate_hand_positions(word)
        })
    
    return sequence

def generate_hand_positions(word):
    """Generate hand positions for a word (placeholder)"""
    # This would be replaced with actual sign language hand positions
    return [
        {'x': 0, 'y': 0, 'z': 0, 'hand': 'right'},
        {'x': 50, 'y': 50, 'z': 0, 'hand': 'right'},
        {'x': 100, 'y': 100, 'z': 0, 'hand': 'right'}
    ]

@socketio.on('connect')
def handle_connect():
    """Handle WebSocket connection"""
    print('Client connected')
    emit('status', {'message': 'Connected to sign language server'})

@socketio.on('disconnect')
def handle_disconnect():
    """Handle WebSocket disconnection"""
    print('Client disconnected')

@socketio.on('start_recognition')
def handle_start_recognition():
    """Start real-time sign recognition"""
    global current_recognition
    if current_recognition is None:
        current_recognition = threading.Thread(target=recognition_worker)
        current_recognition.daemon = True
        current_recognition.start()
    emit('recognition_status', {'status': 'started'})

@socketio.on('stop_recognition')
def handle_stop_recognition():
    """Stop real-time sign recognition"""
    global current_recognition
    current_recognition = None
    emit('recognition_status', {'status': 'stopped'})

@socketio.on('process_frame')
def handle_process_frame(data):
    """Process a single frame for sign recognition"""
    try:
        image_data = data.get('image')
        if image_data and web_interface.model is not None:
            prediction, confidence = web_interface.process_sign_to_text(image_data)
            emit('recognition_result', {
                'prediction': prediction,
                'confidence': confidence,
                'timestamp': datetime.now().isoformat()
            })
    except Exception as e:
        emit('error', {'message': str(e)})

def recognition_worker():
    """Background worker for continuous recognition"""
    while current_recognition is not None:
        try:
            # Process recognition queue
            if not recognition_queue.empty():
                frame_data = recognition_queue.get()
                # Process frame and emit results
                pass
            time.sleep(0.1)
        except Exception as e:
            print(f"Recognition worker error: {e}")

if __name__ == '__main__':
    # Create necessary directories
    os.makedirs('static/uploads', exist_ok=True)
    os.makedirs('static/avatars', exist_ok=True)
    
    # Run the Flask app
    socketio.run(app, debug=True, host='0.0.0.0', port=5000)

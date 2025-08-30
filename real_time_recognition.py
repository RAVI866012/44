import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
from collections import deque
import time
import threading
from data_preprocessing import SignLanguageDataPreprocessor
from model import SignLanguageModel
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import tkinter as tk
from tkinter import ttk
import queue

class RealTimeSignLanguageRecognition:
    def __init__(self, model_path='sign_language_model.h5', label_encoder_path='label_encoder.pkl'):
        """
        Initialize the real-time sign language recognition system.
        
        Args:
            model_path: Path to the trained model
            label_encoder_path: Path to the label encoder
        """
        self.model_path = model_path
        self.label_encoder_path = label_encoder_path
        
        # Initialize MediaPipe
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        # Initialize hands detection
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        
        # Load model and label encoder
        self.model = None
        self.label_encoder = None
        self.load_model_and_encoder()
        
        # Recognition parameters
        self.sequence_length = 10  # Number of frames to consider for sequence
        self.confidence_threshold = 0.7
        self.slow_motion_threshold = 0.3  # Threshold for slow motion detection
        
        # Frame buffers
        self.frame_buffer = deque(maxlen=self.sequence_length)
        self.landmark_buffer = deque(maxlen=self.sequence_length)
        self.prediction_buffer = deque(maxlen=5)  # Smooth predictions
        
        # Recognition state
        self.current_prediction = None
        self.prediction_confidence = 0.0
        self.is_slow_motion = False
        self.last_prediction_time = 0
        self.prediction_cooldown = 1.0  # Seconds between predictions
        
        # Performance tracking
        self.fps_counter = 0
        self.fps = 0
        self.last_fps_time = time.time()
        
        # GUI elements
        self.root = None
        self.prediction_label = None
        self.confidence_label = None
        self.fps_label = None
        
    def load_model_and_encoder(self):
        """
        Load the trained model and label encoder.
        """
        try:
            # Load model
            self.model = tf.keras.models.load_model(self.model_path)
            print(f"Model loaded from {self.model_path}")
            
            # Load label encoder
            import pickle
            with open(self.label_encoder_path, 'rb') as f:
                self.label_encoder = pickle.load(f)
            print(f"Label encoder loaded from {self.label_encoder_path}")
            
        except Exception as e:
            print(f"Error loading model or encoder: {e}")
            print("Please ensure the model and encoder files exist.")
    
    def preprocess_frame(self, frame):
        """
        Preprocess a frame for recognition.
        
        Args:
            frame: Input frame (BGR format)
            
        Returns:
            tuple: (processed_frame, hand_roi, landmarks)
        """
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process with MediaPipe
        results = self.hands.process(rgb_frame)
        
        hand_roi = None
        landmarks = []
        
        if results.multi_hand_landmarks:
            # Get the first detected hand
            hand_landmarks = results.multi_hand_landmarks[0]
            
            # Extract landmarks
            for landmark in hand_landmarks.landmark:
                landmarks.extend([landmark.x, landmark.y, landmark.z])
            
            # Calculate hand bounding box
            h, w, _ = frame.shape
            x_coords = [int(landmark.x * w) for landmark in hand_landmarks.landmark]
            y_coords = [int(landmark.y * h) for landmark in hand_landmarks.landmark]
            
            xmin, xmax = max(0, min(x_coords) - 20), min(w, max(x_coords) + 20)
            ymin, ymax = max(0, min(y_coords) - 20), min(h, max(y_coords) + 20)
            
            # Extract hand ROI
            hand_roi = frame[ymin:ymax, xmin:xmax]
            
            # Resize ROI to model input size
            if hand_roi.size > 0:
                hand_roi = cv2.resize(hand_roi, (224, 224))
                hand_roi = hand_roi.astype(np.float32) / 255.0
        
        return frame, hand_roi, landmarks
    
    def detect_slow_motion(self, landmarks):
        """
        Detect if the hand movement is slow (for better recognition).
        
        Args:
            landmarks: Current hand landmarks
            
        Returns:
            bool: True if slow motion detected
        """
        if len(self.landmark_buffer) < 2:
            return False
        
        # Calculate movement speed between current and previous frame
        prev_landmarks = self.landmark_buffer[-1]
        
        if len(landmarks) == len(prev_landmarks):
            # Calculate average movement
            movement = np.mean(np.abs(np.array(landmarks) - np.array(prev_landmarks)))
            return movement < self.slow_motion_threshold
        
        return False
    
    def predict_sign(self, hand_roi, landmarks):
        """
        Predict the sign language gesture.
        
        Args:
            hand_roi: Hand region of interest
            landmarks: Hand landmarks
            
        Returns:
            tuple: (predicted_class, confidence)
        """
        if hand_roi is None or self.model is None:
            return None, 0.0
        
        try:
            # Prepare input for model
            input_image = np.expand_dims(hand_roi, axis=0)
            
            # Predict
            prediction = self.model.predict(input_image, verbose=0)
            predicted_class = np.argmax(prediction[0])
            confidence = np.max(prediction[0])
            
            # Decode class name
            if self.label_encoder is not None:
                class_name = self.label_encoder.inverse_transform([predicted_class])[0]
            else:
                class_name = f"Class_{predicted_class}"
            
            return class_name, confidence
            
        except Exception as e:
            print(f"Error in prediction: {e}")
            return None, 0.0
    
    def smooth_predictions(self, prediction, confidence):
        """
        Smooth predictions over time to reduce jitter.
        
        Args:
            prediction: Current prediction
            confidence: Current confidence
            
        Returns:
            tuple: (smoothed_prediction, smoothed_confidence)
        """
        if prediction is None:
            return None, 0.0
        
        # Add to buffer
        self.prediction_buffer.append((prediction, confidence))
        
        if len(self.prediction_buffer) < 3:
            return prediction, confidence
        
        # Get most common prediction
        predictions = [p[0] for p in self.prediction_buffer]
        from collections import Counter
        most_common = Counter(predictions).most_common(1)[0]
        
        # Calculate average confidence for most common prediction
        avg_confidence = np.mean([p[1] for p in self.prediction_buffer if p[0] == most_common[0]])
        
        return most_common[0], avg_confidence
    
    def process_frame(self, frame):
        """
        Process a single frame for real-time recognition.
        
        Args:
            frame: Input frame
            
        Returns:
            frame: Processed frame with annotations
        """
        # Preprocess frame
        processed_frame, hand_roi, landmarks = self.preprocess_frame(frame)
        
        # Add to buffers
        self.frame_buffer.append(frame.copy())
        if landmarks:
            self.landmark_buffer.append(landmarks)
        
        # Detect slow motion
        self.is_slow_motion = self.detect_slow_motion(landmarks)
        
        # Predict sign
        current_time = time.time()
        if (current_time - self.last_prediction_time > self.prediction_cooldown and 
            hand_roi is not None and len(self.landmark_buffer) >= 3):
            
            prediction, confidence = self.predict_sign(hand_roi, landmarks)
            
            if prediction and confidence > self.confidence_threshold:
                # Smooth predictions
                smoothed_pred, smoothed_conf = self.smooth_predictions(prediction, confidence)
                
                if smoothed_pred:
                    self.current_prediction = smoothed_pred
                    self.prediction_confidence = smoothed_conf
                    self.last_prediction_time = current_time
        
        # Draw annotations
        annotated_frame = self.draw_annotations(processed_frame, hand_roi, landmarks)
        
        # Update FPS
        self.update_fps()
        
        return annotated_frame
    
    def draw_annotations(self, frame, hand_roi, landmarks):
        """
        Draw annotations on the frame.
        
        Args:
            frame: Input frame
            hand_roi: Hand region of interest
            landmarks: Hand landmarks
            
        Returns:
            frame: Annotated frame
        """
        # Draw hand landmarks
        if landmarks:
            # Convert landmarks back to image coordinates
            h, w, _ = frame.shape
            landmark_points = []
            for i in range(0, len(landmarks), 3):
                x, y = int(landmarks[i] * w), int(landmarks[i+1] * h)
                landmark_points.append((x, y))
            
            # Draw connections
            connections = self.mp_hands.HAND_CONNECTIONS
            for connection in connections:
                start_idx = connection[0]
                end_idx = connection[1]
                
                if (start_idx < len(landmark_points) and end_idx < len(landmark_points)):
                    cv2.line(frame, landmark_points[start_idx], landmark_points[end_idx], (0, 255, 0), 2)
            
            # Draw landmark points
            for point in landmark_points:
                cv2.circle(frame, point, 5, (255, 0, 0), -1)
        
        # Draw prediction
        if self.current_prediction:
            # Background rectangle
            cv2.rectangle(frame, (10, 10), (400, 100), (0, 0, 0), -1)
            cv2.rectangle(frame, (10, 10), (400, 100), (255, 255, 255), 2)
            
            # Prediction text
            cv2.putText(frame, f"Sign: {self.current_prediction}", 
                       (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            # Confidence text
            cv2.putText(frame, f"Confidence: {self.prediction_confidence:.2f}", 
                       (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Draw slow motion indicator
        if self.is_slow_motion:
            cv2.putText(frame, "SLOW MOTION", (10, frame.shape[0] - 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Draw FPS
        cv2.putText(frame, f"FPS: {self.fps:.1f}", (frame.shape[1] - 120, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        return frame
    
    def update_fps(self):
        """
        Update FPS counter.
        """
        self.fps_counter += 1
        current_time = time.time()
        
        if current_time - self.last_fps_time >= 1.0:
            self.fps = self.fps_counter
            self.fps_counter = 0
            self.last_fps_time = current_time
    
    def create_gui(self):
        """
        Create a simple GUI for displaying predictions.
        """
        self.root = tk.Tk()
        self.root.title("Sign Language Recognition")
        self.root.geometry("400x200")
        
        # Prediction label
        self.prediction_label = tk.Label(self.root, text="No sign detected", 
                                       font=("Arial", 16), fg="blue")
        self.prediction_label.pack(pady=20)
        
        # Confidence label
        self.confidence_label = tk.Label(self.root, text="Confidence: 0.0", 
                                       font=("Arial", 12))
        self.confidence_label.pack(pady=10)
        
        # FPS label
        self.fps_label = tk.Label(self.root, text="FPS: 0", font=("Arial", 10))
        self.fps_label.pack(pady=10)
        
        # Status label
        self.status_label = tk.Label(self.root, text="Status: Ready", 
                                   font=("Arial", 10), fg="green")
        self.status_label.pack(pady=10)
    
    def update_gui(self):
        """
        Update GUI elements with current predictions.
        """
        if self.root is None:
            return
        
        try:
            if self.current_prediction:
                self.prediction_label.config(text=f"Sign: {self.current_prediction}")
                self.confidence_label.config(text=f"Confidence: {self.prediction_confidence:.2f}")
            else:
                self.prediction_label.config(text="No sign detected")
                self.confidence_label.config(text="Confidence: 0.0")
            
            self.fps_label.config(text=f"FPS: {self.fps:.1f}")
            
            if self.is_slow_motion:
                self.status_label.config(text="Status: Slow Motion Detected", fg="orange")
            else:
                self.status_label.config(text="Status: Active", fg="green")
            
            self.root.update()
            
        except Exception as e:
            print(f"Error updating GUI: {e}")
    
    def run_recognition(self, camera_index=0, show_gui=True):
        """
        Run the real-time sign language recognition.
        
        Args:
            camera_index: Camera device index
            show_gui: Whether to show GUI
        """
        # Initialize camera
        cap = cv2.VideoCapture(camera_index)
        
        if not cap.isOpened():
            print("Error: Could not open camera")
            return
        
        # Set camera properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        # Create GUI if requested
        if show_gui:
            self.create_gui()
        
        print("Starting real-time sign language recognition...")
        print("Press 'q' to quit, 's' to save current frame")
        
        try:
            while True:
                # Read frame
                ret, frame = cap.read()
                if not ret:
                    print("Error: Could not read frame")
                    break
                
                # Process frame
                processed_frame = self.process_frame(frame)
                
                # Update GUI
                if show_gui:
                    self.update_gui()
                
                # Display frame
                cv2.imshow('Sign Language Recognition', processed_frame)
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    # Save current frame
                    timestamp = int(time.time())
                    cv2.imwrite(f"captured_frame_{timestamp}.jpg", processed_frame)
                    print(f"Frame saved as captured_frame_{timestamp}.jpg")
                
        except KeyboardInterrupt:
            print("\nStopping recognition...")
        
        finally:
            # Cleanup
            cap.release()
            cv2.destroyAllWindows()
            
            if show_gui and self.root:
                self.root.destroy()
    
    def run_with_video_file(self, video_path, show_gui=True):
        """
        Run recognition on a video file.
        
        Args:
            video_path: Path to video file
            show_gui: Whether to show GUI
        """
        # Initialize video capture
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"Error: Could not open video file {video_path}")
            return
        
        # Create GUI if requested
        if show_gui:
            self.create_gui()
        
        print(f"Processing video file: {video_path}")
        print("Press 'q' to quit, 's' to save current frame")
        
        try:
            while True:
                # Read frame
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Process frame
                processed_frame = self.process_frame(frame)
                
                # Update GUI
                if show_gui:
                    self.update_gui()
                
                # Display frame
                cv2.imshow('Sign Language Recognition', processed_frame)
                
                # Handle key presses
                key = cv2.waitKey(30) & 0xFF  # Slower playback for video files
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    # Save current frame
                    timestamp = int(time.time())
                    cv2.imwrite(f"captured_frame_{timestamp}.jpg", processed_frame)
                    print(f"Frame saved as captured_frame_{timestamp}.jpg")
                
        except KeyboardInterrupt:
            print("\nStopping video processing...")
        
        finally:
            # Cleanup
            cap.release()
            cv2.destroyAllWindows()
            
            if show_gui and self.root:
                self.root.destroy()

if __name__ == "__main__":
    # Example usage
    recognizer = RealTimeSignLanguageRecognition(
        model_path='sign_language_model.h5',
        label_encoder_path='label_encoder.pkl'
    )
    
    # Run with camera
    recognizer.run_recognition(camera_index=0, show_gui=True)
    
    # Or run with video file
    # recognizer.run_with_video_file('test_video.mp4', show_gui=True)

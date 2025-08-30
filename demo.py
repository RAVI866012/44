#!/usr/bin/env python3
"""
Sign Language Recognition Demo

This script demonstrates the sign language recognition system with a simple interface.
It can be used to test the system with pre-trained models or run a quick demo.
"""

import os
import sys
import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import threading
import time
from PIL import Image, ImageTk

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from real_time_recognition import RealTimeSignLanguageRecognition
    from data_preprocessing import SignLanguageDataPreprocessor
    from model import SignLanguageModel
except ImportError as e:
    print(f"Import error: {e}")
    print("Please ensure all required modules are installed.")
    sys.exit(1)

class SignLanguageDemo:
    def __init__(self):
        """
        Initialize the demo application.
        """
        self.root = tk.Tk()
        self.root.title("Sign Language Recognition Demo")
        self.root.geometry("800x600")
        self.root.configure(bg='#f0f0f0')
        
        # Initialize components
        self.recognizer = None
        self.camera_thread = None
        self.is_camera_running = False
        self.cap = None
        
        # Create GUI
        self.create_gui()
        
    def create_gui(self):
        """
        Create the graphical user interface.
        """
        # Main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(2, weight=1)
        
        # Title
        title_label = ttk.Label(main_frame, text="Sign Language Recognition System", 
                               font=("Arial", 16, "bold"))
        title_label.grid(row=0, column=0, columnspan=3, pady=(0, 20))
        
        # Control panel
        control_frame = ttk.LabelFrame(main_frame, text="Controls", padding="10")
        control_frame.grid(row=1, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=(0, 10))
        
        # Model selection
        ttk.Label(control_frame, text="Model:").grid(row=0, column=0, sticky=tk.W, padx=(0, 5))
        self.model_var = tk.StringVar(value="sign_language_model.h5")
        model_entry = ttk.Entry(control_frame, textvariable=self.model_var, width=30)
        model_entry.grid(row=0, column=1, padx=(0, 5))
        ttk.Button(control_frame, text="Browse", command=self.browse_model).grid(row=0, column=2)
        
        # Label encoder selection
        ttk.Label(control_frame, text="Label Encoder:").grid(row=1, column=0, sticky=tk.W, padx=(0, 5))
        self.encoder_var = tk.StringVar(value="label_encoder.pkl")
        encoder_entry = ttk.Entry(control_frame, textvariable=self.encoder_var, width=30)
        encoder_entry.grid(row=1, column=1, padx=(0, 5))
        ttk.Button(control_frame, text="Browse", command=self.browse_encoder).grid(row=1, column=2)
        
        # Camera controls
        camera_frame = ttk.Frame(control_frame)
        camera_frame.grid(row=2, column=0, columnspan=3, pady=(10, 0))
        
        self.start_button = ttk.Button(camera_frame, text="Start Camera", command=self.start_camera)
        self.start_button.grid(row=0, column=0, padx=(0, 5))
        
        self.stop_button = ttk.Button(camera_frame, text="Stop Camera", command=self.stop_camera, state='disabled')
        self.stop_button.grid(row=0, column=1, padx=(0, 5))
        
        ttk.Button(camera_frame, text="Load Video", command=self.load_video).grid(row=0, column=2, padx=(0, 5))
        
        # Video display
        video_frame = ttk.LabelFrame(main_frame, text="Video Feed", padding="10")
        video_frame.grid(row=2, column=0, columnspan=3, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(0, 10))
        video_frame.columnconfigure(0, weight=1)
        video_frame.rowconfigure(0, weight=1)
        
        self.video_label = ttk.Label(video_frame, text="Camera not started", 
                                   background='black', foreground='white')
        self.video_label.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Status panel
        status_frame = ttk.LabelFrame(main_frame, text="Recognition Status", padding="10")
        status_frame.grid(row=3, column=0, columnspan=3, sticky=(tk.W, tk.E))
        
        # Prediction display
        self.prediction_var = tk.StringVar(value="No sign detected")
        ttk.Label(status_frame, text="Prediction:").grid(row=0, column=0, sticky=tk.W, padx=(0, 5))
        ttk.Label(status_frame, textvariable=self.prediction_var, 
                 font=("Arial", 12, "bold")).grid(row=0, column=1, sticky=tk.W)
        
        # Confidence display
        self.confidence_var = tk.StringVar(value="Confidence: 0.0")
        ttk.Label(status_frame, textvariable=self.confidence_var).grid(row=1, column=0, columnspan=2, sticky=tk.W, pady=(5, 0))
        
        # FPS display
        self.fps_var = tk.StringVar(value="FPS: 0")
        ttk.Label(status_frame, textvariable=self.fps_var).grid(row=2, column=0, columnspan=2, sticky=tk.W, pady=(5, 0))
        
        # Instructions
        instructions_frame = ttk.LabelFrame(main_frame, text="Instructions", padding="10")
        instructions_frame.grid(row=4, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=(10, 0))
        
        instructions_text = """
        • Click 'Start Camera' to begin real-time recognition
        • Perform sign language gestures in front of the camera
        • The system will detect slow motion for better accuracy
        • Press 'q' in the camera window to quit
        • Use 'Load Video' to test with a video file
        """
        
        ttk.Label(instructions_frame, text=instructions_text, justify=tk.LEFT).grid(row=0, column=0, sticky=tk.W)
        
    def browse_model(self):
        """
        Browse for model file.
        """
        filename = filedialog.askopenfilename(
            title="Select Model File",
            filetypes=[("H5 files", "*.h5"), ("All files", "*.*")]
        )
        if filename:
            self.model_var.set(filename)
    
    def browse_encoder(self):
        """
        Browse for label encoder file.
        """
        filename = filedialog.askopenfilename(
            title="Select Label Encoder File",
            filetypes=[("Pickle files", "*.pkl"), ("All files", "*.*")]
        )
        if filename:
            self.encoder_var.set(filename)
    
    def start_camera(self):
        """
        Start the camera for real-time recognition.
        """
        if self.is_camera_running:
            return
        
        # Check if model files exist
        model_path = self.model_var.get()
        encoder_path = self.encoder_var.get()
        
        if not os.path.exists(model_path):
            messagebox.showerror("Error", f"Model file not found: {model_path}")
            return
        
        if not os.path.exists(encoder_path):
            messagebox.showerror("Error", f"Label encoder file not found: {encoder_path}")
            return
        
        try:
            # Initialize recognizer
            self.recognizer = RealTimeSignLanguageRecognition(model_path, encoder_path)
            
            # Start camera thread
            self.is_camera_running = True
            self.camera_thread = threading.Thread(target=self.camera_loop)
            self.camera_thread.daemon = True
            self.camera_thread.start()
            
            # Update UI
            self.start_button.config(state='disabled')
            self.stop_button.config(state='normal')
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to start camera: {str(e)}")
    
    def stop_camera(self):
        """
        Stop the camera.
        """
        self.is_camera_running = False
        
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        
        # Update UI
        self.start_button.config(state='normal')
        self.stop_button.config(state='disabled')
        self.video_label.config(text="Camera stopped")
        self.prediction_var.set("No sign detected")
        self.confidence_var.set("Confidence: 0.0")
        self.fps_var.set("FPS: 0")
    
    def camera_loop(self):
        """
        Main camera processing loop.
        """
        try:
            # Initialize camera
            self.cap = cv2.VideoCapture(0)
            
            if not self.cap.isOpened():
                raise Exception("Could not open camera")
            
            # Set camera properties
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            
            while self.is_camera_running:
                # Read frame
                ret, frame = self.cap.read()
                if not ret:
                    break
                
                # Process frame
                processed_frame = self.recognizer.process_frame(frame)
                
                # Update GUI
                self.update_gui(processed_frame)
                
                # Display frame
                cv2.imshow('Sign Language Recognition', processed_frame)
                
                # Check for quit
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                
                # Small delay
                time.sleep(0.01)
                
        except Exception as e:
            print(f"Camera error: {e}")
            messagebox.showerror("Error", f"Camera error: {str(e)}")
        finally:
            self.stop_camera()
            cv2.destroyAllWindows()
    
    def update_gui(self, frame):
        """
        Update GUI with current frame and recognition results.
        """
        try:
            # Convert frame for display
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_pil = Image.fromarray(frame_rgb)
            frame_pil = frame_pil.resize((320, 240), Image.Resampling.LANCZOS)
            frame_tk = ImageTk.PhotoImage(frame_pil)
            
            # Update video display
            self.video_label.config(image=frame_tk, text="")
            self.video_label.image = frame_tk
            
            # Update recognition results
            if self.recognizer.current_prediction:
                self.prediction_var.set(f"Sign: {self.recognizer.current_prediction}")
                self.confidence_var.set(f"Confidence: {self.recognizer.prediction_confidence:.2f}")
            else:
                self.prediction_var.set("No sign detected")
                self.confidence_var.set("Confidence: 0.0")
            
            # Update FPS
            self.fps_var.set(f"FPS: {self.recognizer.fps:.1f}")
            
        except Exception as e:
            print(f"GUI update error: {e}")
    
    def load_video(self):
        """
        Load and process a video file.
        """
        video_path = filedialog.askopenfilename(
            title="Select Video File",
            filetypes=[("Video files", "*.mp4 *.avi *.mov"), ("All files", "*.*")]
        )
        
        if not video_path:
            return
        
        # Check if model files exist
        model_path = self.model_var.get()
        encoder_path = self.encoder_var.get()
        
        if not os.path.exists(model_path):
            messagebox.showerror("Error", f"Model file not found: {model_path}")
            return
        
        if not os.path.exists(encoder_path):
            messagebox.showerror("Error", f"Label encoder file not found: {encoder_path}")
            return
        
        try:
            # Initialize recognizer
            recognizer = RealTimeSignLanguageRecognition(model_path, encoder_path)
            
            # Process video
            recognizer.run_with_video_file(video_path, show_gui=False)
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to process video: {str(e)}")
    
    def run(self):
        """
        Run the demo application.
        """
        self.root.mainloop()

def check_dependencies():
    """
    Check if all required dependencies are available.
    """
    required_modules = [
        'tensorflow',
        'opencv-python',
        'mediapipe',
        'numpy',
        'matplotlib',
        'scikit-learn',
        'albumentations'
    ]
    
    missing_modules = []
    
    for module in required_modules:
        try:
            __import__(module.replace('-', '_'))
        except ImportError:
            missing_modules.append(module)
    
    if missing_modules:
        print("Missing required modules:")
        for module in missing_modules:
            print(f"  - {module}")
        print("\nPlease install missing modules using:")
        print("pip install -r requirements.txt")
        return False
    
    return True

def main():
    """
    Main function to run the demo.
    """
    print("Sign Language Recognition Demo")
    print("=" * 40)
    
    # Check dependencies
    if not check_dependencies():
        sys.exit(1)
    
    # Check for model files
    model_files = [
        'sign_language_model.h5',
        'label_encoder.pkl'
    ]
    
    missing_files = []
    for file in model_files:
        if not os.path.exists(file):
            missing_files.append(file)
    
    if missing_files:
        print("Warning: Some model files are missing:")
        for file in missing_files:
            print(f"  - {file}")
        print("\nYou can:")
        print("1. Train a model using: python train_model.py")
        print("2. Download pre-trained models")
        print("3. Use the demo to browse for existing model files")
        print()
    
    # Run demo
    try:
        demo = SignLanguageDemo()
        demo.run()
    except KeyboardInterrupt:
        print("\nDemo interrupted by user")
    except Exception as e:
        print(f"Demo error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()

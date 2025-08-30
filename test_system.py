#!/usr/bin/env python3
"""
Test Script for Sign Language Recognition System

This script tests all components of the system to ensure they work correctly.
"""

import os
import sys
import numpy as np
import cv2
import pickle
import tempfile
import shutil
from pathlib import Path

def test_imports():
    """Test if all required modules can be imported."""
    print("Testing imports...")
    
    try:
        import tensorflow as tf
        print(f"✓ TensorFlow {tf.__version__}")
    except ImportError as e:
        print(f"✗ TensorFlow import failed: {e}")
        return False
    
    try:
        import mediapipe as mp
        print(f"✓ MediaPipe {mp.__version__}")
    except ImportError as e:
        print(f"✗ MediaPipe import failed: {e}")
        return False
    
    try:
        import cv2
        print(f"✓ OpenCV {cv2.__version__}")
    except ImportError as e:
        print(f"✗ OpenCV import failed: {e}")
        return False
    
    try:
        from data_preprocessing import SignLanguageDataPreprocessor
        print("✓ Data preprocessing module")
    except ImportError as e:
        print(f"✗ Data preprocessing import failed: {e}")
        return False
    
    try:
        from model import SignLanguageModel
        print("✓ Model module")
    except ImportError as e:
        print(f"✗ Model import failed: {e}")
        return False
    
    try:
        from real_time_recognition import RealTimeSignLanguageRecognition
        print("✓ Real-time recognition module")
    except ImportError as e:
        print(f"✗ Real-time recognition import failed: {e}")
        return False
    
    return True

def test_data_preprocessing():
    """Test data preprocessing functionality."""
    print("\nTesting data preprocessing...")
    
    try:
        # Check if dataset exists
        train_path = "Dataset_train/Dataset_train"
        test_path = "Dataset_test/Dataset_test"
        
        if not os.path.exists(train_path):
            print(f"✗ Training dataset not found: {train_path}")
            return False
        
        if not os.path.exists(test_path):
            print(f"✗ Test dataset not found: {test_path}")
            return False
        
        print("✓ Dataset directories found")
        
        # Test preprocessor initialization
        preprocessor = SignLanguageDataPreprocessor(train_path, test_path)
        print("✓ Preprocessor initialized")
        
        # Test XML parsing
        xml_files = []
        for root, dirs, files in os.walk(train_path):
            for file in files:
                if file.endswith('.xml'):
                    xml_files.append(os.path.join(root, file))
                    break
        
        if xml_files:
            test_xml = xml_files[0]
            annotations = preprocessor.parse_xml_annotation(test_xml)
            if annotations:
                print(f"✓ XML parsing works (found {len(annotations)} annotations)")
            else:
                print("✗ XML parsing failed")
                return False
        else:
            print("✗ No XML files found for testing")
            return False
        
        # Test feature extraction
        test_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        hand_features = preprocessor.extract_hand_features(test_image)
        image_features = preprocessor.extract_image_features(test_image)
        
        print("✓ Feature extraction works")
        print(f"  - Hand features: {len(hand_features['landmarks'])} landmarks")
        print(f"  - Image features: {len(image_features)} feature types")
        
        return True
        
    except Exception as e:
        print(f"✗ Data preprocessing test failed: {e}")
        return False

def test_model_creation():
    """Test model creation and compilation."""
    print("\nTesting model creation...")
    
    try:
        # Test different model types
        model_types = ['cnn', 'hybrid', 'efficientnet']
        
        for model_type in model_types:
            model = SignLanguageModel(num_classes=10, model_type=model_type)
            model.build_model()
            
            # Test model summary
            model.model.summary()
            print(f"✓ {model_type.upper()} model created successfully")
            
            # Test prediction
            test_input = np.random.random((1, 224, 224, 3))
            prediction = model.model.predict(test_input, verbose=0)
            
            if prediction.shape == (1, 10):
                print(f"✓ {model_type.upper()} model prediction works")
            else:
                print(f"✗ {model_type.upper()} model prediction failed")
                return False
        
        return True
        
    except Exception as e:
        print(f"✗ Model creation test failed: {e}")
        return False

def test_real_time_recognition():
    """Test real-time recognition initialization."""
    print("\nTesting real-time recognition...")
    
    try:
        # Create dummy model and encoder for testing
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create dummy model
            model = SignLanguageModel(num_classes=5, model_type='cnn')
            model.build_model()
            model_path = os.path.join(temp_dir, 'test_model.h5')
            model.save_model(model_path)
            
            # Create dummy label encoder
            from sklearn.preprocessing import LabelEncoder
            encoder = LabelEncoder()
            encoder.fit(['class1', 'class2', 'class3', 'class4', 'class5'])
            encoder_path = os.path.join(temp_dir, 'test_encoder.pkl')
            with open(encoder_path, 'wb') as f:
                pickle.dump(encoder, f)
            
            # Test recognizer initialization
            recognizer = RealTimeSignLanguageRecognition(model_path, encoder_path)
            print("✓ Real-time recognizer initialized")
            
            # Test frame processing
            test_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            processed_frame = recognizer.process_frame(test_frame)
            
            if processed_frame is not None:
                print("✓ Frame processing works")
            else:
                print("✗ Frame processing failed")
                return False
        
        return True
        
    except Exception as e:
        print(f"✗ Real-time recognition test failed: {e}")
        return False

def test_camera_access():
    """Test camera access."""
    print("\nTesting camera access...")
    
    try:
        cap = cv2.VideoCapture(0)
        
        if cap.isOpened():
            print("✓ Camera access successful")
            cap.release()
            return True
        else:
            print("✗ Camera access failed")
            return False
            
    except Exception as e:
        print(f"✗ Camera test failed: {e}")
        return False

def test_file_operations():
    """Test file operations."""
    print("\nTesting file operations...")
    
    try:
        # Test creating output directory
        test_dir = "test_output"
        os.makedirs(test_dir, exist_ok=True)
        
        # Test saving and loading numpy arrays
        test_data = np.random.random((10, 224, 224, 3))
        np.save(os.path.join(test_dir, 'test_data.npy'), test_data)
        loaded_data = np.load(os.path.join(test_dir, 'test_data.npy'))
        
        if np.array_equal(test_data, loaded_data):
            print("✓ NumPy save/load works")
        else:
            print("✗ NumPy save/load failed")
            return False
        
        # Test saving and loading pickle files
        test_dict = {'test': 'data', 'number': 42}
        with open(os.path.join(test_dir, 'test.pkl'), 'wb') as f:
            pickle.dump(test_dict, f)
        
        with open(os.path.join(test_dir, 'test.pkl'), 'rb') as f:
            loaded_dict = pickle.load(f)
        
        if test_dict == loaded_dict:
            print("✓ Pickle save/load works")
        else:
            print("✗ Pickle save/load failed")
            return False
        
        # Cleanup
        shutil.rmtree(test_dir)
        
        return True
        
    except Exception as e:
        print(f"✗ File operations test failed: {e}")
        return False

def test_dataset_structure():
    """Test dataset structure and file counts."""
    print("\nTesting dataset structure...")
    
    try:
        train_path = "Dataset_train/Dataset_train"
        test_path = "Dataset_test/Dataset_test"
        
        # Count files
        train_files = []
        test_files = []
        
        for root, dirs, files in os.walk(train_path):
            for file in files:
                train_files.append(file)
        
        for root, dirs, files in os.walk(test_path):
            for file in files:
                test_files.append(file)
        
        jpg_files_train = [f for f in train_files if f.endswith('.jpg')]
        xml_files_train = [f for f in train_files if f.endswith('.xml')]
        jpg_files_test = [f for f in test_files if f.endswith('.jpg')]
        xml_files_test = [f for f in test_files if f.endswith('.xml')]
        
        print(f"✓ Training dataset: {len(jpg_files_train)} images, {len(xml_files_train)} annotations")
        print(f"✓ Test dataset: {len(jpg_files_test)} images, {len(xml_files_test)} annotations")
        
        # Check if numbers match
        if len(jpg_files_train) == len(xml_files_train):
            print("✓ Training dataset: Image and annotation counts match")
        else:
            print("✗ Training dataset: Image and annotation counts don't match")
            return False
        
        if len(jpg_files_test) == len(xml_files_test):
            print("✓ Test dataset: Image and annotation counts match")
        else:
            print("✗ Test dataset: Image and annotation counts don't match")
            return False
        
        return True
        
    except Exception as e:
        print(f"✗ Dataset structure test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("Sign Language Recognition System - Test Suite")
    print("=" * 50)
    
    tests = [
        ("Imports", test_imports),
        ("Dataset Structure", test_dataset_structure),
        ("Data Preprocessing", test_data_preprocessing),
        ("Model Creation", test_model_creation),
        ("Real-time Recognition", test_real_time_recognition),
        ("Camera Access", test_camera_access),
        ("File Operations", test_file_operations),
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        try:
            if test_func():
                passed += 1
                print(f"✓ {test_name} test PASSED")
            else:
                print(f"✗ {test_name} test FAILED")
        except Exception as e:
            print(f"✗ {test_name} test ERROR: {e}")
    
    print("\n" + "=" * 50)
    print(f"Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! The system is ready to use.")
        print("\nNext steps:")
        print("1. Run: python train_model.py")
        print("2. Run: python demo.py")
        print("3. Or run: python real_time_recognition.py")
    else:
        print("⚠️  Some tests failed. Please check the errors above.")
        print("\nCommon solutions:")
        print("1. Install missing dependencies: pip install -r requirements.txt")
        print("2. Check dataset structure")
        print("3. Ensure camera is available")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

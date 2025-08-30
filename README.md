# Sign Language Recognition System

A comprehensive sign language recognition system that can extract features from images, train deep learning models, and perform real-time recognition of sign language gestures. The system is designed to work with slow motion signs for better accuracy.

## Features

### 🎯 Core Features
- **Real-time Sign Language Recognition**: Process video streams and recognize signs in real-time
- **Slow Motion Detection**: Automatically detects when signs are performed slowly for better recognition
- **Multiple Model Architectures**: Support for CNN, LSTM, Hybrid, and EfficientNet models
- **Comprehensive Feature Extraction**: Hand landmarks, image features, and texture analysis
- **Data Augmentation**: Robust training with various augmentation techniques
- **GUI Interface**: Real-time display of predictions and confidence scores

### 🔧 Technical Features
- **MediaPipe Integration**: Advanced hand landmark detection
- **Multi-modal Feature Extraction**: 
  - Hand landmarks (21 points with x, y, z coordinates)
  - Image histogram features
  - Edge detection and density analysis
  - Local Binary Pattern (LBP) texture features
  - HSV color space analysis
  - Contour and shape features
- **Model Comparison**: Train and compare multiple architectures
- **Performance Visualization**: Training curves, confusion matrices, and model comparisons
- **Export Capabilities**: Save trained models and generate comprehensive reports

## Installation

### Prerequisites
- Python 3.8 or higher
- CUDA-compatible GPU (recommended for faster training)
- Webcam for real-time recognition

### Setup

1. **Clone the repository**:
```bash
git clone <repository-url>
cd sign-language-recognition
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Verify installation**:
```bash
python -c "import tensorflow as tf; print('TensorFlow version:', tf.__version__)"
python -c "import mediapipe as mp; print('MediaPipe version:', mp.__version__)"
```

## Dataset Structure

The system expects the following dataset structure:

```
Dataset_train/
└── Dataset_train/
    ├── class1/
    │   ├── image1.jpg
    │   ├── image1.xml
    │   ├── image2.jpg
    │   └── image2.xml
    └── class2/
        ├── image3.jpg
        └── image3.xml

Dataset_test/
└── Dataset_test/
    ├── class1/
    │   ├── image4.jpg
    │   └── image4.xml
    └── class2/
        ├── image5.jpg
        └── image5.xml
```

Each XML file contains bounding box annotations in the following format:
```xml
<annotation>
    <filename>image1.jpg</filename>
    <object>
        <n>class_name</n>
        <bndbox>
            <xmin>190</xmin>
            <ymin>150</ymin>
            <xmax>412</xmax>
            <ymax>374</ymax>
        </bndbox>
    </object>
</annotation>
```

## Usage

### 1. Data Preprocessing

Preprocess your dataset to extract features and prepare for training:

```python
from data_preprocessing import SignLanguageDataPreprocessor

# Initialize preprocessor
preprocessor = SignLanguageDataPreprocessor(
    train_path="Dataset_train/Dataset_train",
    test_path="Dataset_test/Dataset_test"
)

# Prepare data with augmentation
data = preprocessor.prepare_training_data(augment_train=True)
```

### 2. Model Training

Train multiple model architectures and compare their performance:

```python
# Run complete training pipeline
python train_model.py
```

Or train individual models:

```python
from model import SignLanguageModel

# Initialize model
model = SignLanguageModel(
    num_classes=len(class_names),
    model_type='cnn'  # Options: 'cnn', 'lstm', 'hybrid', 'efficientnet'
)

# Build and train
model.build_model()
history = model.train(
    train_images=data['train_images'],
    train_labels=data['train_labels'],
    test_images=data['test_images'],
    test_labels=data['test_labels'],
    epochs=50
)

# Evaluate
results = model.evaluate(
    test_images=data['test_images'],
    test_labels=data['test_labels'],
    class_names=class_names
)

# Save model
model.save_model('sign_language_model.h5')
```

### 3. Real-time Recognition

Run real-time sign language recognition:

```python
from real_time_recognition import RealTimeSignLanguageRecognition

# Initialize recognizer
recognizer = RealTimeSignLanguageRecognition(
    model_path='sign_language_model.h5',
    label_encoder_path='label_encoder.pkl'
)

# Run with camera
recognizer.run_recognition(camera_index=0, show_gui=True)

# Or run with video file
recognizer.run_with_video_file('test_video.mp4', show_gui=True)
```

### 4. Command Line Usage

```bash
# Train models
python train_model.py

# Run real-time recognition
python real_time_recognition.py

# Preprocess data only
python data_preprocessing.py
```

## Model Architectures

### 1. CNN Model
- Deep convolutional neural network with batch normalization
- Multiple convolutional blocks with increasing filter sizes
- Global average pooling and dense layers
- Dropout for regularization

### 2. LSTM Model
- CNN feature extraction followed by LSTM layers
- Suitable for sequential sign language recognition
- Captures temporal dependencies in hand movements

### 3. Hybrid Model
- Combines CNN and LSTM architectures
- CNN extracts spatial features
- LSTM processes sequential information
- Best of both worlds for complex gestures

### 4. EfficientNet Model
- Transfer learning with pre-trained EfficientNet
- Fine-tuned for sign language recognition
- Efficient and accurate for limited datasets

## Feature Extraction

The system extracts comprehensive features from sign language images:

### Hand Landmarks (MediaPipe)
- 21 hand landmark points
- x, y, z coordinates for each point
- Hand presence detection
- Hand bounding box calculation

### Image Features
- **Histogram Features**: Pixel intensity distribution
- **Edge Features**: Canny edge detection and density
- **Texture Features**: Local Binary Patterns (LBP)
- **Color Features**: HSV color space analysis
- **Shape Features**: Contour area and perimeter

### Data Augmentation
- Random brightness and contrast adjustment
- Horizontal flipping
- Rotation and scaling
- Elastic transformations
- Shift and scale operations

## Performance Optimization

### Slow Motion Detection
The system automatically detects when signs are performed slowly:
- Tracks hand movement speed between frames
- Adjusts recognition sensitivity for slow motions
- Provides visual feedback for slow motion detection

### Real-time Processing
- Optimized frame processing pipeline
- Efficient hand detection with MediaPipe
- Frame buffering for smooth predictions
- Prediction smoothing to reduce jitter

## Output Files

After training, the system generates:

- `sign_language_model.h5`: Best performing model
- `label_encoder.pkl`: Label encoder for class mapping
- `training_report.json`: Comprehensive training report
- `model_comparison.png`: Model performance comparison
- `confusion_matrices.png`: Confusion matrices for all models
- `preprocessed_data.npy`: Preprocessed dataset

## Configuration

### Model Parameters
```python
# Adjust these parameters in model.py
model_params = {
    'img_size': (224, 224),
    'batch_size': 32,
    'learning_rate': 0.001,
    'epochs': 50,
    'dropout_rate': 0.5
}
```

### Recognition Parameters
```python
# Adjust these parameters in real_time_recognition.py
recognition_params = {
    'confidence_threshold': 0.7,
    'slow_motion_threshold': 0.3,
    'prediction_cooldown': 1.0,
    'sequence_length': 10
}
```

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   - Reduce batch size
   - Use smaller image size
   - Enable mixed precision training

2. **Poor Recognition Accuracy**
   - Increase training data
   - Adjust confidence threshold
   - Try different model architectures
   - Improve lighting conditions

3. **Slow Performance**
   - Use GPU acceleration
   - Reduce image resolution
   - Optimize frame processing

4. **Hand Detection Issues**
   - Ensure good lighting
   - Keep hands in camera view
   - Clean camera lens
   - Adjust MediaPipe parameters

### Performance Tips

1. **For Training**:
   - Use GPU acceleration
   - Enable data augmentation
   - Use early stopping
   - Monitor validation metrics

2. **For Real-time Recognition**:
   - Optimize camera settings
   - Use appropriate lighting
   - Perform signs slowly and clearly
   - Maintain consistent hand positioning

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- MediaPipe for hand landmark detection
- TensorFlow/Keras for deep learning framework
- OpenCV for computer vision operations
- Albumentations for data augmentation

## Citation

If you use this system in your research, please cite:

```bibtex
@software{sign_language_recognition,
  title={Sign Language Recognition System},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/sign-language-recognition}
}
```

## Support

For questions and support:
- Create an issue on GitHub
- Check the troubleshooting section
- Review the documentation

---

**Note**: This system is designed for educational and research purposes. For production use, additional testing and validation are recommended.

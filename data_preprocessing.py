import os
import cv2
import numpy as np
import xml.etree.ElementTree as ET
import pandas as pd
from tqdm import tqdm
import mediapipe as mp
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
from albumentations import (
    Compose, RandomBrightnessContrast, HorizontalFlip, 
    Rotate, ShiftScaleRotate, ElasticTransform
)

class SignLanguageDataPreprocessor:
    def __init__(self, train_path, test_path, img_size=(224, 224)):
        """
        Initialize the data preprocessor for sign language recognition.
        
        Args:
            train_path: Path to training dataset
            test_path: Path to test dataset
            img_size: Target image size (width, height)
        """
        self.train_path = train_path
        self.test_path = test_path
        self.img_size = img_size
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            static_image_mode=True,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Data augmentation pipeline
        self.augmentation = Compose([
            RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            HorizontalFlip(p=0.3),
            Rotate(limit=15, p=0.3),
            ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=10, p=0.3),
            ElasticTransform(alpha=1, sigma=50, alpha_affine=50, p=0.2)
        ])
        
        self.label_encoder = LabelEncoder()
        
    def parse_xml_annotation(self, xml_path):
        """
        Parse XML annotation file to extract bounding box and class information.
        
        Args:
            xml_path: Path to XML annotation file
            
        Returns:
            dict: Dictionary containing filename, class, and bounding box coordinates
        """
        tree = ET.parse(xml_path)
        root = tree.getroot()
        
        filename = root.find('filename').text
        size = root.find('size')
        width = int(size.find('width').text)
        height = int(size.find('height').text)
        
        objects = []
        for obj in root.findall('object'):
            class_name = obj.find('n').text.lower()
            bbox = obj.find('bndbox')
            xmin = int(bbox.find('xmin').text)
            ymin = int(bbox.find('ymin').text)
            xmax = int(bbox.find('xmax').text)
            ymax = int(bbox.find('ymax').text)
            
            objects.append({
                'filename': filename,
                'class': class_name,
                'xmin': xmin,
                'ymin': ymin,
                'xmax': xmax,
                'ymax': ymax,
                'width': width,
                'height': height
            })
        
        return objects
    
    def extract_hand_features(self, image):
        """
        Extract hand landmarks and features using MediaPipe.
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            dict: Dictionary containing hand landmarks and features
        """
        # Convert BGR to RGB
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_image)
        
        features = {
            'landmarks': [],
            'hand_presence': False,
            'hand_bbox': None,
            'hand_center': None
        }
        
        if results.multi_hand_landmarks:
            features['hand_presence'] = True
            
            # Get landmarks for the first detected hand
            hand_landmarks = results.multi_hand_landmarks[0]
            
            # Extract 21 hand landmarks (x, y, z coordinates)
            landmarks = []
            for landmark in hand_landmarks.landmark:
                landmarks.extend([landmark.x, landmark.y, landmark.z])
            
            features['landmarks'] = landmarks
            
            # Calculate hand bounding box
            h, w, _ = image.shape
            x_coords = [int(landmark.x * w) for landmark in hand_landmarks.landmark]
            y_coords = [int(landmark.y * h) for landmark in hand_landmarks.landmark]
            
            xmin, xmax = min(x_coords), max(x_coords)
            ymin, ymax = min(y_coords), max(y_coords)
            
            features['hand_bbox'] = (xmin, ymin, xmax, ymax)
            features['hand_center'] = ((xmin + xmax) // 2, (ymin + ymax) // 2)
        
        return features
    
    def extract_image_features(self, image):
        """
        Extract various image features for sign language recognition.
        
        Args:
            image: Input image
            
        Returns:
            dict: Dictionary containing extracted features
        """
        # Convert to grayscale for some features
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        features = {}
        
        # 1. Histogram features
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
        features['histogram'] = hist.flatten()
        
        # 2. Edge features using Canny
        edges = cv2.Canny(gray, 50, 150)
        features['edge_density'] = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
        
        # 3. Texture features using Local Binary Patterns
        from skimage.feature import local_binary_pattern
        lbp = local_binary_pattern(gray, P=8, R=1, method='uniform')
        features['lbp_histogram'] = np.histogram(lbp, bins=10, range=(0, 10))[0]
        
        # 4. Color features
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        features['hsv_mean'] = np.mean(hsv, axis=(0, 1))
        features['hsv_std'] = np.std(hsv, axis=(0, 1))
        
        # 5. Shape features
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            features['contour_area'] = cv2.contourArea(largest_contour)
            features['contour_perimeter'] = cv2.arcLength(largest_contour, True)
        else:
            features['contour_area'] = 0
            features['contour_perimeter'] = 0
        
        return features
    
    def load_and_preprocess_dataset(self, dataset_path, augment=False):
        """
        Load and preprocess the entire dataset.
        
        Args:
            dataset_path: Path to dataset directory
            augment: Whether to apply data augmentation
            
        Returns:
            tuple: (images, labels, features)
        """
        images = []
        labels = []
        all_features = []
        
        # Get all XML files
        xml_files = []
        for root, dirs, files in os.walk(dataset_path):
            for file in files:
                if file.endswith('.xml'):
                    xml_files.append(os.path.join(root, file))
        
        print(f"Found {len(xml_files)} annotation files")
        
        for xml_file in tqdm(xml_files, desc="Processing dataset"):
            try:
                # Parse XML annotation
                annotations = self.parse_xml_annotation(xml_file)
                
                for annotation in annotations:
                    # Load corresponding image
                    img_filename = annotation['filename']
                    img_path = os.path.join(os.path.dirname(xml_file), img_filename)
                    
                    if not os.path.exists(img_path):
                        continue
                    
                    # Load and preprocess image
                    image = cv2.imread(img_path)
                    if image is None:
                        continue
                    
                    # Extract region of interest (hand region)
                    xmin, ymin, xmax, ymax = annotation['xmin'], annotation['ymin'], annotation['xmax'], annotation['ymax']
                    roi = image[ymin:ymax, xmin:xmax]
                    
                    if roi.size == 0:
                        continue
                    
                    # Resize ROI
                    roi_resized = cv2.resize(roi, self.img_size)
                    
                    # Extract features
                    hand_features = self.extract_hand_features(roi_resized)
                    image_features = self.extract_image_features(roi_resized)
                    
                    # Combine features
                    combined_features = {
                        'hand_landmarks': hand_features['landmarks'],
                        'hand_presence': hand_features['hand_presence'],
                        'image_features': image_features
                    }
                    
                    # Normalize image
                    roi_normalized = roi_resized.astype(np.float32) / 255.0
                    
                    images.append(roi_normalized)
                    labels.append(annotation['class'])
                    all_features.append(combined_features)
                    
                    # Apply data augmentation if requested
                    if augment:
                        augmented = self.augmentation(image=roi_resized)
                        aug_image = augmented['image']
                        aug_image_normalized = aug_image.astype(np.float32) / 255.0
                        
                        # Extract features for augmented image
                        aug_hand_features = self.extract_hand_features(aug_image)
                        aug_image_features = self.extract_image_features(aug_image)
                        
                        aug_combined_features = {
                            'hand_landmarks': aug_hand_features['landmarks'],
                            'hand_presence': aug_hand_features['hand_presence'],
                            'image_features': aug_image_features
                        }
                        
                        images.append(aug_image_normalized)
                        labels.append(annotation['class'])
                        all_features.append(aug_combined_features)
                        
            except Exception as e:
                print(f"Error processing {xml_file}: {e}")
                continue
        
        return np.array(images), np.array(labels), all_features
    
    def prepare_training_data(self, augment_train=True):
        """
        Prepare training and testing data.
        
        Args:
            augment_train: Whether to augment training data
            
        Returns:
            tuple: Training and testing data
        """
        print("Loading training data...")
        train_images, train_labels, train_features = self.load_and_preprocess_dataset(
            self.train_path, augment=augment_train
        )
        
        print("Loading testing data...")
        test_images, test_labels, test_features = self.load_and_preprocess_dataset(
            self.test_path, augment=False
        )
        
        # Encode labels
        all_labels = np.concatenate([train_labels, test_labels])
        self.label_encoder.fit(all_labels)
        
        train_labels_encoded = self.label_encoder.transform(train_labels)
        test_labels_encoded = self.label_encoder.transform(test_labels)
        
        print(f"Training samples: {len(train_images)}")
        print(f"Testing samples: {len(test_images)}")
        print(f"Number of classes: {len(self.label_encoder.classes_)}")
        print(f"Classes: {self.label_encoder.classes_}")
        
        return {
            'train_images': train_images,
            'train_labels': train_labels_encoded,
            'train_features': train_features,
            'test_images': test_images,
            'test_labels': test_labels_encoded,
            'test_features': test_features,
            'label_encoder': self.label_encoder
        }
    
    def visualize_sample(self, image, label, features):
        """
        Visualize a sample with its features.
        
        Args:
            image: Input image
            label: Class label
            features: Extracted features
        """
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Original image
        axes[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        axes[0].set_title(f'Original Image - {label}')
        axes[0].axis('off')
        
        # Hand landmarks if present
        if features['hand_landmarks']:
            landmarks = np.array(features['hand_landmarks']).reshape(-1, 3)
            axes[1].scatter(landmarks[:, 0], landmarks[:, 1], c=landmarks[:, 2], cmap='viridis')
            axes[1].set_title('Hand Landmarks')
            axes[1].set_xlim(0, 1)
            axes[1].set_ylim(1, 0)
        else:
            axes[1].text(0.5, 0.5, 'No hand detected', ha='center', va='center', transform=axes[1].transAxes)
            axes[1].set_title('No Hand Detected')
        
        # Histogram
        axes[2].plot(features['image_features']['histogram'])
        axes[2].set_title('Image Histogram')
        axes[2].set_xlabel('Pixel Value')
        axes[2].set_ylabel('Frequency')
        
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    # Example usage
    preprocessor = SignLanguageDataPreprocessor(
        train_path="Dataset_train/Dataset_train",
        test_path="Dataset_test/Dataset_test"
    )
    
    # Prepare data
    data = preprocessor.prepare_training_data(augment_train=True)
    
    # Save preprocessed data
    np.save('preprocessed_data.npy', data)
    print("Data preprocessing completed and saved!")

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks
from tensorflow.keras.applications import MobileNetV2, EfficientNetB0
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import pickle
import os

class SignLanguageModel:
    def __init__(self, num_classes, img_size=(224, 224), model_type='cnn'):
        """
        Initialize the sign language recognition model.
        
        Args:
            num_classes: Number of sign language classes
            img_size: Input image size (width, height)
            model_type: Type of model ('cnn', 'lstm', 'hybrid', 'efficientnet')
        """
        self.num_classes = num_classes
        self.img_size = img_size
        self.model_type = model_type
        self.model = None
        self.history = None
        
    def build_cnn_model(self):
        """
        Build a CNN-based model for sign language recognition.
        
        Returns:
            tf.keras.Model: Compiled CNN model
        """
        model = models.Sequential([
            # Input layer
            layers.Input(shape=(*self.img_size, 3)),
            
            # First convolutional block
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Second convolutional block
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Third convolutional block
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Fourth convolutional block
            layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Global average pooling
            layers.GlobalAveragePooling2D(),
            
            # Dense layers
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            
            # Output layer
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        return model
    
    def build_lstm_model(self):
        """
        Build an LSTM-based model for sequential sign language recognition.
        
        Returns:
            tf.keras.Model: Compiled LSTM model
        """
        model = models.Sequential([
            # Input layer
            layers.Input(shape=(*self.img_size, 3)),
            
            # Feature extraction with CNN
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            
            layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            
            # Reshape for LSTM
            layers.Reshape((-1, 256)),
            
            # LSTM layers
            layers.LSTM(128, return_sequences=True),
            layers.Dropout(0.3),
            
            layers.LSTM(64, return_sequences=False),
            layers.Dropout(0.3),
            
            # Dense layers
            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            
            # Output layer
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        return model
    
    def build_hybrid_model(self):
        """
        Build a hybrid model combining CNN and LSTM for better feature extraction.
        
        Returns:
            tf.keras.Model: Compiled hybrid model
        """
        # Input
        input_layer = layers.Input(shape=(*self.img_size, 3))
        
        # CNN feature extraction
        x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(input_layer)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.25)(x)
        
        x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.25)(x)
        
        x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.25)(x)
        
        # Global average pooling
        x = layers.GlobalAveragePooling2D()(x)
        
        # Reshape for LSTM (treating features as sequence)
        x = layers.Reshape((1, -1))(x)
        
        # LSTM layer
        x = layers.LSTM(128, return_sequences=False)(x)
        x = layers.Dropout(0.3)(x)
        
        # Dense layers
        x = layers.Dense(256, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.5)(x)
        
        x = layers.Dense(128, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.5)(x)
        
        # Output
        output_layer = layers.Dense(self.num_classes, activation='softmax')(x)
        
        model = models.Model(inputs=input_layer, outputs=output_layer)
        return model
    
    def build_efficientnet_model(self):
        """
        Build a model based on EfficientNet for transfer learning.
        
        Returns:
            tf.keras.Model: Compiled EfficientNet model
        """
        # Load pre-trained EfficientNet
        base_model = EfficientNetB0(
            weights='imagenet',
            include_top=False,
            input_shape=(*self.img_size, 3)
        )
        
        # Freeze the base model
        base_model.trainable = False
        
        model = models.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        return model
    
    def build_model(self):
        """
        Build the model based on the specified model type.
        
        Returns:
            tf.keras.Model: Compiled model
        """
        if self.model_type == 'cnn':
            self.model = self.build_cnn_model()
        elif self.model_type == 'lstm':
            self.model = self.build_lstm_model()
        elif self.model_type == 'hybrid':
            self.model = self.build_hybrid_model()
        elif self.model_type == 'efficientnet':
            self.model = self.build_efficientnet_model()
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        
        # Compile the model
        self.model.compile(
            optimizer=optimizers.Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return self.model
    
    def create_data_generators(self, train_images, train_labels, test_images, test_labels):
        """
        Create data generators for training with augmentation.
        
        Args:
            train_images: Training images
            train_labels: Training labels
            test_images: Test images
            test_labels: Test labels
            
        Returns:
            tuple: Training and validation data generators
        """
        # Data augmentation for training
        train_datagen = ImageDataGenerator(
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.2,
            zoom_range=0.2,
            horizontal_flip=True,
            fill_mode='nearest',
            validation_split=0.2
        )
        
        # No augmentation for validation
        val_datagen = ImageDataGenerator(validation_split=0.2)
        
        # Create generators
        train_generator = train_datagen.flow(
            train_images, train_labels,
            batch_size=32,
            subset='training'
        )
        
        val_generator = val_datagen.flow(
            train_images, train_labels,
            batch_size=32,
            subset='validation'
        )
        
        return train_generator, val_generator
    
    def train(self, train_images, train_labels, test_images, test_labels, 
              epochs=50, batch_size=32, use_generators=True):
        """
        Train the model.
        
        Args:
            train_images: Training images
            train_labels: Training labels
            test_images: Test images
            test_labels: Test labels
            epochs: Number of training epochs
            batch_size: Batch size for training
            use_generators: Whether to use data generators
            
        Returns:
            dict: Training history
        """
        # Build model if not already built
        if self.model is None:
            self.build_model()
        
        # Create callbacks
        callbacks_list = [
            callbacks.EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True
            ),
            callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7
            ),
            callbacks.ModelCheckpoint(
                'best_model.h5',
                monitor='val_accuracy',
                save_best_only=True,
                save_weights_only=False
            )
        ]
        
        if use_generators:
            # Use data generators
            train_generator, val_generator = self.create_data_generators(
                train_images, train_labels, test_images, test_labels
            )
            
            self.history = self.model.fit(
                train_generator,
                epochs=epochs,
                validation_data=val_generator,
                callbacks=callbacks_list,
                verbose=1
            )
        else:
            # Use direct data
            self.history = self.model.fit(
                train_images, train_labels,
                batch_size=batch_size,
                epochs=epochs,
                validation_data=(test_images, test_labels),
                callbacks=callbacks_list,
                verbose=1
            )
        
        return self.history
    
    def evaluate(self, test_images, test_labels, class_names=None):
        """
        Evaluate the trained model.
        
        Args:
            test_images: Test images
            test_labels: Test labels
            class_names: Class names for reporting
            
        Returns:
            dict: Evaluation results
        """
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        # Predict
        predictions = self.model.predict(test_images)
        predicted_labels = np.argmax(predictions, axis=1)
        
        # Calculate metrics
        test_loss, test_accuracy = self.model.evaluate(test_images, test_labels, verbose=0)
        
        # Classification report
        if class_names is None:
            class_names = [f"Class_{i}" for i in range(self.num_classes)]
        
        report = classification_report(
            test_labels, predicted_labels,
            target_names=class_names,
            output_dict=True
        )
        
        # Confusion matrix
        cm = confusion_matrix(test_labels, predicted_labels)
        
        results = {
            'test_loss': test_loss,
            'test_accuracy': test_accuracy,
            'predictions': predictions,
            'predicted_labels': predicted_labels,
            'classification_report': report,
            'confusion_matrix': cm
        }
        
        return results
    
    def plot_training_history(self):
        """
        Plot training history.
        """
        if self.history is None:
            print("No training history available!")
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Plot accuracy
        axes[0].plot(self.history.history['accuracy'], label='Training Accuracy')
        axes[0].plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        axes[0].set_title('Model Accuracy')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Accuracy')
        axes[0].legend()
        axes[0].grid(True)
        
        # Plot loss
        axes[1].plot(self.history.history['loss'], label='Training Loss')
        axes[1].plot(self.history.history['val_loss'], label='Validation Loss')
        axes[1].set_title('Model Loss')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Loss')
        axes[1].legend()
        axes[1].grid(True)
        
        plt.tight_layout()
        plt.show()
    
    def plot_confusion_matrix(self, confusion_matrix, class_names=None):
        """
        Plot confusion matrix.
        
        Args:
            confusion_matrix: Confusion matrix array
            class_names: Class names for labels
        """
        if class_names is None:
            class_names = [f"Class_{i}" for i in range(self.num_classes)]
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(
            confusion_matrix,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=class_names,
            yticklabels=class_names
        )
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.show()
    
    def save_model(self, model_path='sign_language_model.h5'):
        """
        Save the trained model.
        
        Args:
            model_path: Path to save the model
        """
        if self.model is not None:
            self.model.save(model_path)
            print(f"Model saved to {model_path}")
        else:
            print("No model to save!")
    
    def load_model(self, model_path='sign_language_model.h5'):
        """
        Load a trained model.
        
        Args:
            model_path: Path to the saved model
        """
        if os.path.exists(model_path):
            self.model = models.load_model(model_path)
            print(f"Model loaded from {model_path}")
        else:
            print(f"Model file {model_path} not found!")
    
    def predict_single(self, image):
        """
        Predict a single image.
        
        Args:
            image: Input image (numpy array)
            
        Returns:
            tuple: (predicted_class, confidence)
        """
        if self.model is None:
            raise ValueError("Model not loaded!")
        
        # Preprocess image
        if len(image.shape) == 3:
            image = np.expand_dims(image, axis=0)
        
        # Predict
        prediction = self.model.predict(image)
        predicted_class = np.argmax(prediction[0])
        confidence = np.max(prediction[0])
        
        return predicted_class, confidence

if __name__ == "__main__":
    # Example usage
    model = SignLanguageModel(num_classes=10, model_type='cnn')
    model.build_model()
    model.model.summary()

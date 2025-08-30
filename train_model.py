#!/usr/bin/env python3
"""
Sign Language Recognition Model Training Script

This script preprocesses the dataset, trains multiple model architectures,
and evaluates their performance for sign language recognition.
"""

import os
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.utils import to_categorical
import time
import json

from data_preprocessing import SignLanguageDataPreprocessor
from model import SignLanguageModel

class SignLanguageTrainer:
    def __init__(self, train_path, test_path, output_dir='outputs'):
        """
        Initialize the sign language trainer.
        
        Args:
            train_path: Path to training dataset
            test_path: Path to test dataset
            output_dir: Directory to save outputs
        """
        self.train_path = train_path
        self.test_path = test_path
        self.output_dir = output_dir
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Initialize preprocessor
        self.preprocessor = SignLanguageDataPreprocessor(train_path, test_path)
        
        # Training results
        self.training_results = {}
        
    def preprocess_data(self, augment_train=True):
        """
        Preprocess the dataset.
        
        Args:
            augment_train: Whether to augment training data
            
        Returns:
            dict: Preprocessed data
        """
        print("=" * 50)
        print("PREPROCESSING DATA")
        print("=" * 50)
        
        # Prepare data
        data = self.preprocessor.prepare_training_data(augment_train=augment_train)
        
        # Save preprocessed data
        np.save(os.path.join(self.output_dir, 'preprocessed_data.npy'), data)
        
        # Save label encoder
        with open(os.path.join(self.output_dir, 'label_encoder.pkl'), 'wb') as f:
            pickle.dump(data['label_encoder'], f)
        
        print(f"Data preprocessing completed!")
        print(f"Training samples: {len(data['train_images'])}")
        print(f"Testing samples: {len(data['test_images'])}")
        print(f"Number of classes: {len(data['label_encoder'].classes_)}")
        
        return data
    
    def train_multiple_models(self, data, model_types=['cnn', 'hybrid', 'efficientnet']):
        """
        Train multiple model architectures.
        
        Args:
            data: Preprocessed data
            model_types: List of model types to train
            
        Returns:
            dict: Training results for each model
        """
        print("=" * 50)
        print("TRAINING MULTIPLE MODELS")
        print("=" * 50)
        
        num_classes = len(data['label_encoder'].classes_)
        class_names = data['label_encoder'].classes_
        
        for model_type in model_types:
            print(f"\nTraining {model_type.upper()} model...")
            print("-" * 30)
            
            # Initialize model
            model = SignLanguageModel(
                num_classes=num_classes,
                model_type=model_type
            )
            
            # Build model
            model.build_model()
            
            # Train model
            start_time = time.time()
            history = model.train(
                train_images=data['train_images'],
                train_labels=data['train_labels'],
                test_images=data['test_images'],
                test_labels=data['test_labels'],
                epochs=30,
                batch_size=32,
                use_generators=True
            )
            training_time = time.time() - start_time
            
            # Evaluate model
            results = model.evaluate(
                test_images=data['test_images'],
                test_labels=data['test_labels'],
                class_names=class_names
            )
            
            # Save model
            model_path = os.path.join(self.output_dir, f'{model_type}_model.h5')
            model.save_model(model_path)
            
            # Store results
            self.training_results[model_type] = {
                'history': history,
                'evaluation': results,
                'training_time': training_time,
                'model_path': model_path
            }
            
            print(f"{model_type.upper()} model training completed!")
            print(f"Training time: {training_time:.2f} seconds")
            print(f"Test accuracy: {results['test_accuracy']:.4f}")
            print(f"Model saved to: {model_path}")
        
        return self.training_results
    
    def compare_models(self):
        """
        Compare the performance of different models.
        """
        print("=" * 50)
        print("MODEL COMPARISON")
        print("=" * 50)
        
        if not self.training_results:
            print("No training results available!")
            return
        
        # Create comparison plots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Plot training accuracy
        for model_type, results in self.training_results.items():
            history = results['history']
            axes[0, 0].plot(history.history['accuracy'], label=f'{model_type.upper()} (Train)')
            axes[0, 0].plot(history.history['val_accuracy'], label=f'{model_type.upper()} (Val)')
        
        axes[0, 0].set_title('Training Accuracy Comparison')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Plot training loss
        for model_type, results in self.training_results.items():
            history = results['history']
            axes[0, 1].plot(history.history['loss'], label=f'{model_type.upper()} (Train)')
            axes[0, 1].plot(history.history['val_loss'], label=f'{model_type.upper()} (Val)')
        
        axes[0, 1].set_title('Training Loss Comparison')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Plot test accuracy comparison
        model_names = list(self.training_results.keys())
        test_accuracies = [results['evaluation']['test_accuracy'] for results in self.training_results.values()]
        
        bars = axes[1, 0].bar(model_names, test_accuracies, color=['blue', 'green', 'red'])
        axes[1, 0].set_title('Test Accuracy Comparison')
        axes[1, 0].set_ylabel('Accuracy')
        axes[1, 0].set_ylim(0, 1)
        
        # Add value labels on bars
        for bar, acc in zip(bars, test_accuracies):
            axes[1, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                           f'{acc:.3f}', ha='center', va='bottom')
        
        # Plot training time comparison
        training_times = [results['training_time'] for results in self.training_results.values()]
        
        bars = axes[1, 1].bar(model_names, training_times, color=['orange', 'purple', 'brown'])
        axes[1, 1].set_title('Training Time Comparison')
        axes[1, 1].set_ylabel('Time (seconds)')
        
        # Add value labels on bars
        for bar, time_val in zip(bars, training_times):
            axes[1, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                           f'{time_val:.1f}s', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'model_comparison.png'), dpi=300, bbox_inches='tight')
        plt.show()
        
        # Print summary
        print("\nModel Performance Summary:")
        print("-" * 40)
        for model_type, results in self.training_results.items():
            print(f"{model_type.upper()}:")
            print(f"  Test Accuracy: {results['evaluation']['test_accuracy']:.4f}")
            print(f"  Training Time: {results['training_time']:.2f} seconds")
            print(f"  Model Path: {results['model_path']}")
            print()
    
    def plot_confusion_matrices(self, data):
        """
        Plot confusion matrices for all models.
        
        Args:
            data: Preprocessed data
        """
        print("=" * 50)
        print("CONFUSION MATRICES")
        print("=" * 50)
        
        class_names = data['label_encoder'].classes_
        num_models = len(self.training_results)
        
        fig, axes = plt.subplots(1, num_models, figsize=(6*num_models, 5))
        if num_models == 1:
            axes = [axes]
        
        for i, (model_type, results) in enumerate(self.training_results.items()):
            cm = results['evaluation']['confusion_matrix']
            
            sns.heatmap(
                cm,
                annot=True,
                fmt='d',
                cmap='Blues',
                xticklabels=class_names,
                yticklabels=class_names,
                ax=axes[i]
            )
            axes[i].set_title(f'{model_type.upper()} Confusion Matrix')
            axes[i].set_xlabel('Predicted')
            axes[i].set_ylabel('Actual')
            axes[i].tick_params(axis='x', rotation=45)
            axes[i].tick_params(axis='y', rotation=0)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'confusion_matrices.png'), dpi=300, bbox_inches='tight')
        plt.show()
    
    def generate_report(self, data):
        """
        Generate a comprehensive training report.
        
        Args:
            data: Preprocessed data
        """
        print("=" * 50)
        print("GENERATING REPORT")
        print("=" * 50)
        
        report = {
            'dataset_info': {
                'training_samples': len(data['train_images']),
                'testing_samples': len(data['test_images']),
                'num_classes': len(data['label_encoder'].classes_),
                'classes': data['label_encoder'].classes_.tolist()
            },
            'model_results': {}
        }
        
        for model_type, results in self.training_results.items():
            report['model_results'][model_type] = {
                'test_accuracy': float(results['evaluation']['test_accuracy']),
                'test_loss': float(results['evaluation']['test_loss']),
                'training_time': float(results['training_time']),
                'model_path': results['model_path'],
                'classification_report': results['evaluation']['classification_report']
            }
        
        # Save report
        report_path = os.path.join(self.output_dir, 'training_report.json')
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"Training report saved to: {report_path}")
        
        # Print summary
        print("\nTraining Summary:")
        print("-" * 30)
        print(f"Dataset: {report['dataset_info']['training_samples']} training, {report['dataset_info']['testing_samples']} testing")
        print(f"Classes: {report['dataset_info']['num_classes']}")
        print(f"Classes: {', '.join(report['dataset_info']['classes'][:10])}{'...' if len(report['dataset_info']['classes']) > 10 else ''}")
        
        print("\nBest performing model:")
        best_model = max(report['model_results'].items(), key=lambda x: x[1]['test_accuracy'])
        print(f"  {best_model[0].upper()}: {best_model[1]['test_accuracy']:.4f} accuracy")
    
    def save_best_model(self, data):
        """
        Save the best performing model as the default model.
        
        Args:
            data: Preprocessed data
        """
        if not self.training_results:
            print("No training results available!")
            return
        
        # Find best model
        best_model_type = max(self.training_results.items(), 
                            key=lambda x: x[1]['evaluation']['test_accuracy'])[0]
        
        best_model_path = self.training_results[best_model_type]['model_path']
        
        # Copy best model to default location
        import shutil
        default_model_path = os.path.join(self.output_dir, 'sign_language_model.h5')
        shutil.copy2(best_model_path, default_model_path)
        
        # Copy label encoder
        label_encoder_path = os.path.join(self.output_dir, 'label_encoder.pkl')
        default_label_encoder_path = 'label_encoder.pkl'
        shutil.copy2(label_encoder_path, default_label_encoder_path)
        
        print(f"\nBest model ({best_model_type.upper()}) saved as default model:")
        print(f"  Model: {default_model_path}")
        print(f"  Label Encoder: {default_label_encoder_path}")
    
    def run_complete_training(self, model_types=['cnn', 'hybrid', 'efficientnet']):
        """
        Run the complete training pipeline.
        
        Args:
            model_types: List of model types to train
        """
        print("SIGN LANGUAGE RECOGNITION TRAINING PIPELINE")
        print("=" * 60)
        
        # Step 1: Preprocess data
        data = self.preprocess_data(augment_train=True)
        
        # Step 2: Train models
        self.train_multiple_models(data, model_types)
        
        # Step 3: Compare models
        self.compare_models()
        
        # Step 4: Plot confusion matrices
        self.plot_confusion_matrices(data)
        
        # Step 5: Generate report
        self.generate_report(data)
        
        # Step 6: Save best model
        self.save_best_model(data)
        
        print("\n" + "=" * 60)
        print("TRAINING PIPELINE COMPLETED!")
        print("=" * 60)
        print(f"All outputs saved to: {self.output_dir}")
        print("You can now use the trained model for real-time recognition!")

def main():
    """
    Main function to run the training pipeline.
    """
    # Configuration
    train_path = "Dataset_train/Dataset_train"
    test_path = "Dataset_test/Dataset_test"
    output_dir = "training_outputs"
    
    # Initialize trainer
    trainer = SignLanguageTrainer(train_path, test_path, output_dir)
    
    # Run complete training
    trainer.run_complete_training(model_types=['cnn', 'hybrid', 'efficientnet'])

if __name__ == "__main__":
    main()

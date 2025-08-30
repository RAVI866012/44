#!/usr/bin/env python3
"""
Quick Start Script for Sign Language Recognition System

This script provides an easy way to get started with the sign language recognition system.
It guides users through setup, testing, and basic usage.
"""

import os
import sys
import subprocess
import time

def print_header():
    """Print the system header."""
    print("=" * 60)
    print("🎯 SIGN LANGUAGE RECOGNITION SYSTEM")
    print("=" * 60)
    print("A comprehensive system for real-time sign language recognition")
    print("with support for slow motion detection and multiple model architectures.")
    print("=" * 60)

def check_python_version():
    """Check if Python version is compatible."""
    print("Checking Python version...")
    
    if sys.version_info < (3, 8):
        print("❌ Python 3.8 or higher is required!")
        print(f"Current version: {sys.version}")
        return False
    
    print(f"✅ Python {sys.version_info.major}.{sys.version_info.minor} is compatible")
    return True

def install_dependencies():
    """Install required dependencies."""
    print("\nInstalling dependencies...")
    
    try:
        # Check if requirements.txt exists
        if not os.path.exists('requirements.txt'):
            print("❌ requirements.txt not found!")
            return False
        
        # Install dependencies
        print("Installing packages from requirements.txt...")
        result = subprocess.run([sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt'], 
                              capture_output=True, text=True)
        
        if result.returncode == 0:
            print("✅ Dependencies installed successfully")
            return True
        else:
            print("❌ Failed to install dependencies:")
            print(result.stderr)
            return False
            
    except Exception as e:
        print(f"❌ Error installing dependencies: {e}")
        return False

def check_dataset():
    """Check if dataset is available."""
    print("\nChecking dataset...")
    
    train_path = "Dataset_train/Dataset_train"
    test_path = "Dataset_test/Dataset_test"
    
    if not os.path.exists(train_path):
        print(f"❌ Training dataset not found: {train_path}")
        print("Please ensure your dataset is in the correct structure:")
        print("Dataset_train/Dataset_train/")
        print("Dataset_test/Dataset_test/")
        return False
    
    if not os.path.exists(test_path):
        print(f"❌ Test dataset not found: {test_path}")
        return False
    
    # Count files
    train_files = len([f for f in os.listdir(train_path) if f.endswith('.jpg')])
    test_files = len([f for f in os.listdir(test_path) if f.endswith('.jpg')])
    
    print(f"✅ Dataset found:")
    print(f"   Training: {train_files} images")
    print(f"   Testing: {test_files} images")
    
    return True

def run_tests():
    """Run system tests."""
    print("\nRunning system tests...")
    
    try:
        result = subprocess.run([sys.executable, 'test_system.py'], 
                              capture_output=True, text=True)
        
        if result.returncode == 0:
            print("✅ All tests passed!")
            return True
        else:
            print("❌ Some tests failed:")
            print(result.stdout)
            print(result.stderr)
            return False
            
    except Exception as e:
        print(f"❌ Error running tests: {e}")
        return False

def train_model():
    """Train the model."""
    print("\nTraining model...")
    print("This will take some time depending on your dataset size and hardware.")
    
    try:
        # Run training
        print("Starting training process...")
        result = subprocess.run([sys.executable, 'train_model.py'])
        
        if result.returncode == 0:
            print("✅ Model training completed!")
            return True
        else:
            print("❌ Model training failed!")
            return False
            
    except KeyboardInterrupt:
        print("\n⚠️  Training interrupted by user")
        return False
    except Exception as e:
        print(f"❌ Error during training: {e}")
        return False

def run_demo():
    """Run the demo application."""
    print("\nStarting demo application...")
    
    try:
        # Check if model exists
        if not os.path.exists('sign_language_model.h5'):
            print("❌ Trained model not found!")
            print("Please run training first or download a pre-trained model.")
            return False
        
        if not os.path.exists('label_encoder.pkl'):
            print("❌ Label encoder not found!")
            return False
        
        print("✅ Model files found, starting demo...")
        subprocess.run([sys.executable, 'demo.py'])
        return True
        
    except KeyboardInterrupt:
        print("\n⚠️  Demo interrupted by user")
        return True
    except Exception as e:
        print(f"❌ Error running demo: {e}")
        return False

def show_menu():
    """Show the main menu."""
    print("\n" + "=" * 40)
    print("QUICK START MENU")
    print("=" * 40)
    print("1. Install dependencies")
    print("2. Check dataset")
    print("3. Run system tests")
    print("4. Train model")
    print("5. Run demo")
    print("6. Run real-time recognition")
    print("7. Complete setup (1-5)")
    print("8. Exit")
    print("=" * 40)

def get_user_choice():
    """Get user choice from menu."""
    while True:
        try:
            choice = input("\nEnter your choice (1-8): ").strip()
            if choice in ['1', '2', '3', '4', '5', '6', '7', '8']:
                return choice
            else:
                print("Please enter a number between 1 and 8")
        except KeyboardInterrupt:
            print("\nExiting...")
            return '8'

def complete_setup():
    """Run complete setup process."""
    print("\n🚀 Starting complete setup process...")
    
    steps = [
        ("Installing dependencies", install_dependencies),
        ("Checking dataset", check_dataset),
        ("Running system tests", run_tests),
        ("Training model", train_model),
    ]
    
    for step_name, step_func in steps:
        print(f"\n{'='*20} {step_name} {'='*20}")
        if not step_func():
            print(f"❌ {step_name} failed!")
            print("Please fix the issue and try again.")
            return False
        time.sleep(1)
    
    print("\n🎉 Complete setup finished successfully!")
    print("You can now run the demo or real-time recognition.")
    return True

def main():
    """Main function."""
    print_header()
    
    if not check_python_version():
        sys.exit(1)
    
    while True:
        show_menu()
        choice = get_user_choice()
        
        if choice == '1':
            install_dependencies()
        elif choice == '2':
            check_dataset()
        elif choice == '3':
            run_tests()
        elif choice == '4':
            train_model()
        elif choice == '5':
            run_demo()
        elif choice == '6':
            print("\nStarting real-time recognition...")
            try:
                subprocess.run([sys.executable, 'real_time_recognition.py'])
            except KeyboardInterrupt:
                print("\nReal-time recognition stopped")
        elif choice == '7':
            complete_setup()
        elif choice == '8':
            print("\n👋 Thank you for using the Sign Language Recognition System!")
            break
        
        if choice != '8':
            input("\nPress Enter to continue...")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n👋 Goodbye!")
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        sys.exit(1)

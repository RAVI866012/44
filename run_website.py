#!/usr/bin/env python3
"""
SignBridge Web Interface Startup Script
=======================================

This script starts the SignBridge web interface for sign language communication.
It provides a comprehensive web-based platform for two-way sign language communication.

Features:
- Sign to Text recognition
- Text to Sign synthesis with 3D avatars
- Real-time conversation interface
- WebSocket communication
- Responsive design

Usage:
    python run_website.py [options]

Options:
    --host HOST          Host to bind to (default: 0.0.0.0)
    --port PORT          Port to bind to (default: 5000)
    --debug              Enable debug mode
    --reload             Enable auto-reload
    --ssl                Enable SSL (requires cert.pem and key.pem)
"""

import os
import sys
import argparse
import logging
from pathlib import Path

# Add parent directory to path to import sign language modules
sys.path.append(str(Path(__file__).parent.parent))

def setup_logging():
    """Setup logging configuration"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('web_interface.log')
        ]
    )
    return logging.getLogger(__name__)

def check_dependencies():
    """Check if all required dependencies are installed"""
    required_packages = [
        'flask',
        'flask_socketio',
        'cv2',
        'numpy',
        'tensorflow',
        'mediapipe'
    ]
    
    missing_packages = []
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print("❌ Missing required packages:")
        for package in missing_packages:
            print(f"   - {package}")
        print("\nPlease install missing packages:")
        print("pip install -r requirements.txt")
        return False
    
    print("✅ All dependencies are installed")
    return True

def create_directories():
    """Create necessary directories if they don't exist"""
    directories = [
        'static/uploads',
        'static/avatars',
        'static/models',
        'logs'
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
    
    print("✅ Directories created/verified")

def check_ssl_certificates(ssl_enabled):
    """Check if SSL certificates exist when SSL is enabled"""
    if ssl_enabled:
        cert_file = 'cert.pem'
        key_file = 'key.pem'
        
        if not (Path(cert_file).exists() and Path(key_file).exists()):
            print("❌ SSL enabled but certificates not found")
            print(f"   Please create {cert_file} and {key_file}")
            return False
        
        print("✅ SSL certificates found")
    
    return True

def main():
    """Main function to start the web interface"""
    parser = argparse.ArgumentParser(
        description='Start SignBridge Web Interface',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    parser.add_argument('--host', default='0.0.0.0', help='Host to bind to')
    parser.add_argument('--port', type=int, default=5000, help='Port to bind to')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    parser.add_argument('--reload', action='store_true', help='Enable auto-reload')
    parser.add_argument('--ssl', action='store_true', help='Enable SSL')
    
    args = parser.parse_args()
    
    # Setup logging
    logger = setup_logging()
    logger.info("Starting SignBridge Web Interface...")
    
    # Check dependencies
    if not check_dependencies():
        sys.exit(1)
    
    # Create directories
    create_directories()
    
    # Check SSL certificates if needed
    if not check_ssl_certificates(args.ssl):
        sys.exit(1)
    
    try:
        # Import Flask app
        from app import app, socketio
        
        # Configure app
        app.config['DEBUG'] = args.debug
        
        # SSL configuration
        ssl_context = None
        if args.ssl:
            ssl_context = ('cert.pem', 'key.pem')
        
        # Print startup information
        print("\n" + "="*60)
        print("🎯 SIGNBRIDGE WEB INTERFACE")
        print("="*60)
        print(f"🌐 URL: http{'s' if args.ssl else ''}://{args.host}:{args.port}")
        print(f"🔧 Debug: {'Enabled' if args.debug else 'Disabled'}")
        print(f"🔄 Auto-reload: {'Enabled' if args.reload else 'Disabled'}")
        print(f"🔒 SSL: {'Enabled' if args.ssl else 'Disabled'}")
        print("="*60)
        print("\n📱 Features:")
        print("   • Sign to Text Recognition")
        print("   • Text to Sign Synthesis")
        print("   • Real-time Conversation")
        print("   • 3D Avatar Animations")
        print("   • Voice Input Support")
        print("   • Multi-language Support")
        print("\n🚀 Starting server...")
        print("="*60)
        
        # Start the server
        socketio.run(
            app,
            host=args.host,
            port=args.port,
            debug=args.debug,
            use_reloader=args.reload,
            ssl_context=ssl_context,
            log_output=True
        )
        
    except KeyboardInterrupt:
        print("\n\n🛑 Server stopped by user")
        logger.info("Server stopped by user")
    except Exception as e:
        print(f"\n❌ Error starting server: {e}")
        logger.error(f"Error starting server: {e}")
        sys.exit(1)

if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""
Main script to run the Deepfake Detection System
"""
import os
import sys
import subprocess
import argparse
import logging
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def setup_environment():
    """Set up the environment and check dependencies"""
    logger.info("Setting up environment...")
    
    # Check if required directories exist
    required_dirs = ["models", "data", "processed_data", "logs"]
    for dir_name in required_dirs:
        Path(dir_name).mkdir(exist_ok=True)
        logger.info(f"Created/verified directory: {dir_name}")
    
    # Check if .env file exists
    if not Path(".env").exists():
        logger.warning(".env file not found. Creating from example...")
        if Path(".env.example").exists():
            subprocess.run(["cp", ".env.example", ".env"])
        else:
            logger.warning("No .env.example found. Please create .env file manually.")
    
    logger.info("Environment setup complete!")

def start_mlflow():
    """Start MLflow tracking server"""
    logger.info("Starting MLflow tracking server...")
    try:
        # Start MLflow server in background
        subprocess.Popen([
            "mlflow", "server",
            "--backend-store-uri", "sqlite:///mlflow.db",
            "--default-artifact-root", "./mlruns",
            "--host", "0.0.0.0",
            "--port", "5000"
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        
        logger.info("MLflow server started at http://localhost:5000")
        return True
    except Exception as e:
        logger.error(f"Failed to start MLflow server: {str(e)}")
        return False

def run_streamlit():
    """Run the Streamlit application"""
    logger.info("Starting Streamlit application...")
    try:
        subprocess.run([
            "streamlit", "run", "app.py",
            "--server.port", "8501",
            "--server.address", "0.0.0.0"
        ])
    except KeyboardInterrupt:
        logger.info("Streamlit application stopped by user")
    except Exception as e:
        logger.error(f"Failed to start Streamlit: {str(e)}")

def process_data():
    """Process Kaggle dataset"""
    logger.info("Processing Kaggle dataset...")
    try:
        from src.data.kaggle_processor import KaggleDataProcessor
        
        processor = KaggleDataProcessor()
        
        # Check if dataset exists
        dataset_path = "./data/deep-fake-detection-dfd-entire-original-dataset"
        if not Path(dataset_path).exists():
            logger.error(f"Dataset not found at: {dataset_path}")
            logger.info("Please download the dataset from Kaggle first.")
            return False
        
        # Process the dataset
        stats = processor.process_deepfake_dataset(dataset_path)
        logger.info(f"Dataset processing complete. Stats: {stats}")
        
        # Create DataFrame
        df = processor.create_dataframe()
        logger.info(f"Created dataset DataFrame with {len(df)} images")
        
        return True
    except Exception as e:
        logger.error(f"Data processing failed: {str(e)}")
        return False

def train_model():
    """Train the deepfake detection model"""
    logger.info("Training deepfake detection model...")
    try:
        from src.training.train_model import DeepfakeTrainer
        
        trainer = DeepfakeTrainer()
        
        # Check if processed data exists
        dataset_path = "./processed_data"
        if not Path(dataset_path).exists():
            logger.error("Processed dataset not found. Please run data processing first.")
            return False
        
        # Prepare data and train
        train_loader, val_loader, test_loader = trainer.prepare_data(dataset_path)
        training_results = trainer.train(train_loader, val_loader, num_epochs=5)
        
        # Evaluate
        test_metrics = trainer.evaluate(test_loader)
        logger.info(f"Training complete! Test accuracy: {test_metrics['accuracy']:.4f}")
        
        return True
    except Exception as e:
        logger.error(f"Model training failed: {str(e)}")
        return False

def test_detection():
    """Test the deepfake detection system"""
    logger.info("Testing deepfake detection system...")
    try:
        from src.agents.deepfake_agent import DeepfakeDetectionAgent
        
        # Initialize agent
        agent = DeepfakeDetectionAgent()
        
        # Test with a sample image (you would need to provide a test image)
        test_image_path = "./test_image.jpg"
        if Path(test_image_path).exists():
            result = agent.detect_deepfake(test_image_path)
            logger.info(f"Test detection result: {result}")
            return True
        else:
            logger.warning(f"Test image not found at: {test_image_path}")
            logger.info("Please provide a test image to test the detection system.")
            return False
    except Exception as e:
        logger.error(f"Detection test failed: {str(e)}")
        return False

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description="Deepfake Detection System")
    parser.add_argument("--mode", choices=["app", "data", "train", "test", "setup"], 
                       default="app", help="Mode to run the system in")
    parser.add_argument("--mlflow", action="store_true", help="Start MLflow server")
    parser.add_argument("--port", type=int, default=8501, help="Port for Streamlit app")
    
    args = parser.parse_args()
    
    # Setup environment
    setup_environment()
    
    if args.mode == "setup":
        logger.info("Setup complete!")
        return
    
    # Start MLflow if requested
    if args.mlflow:
        start_mlflow()
    
    if args.mode == "data":
        process_data()
    elif args.mode == "train":
        train_model()
    elif args.mode == "test":
        test_detection()
    elif args.mode == "app":
        run_streamlit()

if __name__ == "__main__":
    main()

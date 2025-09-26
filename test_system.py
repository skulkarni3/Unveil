#!/usr/bin/env python3
"""
Test script for the Deepfake Detection System
"""
import sys
import os
from pathlib import Path
import logging

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_imports():
    """Test if all modules can be imported"""
    logger.info("Testing imports...")
    
    try:
        from src.models.deepfake_detector import DeepfakeDetector
        logger.info("✅ DeepfakeDetector imported successfully")
    except Exception as e:
        logger.error(f"❌ Failed to import DeepfakeDetector: {e}")
        return False
    
    try:
        from src.agents.deepfake_agent import DeepfakeDetectionAgent
        logger.info("✅ DeepfakeDetectionAgent imported successfully")
    except Exception as e:
        logger.error(f"❌ Failed to import DeepfakeDetectionAgent: {e}")
        return False
    
    try:
        from src.mlflow_tracker import MLflowTracker
        logger.info("✅ MLflowTracker imported successfully")
    except Exception as e:
        logger.error(f"❌ Failed to import MLflowTracker: {e}")
        return False
    
    try:
        from src.data.kaggle_processor import KaggleDataProcessor
        logger.info("✅ KaggleDataProcessor imported successfully")
    except Exception as e:
        logger.error(f"❌ Failed to import KaggleDataProcessor: {e}")
        return False
    
    try:
        from src.training.train_model import DeepfakeTrainer
        logger.info("✅ DeepfakeTrainer imported successfully")
    except Exception as e:
        logger.error(f"❌ Failed to import DeepfakeTrainer: {e}")
        return False
    
    return True

def test_model_loading():
    """Test if the model can be loaded"""
    logger.info("Testing model loading...")
    
    try:
        from src.models.deepfake_detector import DeepfakeDetector
        
        # This will download the model if not cached
        detector = DeepfakeDetector()
        logger.info("✅ Model loaded successfully")
        
        # Test basic functionality
        logger.info(f"Model name: {detector.model_name}")
        logger.info(f"Device: {detector.device}")
        logger.info(f"Classes: {detector.id2label}")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Failed to load model: {e}")
        return False

def test_agent_initialization():
    """Test if the agent can be initialized"""
    logger.info("Testing agent initialization...")
    
    try:
        from src.agents.deepfake_agent import DeepfakeDetectionAgent
        
        # Initialize agent (this will also load the model)
        agent = DeepfakeDetectionAgent()
        logger.info("✅ Agent initialized successfully")
        
        # Test graph structure
        logger.info(f"Graph nodes: {list(agent.graph.nodes.keys())}")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Failed to initialize agent: {e}")
        return False

def test_mlflow_tracker():
    """Test MLflow tracker initialization"""
    logger.info("Testing MLflow tracker...")
    
    try:
        from src.mlflow_tracker import MLflowTracker
        
        # Initialize tracker
        tracker = MLflowTracker()
        logger.info("✅ MLflow tracker initialized successfully")
        
        # Test experiment creation
        logger.info(f"Experiment ID: {tracker.experiment_id}")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Failed to initialize MLflow tracker: {e}")
        return False

def test_data_processor():
    """Test data processor initialization"""
    logger.info("Testing data processor...")
    
    try:
        from src.data.kaggle_processor import KaggleDataProcessor
        
        # Initialize processor
        processor = KaggleDataProcessor()
        logger.info("✅ Data processor initialized successfully")
        
        # Check directories
        logger.info(f"Data directory: {processor.data_dir}")
        logger.info(f"Output directory: {processor.output_dir}")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Failed to initialize data processor: {e}")
        return False

def test_config():
    """Test configuration loading"""
    logger.info("Testing configuration...")
    
    try:
        import config
        
        logger.info(f"Model name: {config.MODEL_NAME}")
        logger.info(f"Max image size: {config.MAX_IMAGE_SIZE}")
        logger.info(f"Confidence threshold: {config.CONFIDENCE_THRESHOLD}")
        logger.info(f"MLflow tracking URI: {config.MLFLOW_TRACKING_URI}")
        
        logger.info("✅ Configuration loaded successfully")
        return True
        
    except Exception as e:
        logger.error(f"❌ Failed to load configuration: {e}")
        return False

def create_test_image():
    """Create a simple test image"""
    logger.info("Creating test image...")
    
    try:
        from PIL import Image
        import numpy as np
        
        # Create a simple test image
        test_image = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
        test_image.save("test_image.jpg")
        
        logger.info("✅ Test image created successfully")
        return True
        
    except Exception as e:
        logger.error(f"❌ Failed to create test image: {e}")
        return False

def test_detection_pipeline():
    """Test the complete detection pipeline"""
    logger.info("Testing detection pipeline...")
    
    try:
        from src.agents.deepfake_agent import DeepfakeDetectionAgent
        
        # Create test image if it doesn't exist
        if not Path("test_image.jpg").exists():
            create_test_image()
        
        # Initialize agent
        agent = DeepfakeDetectionAgent()
        
        # Test detection
        result = agent.detect_deepfake("test_image.jpg")
        
        logger.info("✅ Detection pipeline test completed")
        logger.info(f"Result: {result.get('classification', 'Unknown')}")
        logger.info(f"Confidence: {result.get('confidence_score', 0.0):.4f}")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Detection pipeline test failed: {e}")
        return False

def main():
    """Run all tests"""
    logger.info("🧪 Starting Deepfake Detection System Tests")
    logger.info("=" * 50)
    
    tests = [
        ("Configuration", test_config),
        ("Imports", test_imports),
        ("Model Loading", test_model_loading),
        ("Agent Initialization", test_agent_initialization),
        ("MLflow Tracker", test_mlflow_tracker),
        ("Data Processor", test_data_processor),
        ("Detection Pipeline", test_detection_pipeline),
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        logger.info(f"\n🔍 Running {test_name} test...")
        try:
            if test_func():
                passed += 1
                logger.info(f"✅ {test_name} test passed")
            else:
                logger.error(f"❌ {test_name} test failed")
        except Exception as e:
            logger.error(f"❌ {test_name} test failed with exception: {e}")
    
    logger.info("\n" + "=" * 50)
    logger.info(f"🏁 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        logger.info("🎉 All tests passed! System is ready to use.")
        return True
    else:
        logger.error(f"⚠️ {total - passed} tests failed. Please check the errors above.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

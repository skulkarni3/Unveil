#!/usr/bin/env python3
"""
Demo script for the Deepfake Detection System
"""
import sys
import os
from pathlib import Path
import logging
from PIL import Image
import numpy as np

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_sample_images():
    """Create sample images for testing"""
    logger.info("Creating sample images...")
    
    # Create a simple "real" image
    real_image = Image.fromarray(np.random.randint(100, 200, (224, 224, 3), dtype=np.uint8))
    real_image.save("sample_real.jpg")
    
    # Create a simple "fake" image (with different characteristics)
    fake_image = Image.fromarray(np.random.randint(50, 150, (224, 224, 3), dtype=np.uint8))
    fake_image.save("sample_fake.jpg")
    
    logger.info("Sample images created: sample_real.jpg, sample_fake.jpg")

def demo_detection():
    """Demonstrate the deepfake detection system"""
    logger.info("🛡️ Deepfake Detection System Demo")
    logger.info("=" * 50)
    
    try:
        # Import the agent
        from src.agents.deepfake_agent import DeepfakeDetectionAgent
        
        # Create sample images
        create_sample_images()
        
        # Initialize agent (without MLflow for demo)
        logger.info("Initializing deepfake detection agent...")
        agent = DeepfakeDetectionAgent(enable_mlflow=False)
        
        # Test with sample images
        test_images = ["sample_real.jpg", "sample_fake.jpg"]
        
        for image_path in test_images:
            logger.info(f"\n🔍 Analyzing: {image_path}")
            logger.info("-" * 30)
            
            try:
                # Run detection
                result = agent.detect_deepfake(image_path)
                
                # Display results
                classification = result.get("classification", "UNKNOWN")
                confidence = result.get("confidence_score", 0.0)
                risk_level = result.get("risk_level", "unknown")
                
                logger.info(f"📊 Results:")
                logger.info(f"   Classification: {classification}")
                logger.info(f"   Confidence: {confidence:.2%}")
                logger.info(f"   Risk Level: {risk_level}")
                
                # Show facial analysis
                facial_analysis = result.get("facial_analysis", {})
                num_faces = facial_analysis.get("num_faces", 0)
                logger.info(f"   Faces Detected: {num_faces}")
                
                # Show risk factors
                risk_factors = result.get("risk_factors", [])
                if risk_factors:
                    logger.info(f"   Risk Factors: {', '.join(risk_factors)}")
                
                # Show confidence factors
                confidence_factors = result.get("confidence_factors", [])
                if confidence_factors:
                    logger.info(f"   Confidence Factors: {', '.join(confidence_factors)}")
                
            except Exception as e:
                logger.error(f"❌ Error analyzing {image_path}: {str(e)}")
        
        logger.info("\n✅ Demo completed successfully!")
        
    except Exception as e:
        logger.error(f"❌ Demo failed: {str(e)}")
        return False
    
    return True

def demo_model_only():
    """Demo using just the model without the full agent"""
    logger.info("🤖 Model-Only Demo")
    logger.info("=" * 30)
    
    try:
        from src.models.deepfake_detector import DeepfakeDetector
        
        # Initialize detector
        logger.info("Loading deepfake detection model...")
        detector = DeepfakeDetector()
        
        # Create sample image
        create_sample_images()
        
        # Test prediction
        logger.info("Testing prediction on sample image...")
        result = detector.predict("sample_real.jpg")
        
        logger.info(f"📊 Model Results:")
        logger.info(f"   Predicted Class: {result.get('predicted_class', 'Unknown')}")
        logger.info(f"   Confidence: {result.get('confidence', 0.0):.2%}")
        logger.info(f"   Is Deepfake: {result.get('is_deepfake', False)}")
        
        # Show class probabilities
        class_probs = result.get("class_probabilities", {})
        logger.info(f"   Class Probabilities:")
        for class_name, prob in class_probs.items():
            logger.info(f"     {class_name}: {prob:.2%}")
        
        logger.info("✅ Model demo completed!")
        
    except Exception as e:
        logger.error(f"❌ Model demo failed: {str(e)}")
        return False
    
    return True

def main():
    """Main demo function"""
    print("🛡️ Deepfake Detection System Demo")
    print("=" * 50)
    print("This demo showcases the AI-powered deepfake detection system")
    print("using the Observe-Think-Act pipeline with LangGraph.")
    print()
    
    # Choose demo type
    print("Choose demo type:")
    print("1. Full Agent Demo (Observe-Think-Act pipeline)")
    print("2. Model-Only Demo (Direct model prediction)")
    print("3. Both")
    
    choice = input("\nEnter your choice (1-3): ").strip()
    
    success = True
    
    if choice in ["1", "3"]:
        success &= demo_detection()
    
    if choice in ["2", "3"]:
        success &= demo_model_only()
    
    if choice not in ["1", "2", "3"]:
        print("Invalid choice. Running full demo...")
        success = demo_detection()
    
    # Cleanup
    for file in ["sample_real.jpg", "sample_fake.jpg"]:
        if os.path.exists(file):
            os.remove(file)
    
    if success:
        print("\n🎉 Demo completed successfully!")
        print("\nTo run the full Streamlit application:")
        print("  python run_app.py --mode app")
        print("\nTo start with MLflow tracking:")
        print("  python run_app.py --mode app --mlflow")
    else:
        print("\n❌ Demo encountered errors. Please check the logs above.")
        sys.exit(1)

if __name__ == "__main__":
    main()

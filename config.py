"""
Configuration settings for the Deepfake Detection System
"""
import os
from dotenv import load_dotenv

load_dotenv()

# Model Configuration
MODEL_NAME = "prithivMLmods/deepfake-detector-model-v1"
MODEL_CACHE_DIR = "./models"
MAX_IMAGE_SIZE = (224, 224)
CONFIDENCE_THRESHOLD = 0.5

# MLflow Configuration
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "deepfake_detection")

# API Configuration
HUGGINGFACE_API_TOKEN = os.getenv("HUGGINGFACE_API_TOKEN")
KAGGLE_USERNAME = os.getenv("KAGGLE_USERNAME")
KAGGLE_KEY = os.getenv("KAGGLE_KEY")

# File Upload Configuration
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB
ALLOWED_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.mp4', '.avi', '.mov'}

# Streamlit Configuration
PAGE_TITLE = "Deepfake Detection System"
PAGE_ICON = "🛡️"
LAYOUT = "wide"

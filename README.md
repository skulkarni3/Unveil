# 🛡️ Deepfake Detection System

AI-powered real-time detection of manipulated images and videos using advanced machine learning and LangGraph agents.

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Application

```bash
streamlit run app.py
```

The application will be available at `http://localhost:8501`

## 📋 What You Get

- **🔍 Single Image Analysis**: Upload and analyze individual images
- **📊 Batch Processing**: Analyze multiple files at once
- **📈 Performance Dashboard**: View model metrics and MLflow experiments
- **🤖 AI Agent Pipeline**: Advanced Observe-Think-Act-Validate workflow
- **⚡ Real-time Detection**: Fast processing with confidence scoring

## 🏗️ Core Components

### Essential Files
- `app.py` - Main Streamlit web application
- `config.py` - Configuration settings
- `run_app.py` - Application launcher
- `requirements.txt` - Python dependencies
- `src/` - Core system modules
  - `agents/deepfake_agent.py` - LangGraph AI agent
  - `models/deepfake_detector.py` - ML model wrapper
  - `mlflow_tracker.py` - Experiment tracking
  - `data/kaggle_processor.py` - Data processing
  - `training/train_model.py` - Model training

### Model Files
- `models/` - Pre-trained and fine-tuned models
- `mlruns/` - MLflow experiment tracking data

## 🎯 Usage

### Single Image Detection
1. Open the Streamlit app
2. Upload an image (JPG, PNG, BMP, TIFF)
3. Click "Analyze for Deepfake"
4. View detailed results with confidence scores

### Batch Analysis
1. Go to "Batch Analysis" tab
2. Upload multiple files
3. Click "Analyze All Files"
4. View summary statistics and visualizations

### Model Performance
1. Go to "Model Performance" tab
2. View real-time metrics and MLflow experiments
3. Access MLflow UI at `http://localhost:5000`

## 📊 MLflow Integration

The system includes MLflow for experiment tracking:

- **Performance Monitoring**: Track accuracy, precision, recall, F1-score
- **Experiment Comparison**: Compare different model configurations
- **Model Versioning**: Keep track of model iterations
- **Visualization**: Training curves and metrics over time

### Start MLflow Server (Optional)
```bash
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns --host 0.0.0.0 --port 5000
```

## 🔧 Configuration

Key settings in `config.py`:
- `MODEL_NAME`: Hugging Face model to use
- `MAX_FILE_SIZE`: Maximum upload size (10MB)
- `MLFLOW_TRACKING_URI`: MLflow server URL
- `CONFIDENCE_THRESHOLD`: Detection threshold (0.5)

## 🧪 Model Training (Optional)

### Fine-tune on Custom Data
```bash
python fast_train_mps_optimized.py
```

This will:
- Process Kaggle deepfake dataset
- Fine-tune the model using MPS acceleration
- Save the best model to `models/kaggle_fine_tuned/`

## 📁 File Structure

```
├── app.py                          # Main Streamlit app
├── config.py                       # Configuration
├── run_app.py                      # App launcher
├── requirements.txt                # Dependencies
├── fast_train_mps_optimized.py     # Training script
├── process_kaggle_dataset_optimized.py  # Data processor
├── src/                           # Core modules
│   ├── agents/
│   │   └── deepfake_agent.py      # LangGraph agent
│   ├── models/
│   │   └── deepfake_detector.py   # ML model
│   ├── mlflow_tracker.py          # Experiment tracking
│   ├── data/
│   │   └── kaggle_processor.py    # Data processing
│   └── training/
│       └── train_model.py         # Training pipeline
├── models/                        # Model storage
│   ├── kaggle_fine_tuned/         # Fine-tuned model
│   └── models--prithivMLmods--deepfake-detector-model-v1/  # Pre-trained
└── mlruns/                        # MLflow experiments
```

## 🎯 Features

- **Real-time Detection**: Fast analysis of images and videos
- **Confidence Scoring**: Detailed confidence metrics
- **Risk Assessment**: Identifies potential issues
- **Batch Processing**: Handle multiple files efficiently
- **MLflow Tracking**: Professional experiment management
- **Modern UI**: Clean, intuitive Streamlit interface

## 🔍 Supported Formats

- **Images**: JPG, JPEG, PNG, BMP, TIFF
- **Videos**: MP4, AVI, MOV
- **Max Size**: 10MB per file

## 🚀 Performance

- **Model**: `prithivMLmods/deepfake-detector-model-v1`
- **Accuracy**: ~94% on test datasets
- **Speed**: Real-time processing
- **GPU Support**: MPS (Mac) and CUDA acceleration

## 📞 Support

For issues or questions, check the application logs or MLflow experiments for detailed information.

---

**Ready to detect deepfakes? Run `streamlit run app.py` and start analyzing!** 🚀
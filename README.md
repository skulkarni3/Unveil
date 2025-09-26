# 🛡️ Deepfake Detection System

An AI-powered system for real-time detection of manipulated images and videos using advanced machine learning and the Observe-Think-Act (OTA) pipeline.

## 🌟 Features

- **Real-time Detection**: Analyze images and videos for deepfake content
- **Advanced AI Pipeline**: Uses LangGraph with Observe-Think-Act methodology
- **Pre-trained Models**: Leverages Hugging Face deepfake detection models
- **MLflow Integration**: Track model performance and experiments
- **User-friendly UI**: Streamlit-based web interface
- **Batch Processing**: Analyze multiple files simultaneously
- **Comprehensive Analysis**: Detailed facial feature analysis and risk assessment

## 🏗️ Architecture

The system implements a sophisticated Observe-Think-Act pipeline:

1. **OBSERVE**: Analyze input media and extract facial features
2. **THINK**: Analyze observations and plan detection strategy
3. **ACT**: Execute deepfake detection and generate results
4. **VALIDATE**: Validate results and prepare final output

## 🛠️ Tech Stack

- **UI**: Streamlit
- **Agent Framework**: LangGraph
- **ML Model**: Hugging Face Transformers
- **Model Tracking**: MLflow
- **Data Processing**: Pandas, OpenCV, PIL
- **Visualization**: Plotly, Matplotlib

## 📋 Prerequisites

- Python 3.8+
- CUDA-compatible GPU (recommended)
- 8GB+ RAM
- 10GB+ free disk space

## 🚀 Quick Start

### 1. Clone and Setup

```bash
git clone <repository-url>
cd Unveil
pip install -r requirements.txt
```

### 2. Environment Configuration

Create a `.env` file with your API keys:

```bash
# Hugging Face API Token (optional)
HUGGINGFACE_API_TOKEN=your_token_here

# MLflow Configuration
MLFLOW_TRACKING_URI=http://localhost:5000
MLFLOW_EXPERIMENT_NAME=deepfake_detection

# Kaggle API (for downloading datasets)
KAGGLE_USERNAME=your_username
KAGGLE_KEY=your_key
```

### 3. Run the Application

```bash
# Start the Streamlit app
python run_app.py --mode app

# Or with MLflow tracking
python run_app.py --mode app --mlflow
```

The application will be available at `http://localhost:8501`

## 📊 Data Processing

### Download Kaggle Dataset

1. Get your Kaggle API credentials from [Kaggle Account Settings](https://www.kaggle.com/account)
2. Download the dataset:

```bash
# Process the dataset
python run_app.py --mode data
```

### Supported Datasets

- [Deep Fake Detection Dataset](https://www.kaggle.com/datasets/sanikatiwarekar/deep-fake-detection-dfd-entire-original-dataset)
- [Deep Fake Detection on Images and Videos](https://www.kaggle.com/code/krooz0/deep-fake-detection-on-images-and-videos)

## 🎯 Model Training

### Fine-tune the Model

```bash
# Train the model with your data
python run_app.py --mode train
```

### Training Configuration

The training script supports:
- Custom learning rates
- Data augmentation
- Early stopping
- Model checkpointing
- MLflow experiment tracking

## 🔍 Usage

### Single Image Analysis

1. Open the Streamlit app
2. Upload an image file
3. Click "Analyze for Deepfake"
4. View detailed results including:
   - Classification (Real/Fake)
   - Confidence score
   - Risk assessment
   - Facial analysis
   - Processing pipeline steps

### Batch Analysis

1. Go to the "Batch Analysis" tab
2. Upload multiple files
3. Click "Analyze All Files"
4. View summary statistics and visualizations

### Model Performance

1. Go to the "Model Performance" tab
2. View MLflow tracking metrics
3. Analyze model performance over time

## 📈 MLflow Integration

### Start MLflow Server

```bash
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns --host 0.0.0.0 --port 5000
```

### View Experiments

Access the MLflow UI at `http://localhost:5000` to:
- Track experiments
- Compare model performance
- View training metrics
- Download trained models

## 🧪 Testing

### Test the Detection System

```bash
# Test with sample images
python run_app.py --mode test
```

### Unit Tests

```bash
# Run unit tests (if available)
python -m pytest tests/
```

## 📁 Project Structure

```
Unveil/
├── app.py                          # Streamlit application
├── run_app.py                      # Main runner script
├── config.py                       # Configuration settings
├── requirements.txt                # Python dependencies
├── README.md                       # This file
├── src/
│   ├── agents/
│   │   ├── deepfake_agent.py      # LangGraph agent implementation
│   │   └── __init__.py
│   ├── models/
│   │   ├── deepfake_detector.py   # Model wrapper
│   │   └── __init__.py
│   ├── data/
│   │   ├── kaggle_processor.py    # Data processing utilities
│   │   └── __init__.py
│   ├── training/
│   │   ├── train_model.py         # Training script
│   │   └── __init__.py
│   ├── mlflow_tracker.py          # MLflow integration
│   └── __init__.py
├── data/                          # Raw datasets
├── processed_data/                # Processed datasets
├── models/                        # Trained models
└── logs/                          # Log files
```

## 🔧 Configuration

### Model Settings

Edit `config.py` to customize:
- Model name and cache directory
- Image size and confidence thresholds
- File upload limits
- MLflow settings

### Streamlit Settings

The app supports:
- Custom page titles and icons
- File size limits
- Supported file formats
- UI layout options

## 🚨 Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   - Reduce batch size in training
   - Use CPU-only mode
   - Process smaller images

2. **Model Loading Errors**
   - Check internet connection
   - Verify Hugging Face model name
   - Clear model cache

3. **MLflow Connection Issues**
   - Ensure MLflow server is running
   - Check port availability
   - Verify tracking URI

### Performance Optimization

- Use GPU acceleration when available
- Enable model caching
- Optimize image preprocessing
- Use batch processing for multiple files

## 📚 API Reference

### DeepfakeDetectionAgent

```python
from src.agents.deepfake_agent import DeepfakeDetectionAgent

agent = DeepfakeDetectionAgent()
result = agent.detect_deepfake("path/to/image.jpg")
```

### DeepfakeDetector

```python
from src.models.deepfake_detector import DeepfakeDetector

detector = DeepfakeDetector()
result = detector.predict("path/to/image.jpg")
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- [Hugging Face](https://huggingface.co/) for pre-trained models
- [Kaggle](https://www.kaggle.com/) for datasets
- [LangGraph](https://github.com/langchain-ai/langgraph) for agent framework
- [MLflow](https://mlflow.org/) for experiment tracking
- [Streamlit](https://streamlit.io/) for the web interface

## 📞 Support

For questions and support:
- Create an issue on GitHub
- Check the troubleshooting section
- Review the documentation

---

**⚠️ Disclaimer**: This system is for educational and research purposes. Always verify results with additional methods and consider the limitations of AI-based detection systems.

"""
Streamlit UI for Deepfake Detection System
"""
import streamlit as st
import os
import tempfile
import time
from datetime import datetime
import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image
import numpy as np

# Import our custom modules
from src.agents.deepfake_agent import DeepfakeDetectionAgent
from config import PAGE_TITLE, PAGE_ICON, LAYOUT, MAX_FILE_SIZE, ALLOWED_EXTENSIONS

# Configure Streamlit page
st.set_page_config(
    page_title=PAGE_TITLE,
    page_icon=PAGE_ICON,
    layout=LAYOUT,
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #2c3e50;
        margin-bottom: 1rem;
    }
    .result-box {
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .deepfake-result {
        background-color: #ffebee;
        border-left: 5px solid #f44336;
    }
    .real-result {
        background-color: #e8f5e8;
        border-left: 5px solid #4caf50;
    }
    .confidence-bar {
        height: 20px;
        background: linear-gradient(90deg, #4caf50 0%, #ffeb3b 50%, #f44336 100%);
        border-radius: 10px;
        margin: 0.5rem 0;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #dee2e6;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_agent():
    """Load the deepfake detection agent (cached)"""
    try:
        agent = DeepfakeDetectionAgent()
        return agent
    except Exception as e:
        st.error(f"Error loading agent: {str(e)}")
        return None

def validate_file(file):
    """Validate uploaded file"""
    if file is None:
        return False, "No file uploaded"
    
    # Check file size
    if file.size > MAX_FILE_SIZE:
        return False, f"File too large. Maximum size: {MAX_FILE_SIZE / (1024*1024):.1f}MB"
    
    # Check file extension
    file_ext = os.path.splitext(file.name)[1].lower()
    if file_ext not in ALLOWED_EXTENSIONS:
        return False, f"Unsupported file type. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
    
    return True, "File valid"

def display_detection_result(result):
    """Display detection result with visualizations"""
    if not result or result.get("error"):
        st.error(f"Detection failed: {result.get('error', 'Unknown error')}")
        return
    
    classification = result.get("classification", "UNKNOWN")
    confidence = result.get("confidence_score", 0.0)
    risk_level = result.get("risk_level", "unknown")
    
    # Main result display
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Classification", classification)
    
    with col2:
        st.metric("Confidence", f"{confidence:.2%}")
    
    with col3:
        st.metric("Risk Level", risk_level.title())
    
    # Confidence visualization
    st.subheader("Confidence Score")
    confidence_color = "red" if classification == "DEEPFAKE" else "green"
    
    fig = go.Figure(go.Indicator(
        mode = "gauge+number+delta",
        value = confidence * 100,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Confidence (%)"},
        delta = {'reference': 50},
        gauge = {
            'axis': {'range': [None, 100]},
            'bar': {'color': confidence_color},
            'steps': [
                {'range': [0, 30], 'color': "lightgray"},
                {'range': [30, 70], 'color': "yellow"},
                {'range': [70, 100], 'color': "lightgreen"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 50
            }
        }
    ))
    
    fig.update_layout(height=300)
    st.plotly_chart(fig, use_container_width=True)
    
    # Detailed analysis
    with st.expander("Detailed Analysis", expanded=False):
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Facial Analysis")
            facial_analysis = result.get("facial_analysis", {})
            st.write(f"**Number of faces detected:** {facial_analysis.get('num_faces', 0)}")
            st.write(f"**Has faces:** {facial_analysis.get('has_faces', False)}")
            
            if facial_analysis.get("face_regions"):
                st.write("**Face regions:**")
                for i, region in enumerate(facial_analysis["face_regions"]):
                    st.write(f"  Face {i+1}: {region}")
        
        with col2:
            st.subheader("Image Analysis")
            image_analysis = result.get("image_analysis", {})
            if image_analysis:
                st.write(f"**Mean brightness:** {image_analysis.get('mean_brightness', 0):.2f}")
                st.write(f"**Brightness std:** {image_analysis.get('std_brightness', 0):.2f}")
                st.write(f"**Aspect ratio:** {image_analysis.get('aspect_ratio', 0):.2f}")
                st.write(f"**Color channels:** {image_analysis.get('color_channels', 0)}")
        
        # Risk factors
        st.subheader("Risk Assessment")
        risk_factors = result.get("risk_factors", [])
        confidence_factors = result.get("confidence_factors", [])
        
        if risk_factors:
            st.write("**Risk Factors:**")
            for factor in risk_factors:
                st.write(f"⚠️ {factor.replace('_', ' ').title()}")
        
        if confidence_factors:
            st.write("**Confidence Factors:**")
            for factor in confidence_factors:
                st.write(f"✅ {factor.replace('_', ' ').title()}")
        
        # Model information
        st.subheader("Model Information")
        model_info = result.get("model_info", {})
        st.write(f"**Model:** {model_info.get('model_name', 'Unknown')}")
        st.write(f"**Original prediction:** {model_info.get('original_prediction', 'Unknown')}")
        st.write(f"**Original confidence:** {model_info.get('original_confidence', 0.0):.2%}")

def display_processing_pipeline(result):
    """Display the OTA pipeline processing steps"""
    st.subheader("Processing Pipeline")
    
    steps = ["OBSERVE", "THINK", "ACT", "VALIDATE"]
    status = ["completed"] * len(steps)
    
    # Create a visual representation of the pipeline
    for i, step in enumerate(steps):
        col1, col2, col3 = st.columns([1, 3, 1])
        
        with col1:
            if i > 0:
                st.write("→")
        
        with col2:
            st.markdown(f"**{step}**")
            if step == "OBSERVE":
                st.write("Analyze input media and extract features")
            elif step == "THINK":
                st.write("Analyze observations and plan detection strategy")
            elif step == "ACT":
                st.write("Execute deepfake detection and generate results")
            elif step == "VALIDATE":
                st.write("Validate results and prepare final output")
        
        with col3:
            st.success("✅")

def main():
    """Main Streamlit application"""
    
    # Header
    st.markdown('<h1 class="main-header">🛡️ Deepfake Detection System</h1>', unsafe_allow_html=True)
    st.markdown("""
    <div style="text-align: center; margin-bottom: 2rem;">
        <p style="font-size: 1.2rem; color: #666;">
            AI-powered real-time detection of manipulated images and videos using advanced machine learning
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("🔧 Settings")
        
        # Model information
        st.subheader("Model Information")
        st.info("Using Hugging Face model: prithivMLmods/deepfake-detector-model-v1")
        
        # File upload settings
        st.subheader("Upload Settings")
        st.write(f"**Max file size:** {MAX_FILE_SIZE / (1024*1024):.1f}MB")
        st.write(f"**Supported formats:** {', '.join(ALLOWED_EXTENSIONS)}")
        
        # MLflow tracking
        st.subheader("MLflow Tracking")
        if st.checkbox("Enable MLflow tracking", value=True):
            st.success("✅ Tracking enabled")
        else:
            st.warning("⚠️ Tracking disabled")
    
    # Main content
    tab1, tab2, tab3 = st.tabs(["🔍 Single Detection", "📊 Batch Analysis", "📈 Model Performance"])
    
    with tab1:
        st.subheader("Upload Media for Analysis")
        
        # File upload
        uploaded_file = st.file_uploader(
            "Choose an image or video file",
            type=['jpg', 'jpeg', 'png', 'bmp', 'tiff', 'mp4', 'avi', 'mov'],
            help="Upload an image or video file to analyze for deepfake detection"
        )
        
        if uploaded_file is not None:
            # Validate file
            is_valid, message = validate_file(uploaded_file)
            
            if is_valid:
                # Display uploaded file
                col1, col2 = st.columns([1, 1])
                
                with col1:
                    st.subheader("Uploaded File")
                    if uploaded_file.type.startswith('image/'):
                        image = Image.open(uploaded_file)
                        st.image(image, caption=uploaded_file.name, use_column_width=True)
                    else:
                        st.video(uploaded_file)
                    
                    st.write(f"**File name:** {uploaded_file.name}")
                    st.write(f"**File size:** {uploaded_file.size / (1024*1024):.2f}MB")
                    st.write(f"**File type:** {uploaded_file.type}")
                
                with col2:
                    st.subheader("Analysis")
                    
                    # Analyze button
                    if st.button("🔍 Analyze for Deepfake", type="primary"):
                        # Load agent
                        agent = load_agent()
                        
                        if agent:
                            # Save uploaded file temporarily
                            with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp_file:
                                tmp_file.write(uploaded_file.getvalue())
                                tmp_path = tmp_file.name
                            
                            try:
                                # Show progress
                                progress_bar = st.progress(0)
                                status_text = st.empty()
                                
                                # Simulate processing steps
                                steps = ["Loading model...", "Analyzing image...", "Processing features...", "Generating results..."]
                                
                                for i, step in enumerate(steps):
                                    status_text.text(step)
                                    progress_bar.progress((i + 1) / len(steps))
                                    time.sleep(0.5)
                                
                                # Perform detection
                                status_text.text("Running deepfake detection...")
                                result = agent.detect_deepfake(
                                    media_path=tmp_path,
                                    media_type="image" if uploaded_file.type.startswith('image/') else "video",
                                    file_size=uploaded_file.size
                                )
                                
                                progress_bar.progress(1.0)
                                status_text.text("Analysis complete!")
                                
                                # Display results
                                st.subheader("Detection Results")
                                display_detection_result(result)
                                
                                # Display processing pipeline
                                display_processing_pipeline(result)
                                
                                # Download results
                                st.subheader("Download Results")
                                result_json = json.dumps(result, indent=2)
                                st.download_button(
                                    label="📥 Download Results (JSON)",
                                    data=result_json,
                                    file_name=f"deepfake_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                                    mime="application/json"
                                )
                                
                            except Exception as e:
                                st.error(f"Error during analysis: {str(e)}")
                            
                            finally:
                                # Clean up temporary file
                                if os.path.exists(tmp_path):
                                    os.unlink(tmp_path)
                        else:
                            st.error("Failed to load detection agent")
            else:
                st.error(f"❌ {message}")
    
    with tab2:
        st.subheader("Batch Analysis")
        st.info("Upload multiple files for batch analysis")
        
        # Multiple file upload
        uploaded_files = st.file_uploader(
            "Choose multiple files",
            type=['jpg', 'jpeg', 'png', 'bmp', 'tiff', 'mp4', 'avi', 'mov'],
            accept_multiple_files=True,
            help="Upload multiple files for batch deepfake detection"
        )
        
        if uploaded_files:
            st.write(f"**Files uploaded:** {len(uploaded_files)}")
            
            if st.button("🔍 Analyze All Files", type="primary"):
                agent = load_agent()
                
                if agent:
                    # Process files
                    results = []
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    for i, file in enumerate(uploaded_files):
                        status_text.text(f"Processing {file.name}...")
                        
                        # Save file temporarily
                        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(file.name)[1]) as tmp_file:
                            tmp_file.write(file.getvalue())
                            tmp_path = tmp_file.name
                        
                        try:
                            result = agent.detect_deepfake(
                                media_path=tmp_path,
                                media_type="image" if file.type.startswith('image/') else "video",
                                file_size=file.size
                            )
                            result["filename"] = file.name
                            results.append(result)
                            
                        except Exception as e:
                            results.append({
                                "filename": file.name,
                                "error": str(e),
                                "classification": "ERROR"
                            })
                        
                        finally:
                            if os.path.exists(tmp_path):
                                os.unlink(tmp_path)
                        
                        progress_bar.progress((i + 1) / len(uploaded_files))
                    
                    status_text.text("Batch analysis complete!")
                    
                    # Display results
                    st.subheader("Batch Analysis Results")
                    
                    # Create results DataFrame
                    df_data = []
                    for result in results:
                        df_data.append({
                            "Filename": result.get("filename", "Unknown"),
                            "Classification": result.get("classification", "ERROR"),
                            "Confidence": result.get("confidence_score", 0.0),
                            "Risk Level": result.get("risk_level", "unknown"),
                            "Faces Detected": result.get("facial_analysis", {}).get("num_faces", 0)
                        })
                    
                    df = pd.DataFrame(df_data)
                    st.dataframe(df, use_container_width=True)
                    
                    # Summary statistics
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.metric("Total Files", len(results))
                    
                    with col2:
                        deepfake_count = sum(1 for r in results if r.get("classification") == "DEEPFAKE")
                        st.metric("Deepfakes Detected", deepfake_count)
                    
                    with col3:
                        real_count = sum(1 for r in results if r.get("classification") == "REAL")
                        st.metric("Real Images", real_count)
                    
                    with col4:
                        error_count = sum(1 for r in results if r.get("classification") == "ERROR")
                        st.metric("Errors", error_count)
                    
                    # Visualization
                    if len(results) > 1:
                        st.subheader("Analysis Visualization")
                        
                        # Classification distribution
                        classification_counts = df["Classification"].value_counts()
                        fig = px.pie(
                            values=classification_counts.values,
                            names=classification_counts.index,
                            title="Classification Distribution"
                        )
                        st.plotly_chart(fig, use_container_width=True)
                        
                        # Confidence distribution
                        fig = px.histogram(
                            df[df["Confidence"] > 0],
                            x="Confidence",
                            title="Confidence Score Distribution",
                            nbins=20
                        )
                        st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        st.subheader("Model Performance & Analytics")
        st.info("View model performance metrics and analytics")
        
        # Placeholder for MLflow integration
        st.subheader("MLflow Tracking")
        st.write("Connect to MLflow UI to view detailed metrics and model performance.")
        st.write("**MLflow UI URL:** http://localhost:5000")
        
        # Sample performance metrics
        st.subheader("Sample Performance Metrics")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Model Accuracy", "94.2%")
            st.metric("Precision", "92.8%")
        
        with col2:
            st.metric("Recall", "95.1%")
            st.metric("F1 Score", "93.9%")
        
        # Performance over time (sample data)
        st.subheader("Performance Over Time")
        dates = pd.date_range(start='2024-01-01', end='2024-01-31', freq='D')
        accuracy_data = np.random.normal(0.94, 0.02, len(dates))
        
        df_performance = pd.DataFrame({
            'Date': dates,
            'Accuracy': accuracy_data
        })
        
        fig = px.line(df_performance, x='Date', y='Accuracy', title='Model Accuracy Over Time')
        st.plotly_chart(fig, use_container_width=True)

if __name__ == "__main__":
    main()

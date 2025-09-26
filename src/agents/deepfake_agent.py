"""
LangGraph Agent for Deepfake Detection with Observe-Think-Act pipeline
"""
from typing import Dict, Any, List, Optional, TypedDict, Annotated
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.tools import tool
import logging
import json
from datetime import datetime
import numpy as np
from PIL import Image
import cv2

from ..models.deepfake_detector import DeepfakeDetector
from ..mlflow_tracker import MLflowTracker
from config import CONFIDENCE_THRESHOLD

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AgentState(TypedDict):
    """State for the deepfake detection agent"""
    messages: Annotated[List[BaseMessage], "List of messages in the conversation"]
    input_data: Dict[str, Any]  # Input image/video data
    observations: Dict[str, Any]  # Observations from the OBSERVE step
    analysis: Dict[str, Any]  # Analysis from the THINK step
    actions: Dict[str, Any]  # Actions from the ACT step
    final_result: Dict[str, Any]  # Final detection result
    confidence_score: float  # Overall confidence score
    is_deepfake: bool  # Final deepfake classification
    metadata: Dict[str, Any]  # Additional metadata

class DeepfakeDetectionAgent:
    """
    LangGraph agent implementing Observe-Think-Act pipeline for deepfake detection
    """
    
    def __init__(self, model_name: str = "prithivMLmods/deepfake-detector-model-v1", 
                 enable_mlflow: bool = False):
        """
        Initialize the deepfake detection agent
        
        Args:
            model_name: Hugging Face model name for deepfake detection
            enable_mlflow: Whether to enable MLflow tracking
        """
        self.detector = DeepfakeDetector(model_name=model_name)
        self.mlflow_tracker = MLflowTracker(enable_tracking=enable_mlflow)
        self.graph = self._build_graph()
        
        logger.info("Deepfake Detection Agent initialized")
    
    def _build_graph(self) -> StateGraph:
        """
        Build the LangGraph workflow
        
        Returns:
            Configured StateGraph
        """
        # Create the state graph
        workflow = StateGraph(AgentState)
        
        # Add nodes for each step in the OTA pipeline
        workflow.add_node("observe", self._observe_node)
        workflow.add_node("think", self._think_node)
        workflow.add_node("act", self._act_node)
        workflow.add_node("validate", self._validate_node)
        
        # Define the workflow edges
        workflow.set_entry_point("observe")
        workflow.add_edge("observe", "think")
        workflow.add_edge("think", "act")
        workflow.add_edge("act", "validate")
        workflow.add_edge("validate", END)
        
        return workflow.compile()
    
    def _observe_node(self, state: AgentState) -> AgentState:
        """
        OBSERVE: Analyze input media and extract features
        
        Args:
            state: Current agent state
            
        Returns:
            Updated state with observations
        """
        logger.info("OBSERVE: Analyzing input media...")
        
        try:
            input_data = state.get("input_data", {})
            media_path = input_data.get("media_path")
            media_type = input_data.get("media_type", "image")
            
            observations = {
                "timestamp": datetime.now().isoformat(),
                "media_type": media_type,
                "media_path": media_path,
                "file_size": input_data.get("file_size", 0),
                "processing_start": datetime.now().isoformat()
            }
            
            # Extract facial features
            facial_features = self.detector.extract_facial_features(media_path)
            observations["facial_features"] = facial_features
            
            # Basic image analysis
            if media_type == "image":
                image = Image.open(media_path)
                observations["image_properties"] = {
                    "size": image.size,
                    "mode": image.mode,
                    "format": image.format,
                    "has_transparency": image.mode in ('RGBA', 'LA') or 'transparency' in image.info
                }
                
                # Convert to numpy for additional analysis
                img_array = np.array(image)
                observations["image_analysis"] = {
                    "mean_brightness": np.mean(img_array),
                    "std_brightness": np.std(img_array),
                    "color_channels": img_array.shape[2] if len(img_array.shape) == 3 else 1,
                    "aspect_ratio": img_array.shape[1] / img_array.shape[0]
                }
            
            # Log observations
            logger.info(f"OBSERVE: Found {facial_features.get('num_faces', 0)} faces")
            logger.info(f"OBSERVE: Image properties: {observations.get('image_properties', {})}")
            
            # Update state
            state["observations"] = observations
            state["messages"].append(AIMessage(content=f"OBSERVE: Analyzed media with {facial_features.get('num_faces', 0)} faces detected"))
            
            return state
            
        except Exception as e:
            logger.error(f"OBSERVE error: {str(e)}")
            state["observations"] = {"error": str(e), "timestamp": datetime.now().isoformat()}
            state["messages"].append(AIMessage(content=f"OBSERVE: Error analyzing media - {str(e)}"))
            return state
    
    def _think_node(self, state: AgentState) -> AgentState:
        """
        THINK: Analyze observations and plan detection strategy
        
        Args:
            state: Current agent state
            
        Returns:
            Updated state with analysis
        """
        logger.info("THINK: Analyzing observations and planning detection...")
        
        try:
            observations = state.get("observations", {})
            facial_features = observations.get("facial_features", {})
            image_properties = observations.get("image_properties", {})
            image_analysis = observations.get("image_analysis", {})
            
            analysis = {
                "timestamp": datetime.now().isoformat(),
                "analysis_strategy": "comprehensive_deepfake_detection",
                "risk_factors": [],
                "confidence_factors": [],
                "detection_approach": "multi_feature_analysis"
            }
            
            # Analyze facial features
            num_faces = facial_features.get("num_faces", 0)
            if num_faces == 0:
                analysis["risk_factors"].append("no_faces_detected")
                analysis["confidence_factors"].append("low_confidence_no_faces")
            elif num_faces > 1:
                analysis["risk_factors"].append("multiple_faces_detected")
                analysis["confidence_factors"].append("medium_confidence_multiple_faces")
            else:
                analysis["confidence_factors"].append("high_confidence_single_face")
            
            # Analyze image properties
            if image_properties:
                size = image_properties.get("size", (0, 0))
                if size[0] < 224 or size[1] < 224:
                    analysis["risk_factors"].append("low_resolution_image")
                    analysis["confidence_factors"].append("low_confidence_low_resolution")
                
                if image_properties.get("has_transparency", False):
                    analysis["risk_factors"].append("transparent_background")
            
            # Analyze image quality
            if image_analysis:
                mean_brightness = image_analysis.get("mean_brightness", 0)
                std_brightness = image_analysis.get("std_brightness", 0)
                
                if mean_brightness < 50:
                    analysis["risk_factors"].append("very_dark_image")
                elif mean_brightness > 200:
                    analysis["risk_factors"].append("very_bright_image")
                
                if std_brightness < 20:
                    analysis["risk_factors"].append("low_contrast_image")
                    analysis["confidence_factors"].append("low_confidence_low_contrast")
            
            # Determine detection strategy
            if len(analysis["risk_factors"]) > 2:
                analysis["detection_approach"] = "conservative_analysis"
                analysis["confidence_factors"].append("multiple_risk_factors")
            elif len(analysis["confidence_factors"]) > 1:
                analysis["detection_approach"] = "standard_analysis"
            else:
                analysis["detection_approach"] = "aggressive_analysis"
            
            # Log analysis
            logger.info(f"THINK: Risk factors: {analysis['risk_factors']}")
            logger.info(f"THINK: Confidence factors: {analysis['confidence_factors']}")
            logger.info(f"THINK: Detection approach: {analysis['detection_approach']}")
            
            # Update state
            state["analysis"] = analysis
            state["messages"].append(AIMessage(content=f"THINK: Analyzed {len(analysis['risk_factors'])} risk factors, using {analysis['detection_approach']}"))
            
            return state
            
        except Exception as e:
            logger.error(f"THINK error: {str(e)}")
            state["analysis"] = {"error": str(e), "timestamp": datetime.now().isoformat()}
            state["messages"].append(AIMessage(content=f"THINK: Error in analysis - {str(e)}"))
            return state
    
    def _act_node(self, state: AgentState) -> AgentState:
        """
        ACT: Execute deepfake detection and generate results
        
        Args:
            state: Current agent state
            
        Returns:
            Updated state with actions and results
        """
        logger.info("ACT: Executing deepfake detection...")
        
        try:
            input_data = state.get("input_data", {})
            observations = state.get("observations", {})
            analysis = state.get("analysis", {})
            
            media_path = input_data.get("media_path")
            
            # Perform deepfake detection
            detection_result = self.detector.predict(media_path)
            
            # Extract key information
            predicted_class = detection_result.get("predicted_class", "unknown")
            confidence = detection_result.get("confidence", 0.0)
            is_deepfake = detection_result.get("is_deepfake", False)
            class_probabilities = detection_result.get("class_probabilities", {})
            
            # Apply analysis-based adjustments
            detection_approach = analysis.get("detection_approach", "standard_analysis")
            risk_factors = analysis.get("risk_factors", [])
            confidence_factors = analysis.get("confidence_factors", [])
            
            # Adjust confidence based on analysis
            adjusted_confidence = confidence
            
            # Reduce confidence for risk factors
            for risk_factor in risk_factors:
                if "low_resolution" in risk_factor or "low_contrast" in risk_factor:
                    adjusted_confidence *= 0.8
                elif "no_faces" in risk_factor:
                    adjusted_confidence *= 0.6
                elif "multiple_faces" in risk_factor:
                    adjusted_confidence *= 0.9
            
            # Increase confidence for positive factors
            for conf_factor in confidence_factors:
                if "high_confidence" in conf_factor:
                    adjusted_confidence *= 1.1
                elif "single_face" in conf_factor:
                    adjusted_confidence *= 1.05
            
            # Ensure confidence stays within bounds
            adjusted_confidence = max(0.0, min(1.0, adjusted_confidence))
            
            # Determine final classification
            final_is_deepfake = is_deepfake and adjusted_confidence >= CONFIDENCE_THRESHOLD
            
            actions = {
                "timestamp": datetime.now().isoformat(),
                "detection_result": detection_result,
                "adjusted_confidence": adjusted_confidence,
                "final_classification": final_is_deepfake,
                "detection_approach": detection_approach,
                "confidence_adjustments": {
                    "original_confidence": confidence,
                    "adjusted_confidence": adjusted_confidence,
                    "adjustment_factor": adjusted_confidence / confidence if confidence > 0 else 1.0
                },
                "risk_assessment": {
                    "risk_factors": risk_factors,
                    "confidence_factors": confidence_factors,
                    "overall_risk_level": "high" if len(risk_factors) > 2 else "medium" if len(risk_factors) > 0 else "low"
                }
            }
            
            # Log actions
            logger.info(f"ACT: Original confidence: {confidence:.4f}, Adjusted: {adjusted_confidence:.4f}")
            logger.info(f"ACT: Final classification: {'DEEPFAKE' if final_is_deepfake else 'REAL'}")
            
            # Update state
            state["actions"] = actions
            state["confidence_score"] = adjusted_confidence
            state["is_deepfake"] = final_is_deepfake
            state["messages"].append(AIMessage(content=f"ACT: Detection complete - {'DEEPFAKE' if final_is_deepfake else 'REAL'} (confidence: {adjusted_confidence:.4f})"))
            
            return state
            
        except Exception as e:
            logger.error(f"ACT error: {str(e)}")
            state["actions"] = {"error": str(e), "timestamp": datetime.now().isoformat()}
            state["confidence_score"] = 0.0
            state["is_deepfake"] = False
            state["messages"].append(AIMessage(content=f"ACT: Error in detection - {str(e)}"))
            return state
    
    def _validate_node(self, state: AgentState) -> AgentState:
        """
        VALIDATE: Validate results and prepare final output
        
        Args:
            state: Current agent state
            
        Returns:
            Updated state with final results
        """
        logger.info("VALIDATE: Validating results and preparing final output...")
        
        try:
            observations = state.get("observations", {})
            analysis = state.get("analysis", {})
            actions = state.get("actions", {})
            
            # Compile final result
            final_result = {
                "timestamp": datetime.now().isoformat(),
                "classification": "DEEPFAKE" if state.get("is_deepfake", False) else "REAL",
                "confidence_score": state.get("confidence_score", 0.0),
                "risk_level": actions.get("risk_assessment", {}).get("overall_risk_level", "unknown"),
                "detection_approach": analysis.get("detection_approach", "unknown"),
                "facial_analysis": observations.get("facial_features", {}),
                "image_analysis": observations.get("image_analysis", {}),
                "risk_factors": analysis.get("risk_factors", []),
                "confidence_factors": analysis.get("confidence_factors", []),
                "model_info": {
                    "model_name": self.detector.model_name,
                    "original_prediction": actions.get("detection_result", {}).get("predicted_class", "unknown"),
                    "original_confidence": actions.get("detection_result", {}).get("confidence", 0.0)
                },
                "processing_metadata": {
                    "processing_time": datetime.now().isoformat(),
                    "pipeline_steps": ["observe", "think", "act", "validate"],
                    "success": True
                }
            }
            
            # Add error information if any step failed
            if observations.get("error") or analysis.get("error") or actions.get("error"):
                final_result["processing_metadata"]["success"] = False
                final_result["errors"] = {
                    "observe": observations.get("error"),
                    "think": analysis.get("error"),
                    "act": actions.get("error")
                }
            
            # Log final result
            logger.info(f"VALIDATE: Final classification: {final_result['classification']}")
            logger.info(f"VALIDATE: Confidence: {final_result['confidence_score']:.4f}")
            logger.info(f"VALIDATE: Risk level: {final_result['risk_level']}")
            
            # Update state
            state["final_result"] = final_result
            state["metadata"] = final_result["processing_metadata"]
            state["messages"].append(AIMessage(content=f"VALIDATE: Analysis complete - {final_result['classification']} with {final_result['confidence_score']:.4f} confidence"))
            
            return state
            
        except Exception as e:
            logger.error(f"VALIDATE error: {str(e)}")
            state["final_result"] = {
                "error": str(e),
                "timestamp": datetime.now().isoformat(),
                "classification": "ERROR",
                "confidence_score": 0.0
            }
            state["messages"].append(AIMessage(content=f"VALIDATE: Error in validation - {str(e)}"))
            return state
    
    def detect_deepfake(self, media_path: str, media_type: str = "image", 
                       file_size: int = 0) -> Dict[str, Any]:
        """
        Main method to detect deepfakes using the OTA pipeline
        
        Args:
            media_path: Path to the media file
            media_type: Type of media ("image" or "video")
            file_size: Size of the file in bytes
            
        Returns:
            Dictionary with detection results
        """
        logger.info(f"Starting deepfake detection for: {media_path}")
        
        try:
            # Start MLflow run
            run_id = self.mlflow_tracker.start_run(
                run_name=f"deepfake_detection_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                tags={
                    "media_type": media_type,
                    "media_path": media_path,
                    "file_size": str(file_size)
                }
            )
            
            # Initialize state
            initial_state = AgentState(
                messages=[HumanMessage(content=f"Analyze this {media_type} for deepfake detection: {media_path}")],
                input_data={
                    "media_path": media_path,
                    "media_type": media_type,
                    "file_size": file_size
                },
                observations={},
                analysis={},
                actions={},
                final_result={},
                confidence_score=0.0,
                is_deepfake=False,
                metadata={}
            )
            
            # Run the graph
            final_state = self.graph.invoke(initial_state)
            
            # Log results to MLflow
            if final_state.get("final_result"):
                self.mlflow_tracker.log_prediction_metrics([final_state["final_result"]])
                self.mlflow_tracker.log_model_parameters(
                    self.detector.model_name,
                    {"confidence_threshold": CONFIDENCE_THRESHOLD}
                )
            
            # End MLflow run
            self.mlflow_tracker.end_run()
            
            return final_state.get("final_result", {})
            
        except Exception as e:
            logger.error(f"Error in deepfake detection: {str(e)}")
            return {
                "error": str(e),
                "timestamp": datetime.now().isoformat(),
                "classification": "ERROR",
                "confidence_score": 0.0
            }
    
    def batch_detect(self, media_paths: List[str], media_types: List[str] = None) -> List[Dict[str, Any]]:
        """
        Detect deepfakes for multiple media files
        
        Args:
            media_paths: List of media file paths
            media_types: List of media types (optional)
            
        Returns:
            List of detection results
        """
        if media_types is None:
            media_types = ["image"] * len(media_paths)
        
        results = []
        for media_path, media_type in zip(media_paths, media_types):
            try:
                result = self.detect_deepfake(media_path, media_type)
                results.append(result)
            except Exception as e:
                logger.error(f"Error processing {media_path}: {str(e)}")
                results.append({
                    "error": str(e),
                    "media_path": media_path,
                    "classification": "ERROR",
                    "confidence_score": 0.0
                })
        
        return results

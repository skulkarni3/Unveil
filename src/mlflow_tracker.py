"""
MLflow tracking for deepfake detection model
"""
import mlflow
import mlflow.pytorch
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import torch
import numpy as np
from typing import Dict, Any, List, Optional
import logging
from datetime import datetime
import json
from config import MLFLOW_TRACKING_URI, MLFLOW_EXPERIMENT_NAME

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MLflowTracker:
    """
    MLflow tracking for deepfake detection experiments
    """
    
    def __init__(self, tracking_uri: str = MLFLOW_TRACKING_URI, 
                 experiment_name: str = MLFLOW_EXPERIMENT_NAME, 
                 enable_tracking: bool = True):
        """
        Initialize MLflow tracker
        
        Args:
            tracking_uri: MLflow tracking server URI
            experiment_name: Name of the experiment
            enable_tracking: Whether to enable MLflow tracking
        """
        self.tracking_uri = tracking_uri
        self.experiment_name = experiment_name
        self.enable_tracking = enable_tracking
        
        if not enable_tracking:
            logger.info("MLflow tracking disabled")
            self.experiment_id = None
            return
        
        try:
            self.client = MlflowClient(tracking_uri=tracking_uri)
            
            # Set tracking URI
            mlflow.set_tracking_uri(tracking_uri)
            
            # Get or create experiment
            self.experiment = mlflow.get_experiment_by_name(experiment_name)
            if self.experiment is None:
                self.experiment_id = mlflow.create_experiment(experiment_name)
                logger.info(f"Created new experiment: {experiment_name}")
            else:
                self.experiment_id = self.experiment.experiment_id
                logger.info(f"Using existing experiment: {experiment_name}")
        except Exception as e:
            logger.warning(f"MLflow tracking unavailable: {str(e)}. Disabling tracking.")
            self.enable_tracking = False
            self.experiment_id = None
    
    def start_run(self, run_name: Optional[str] = None, 
                  tags: Optional[Dict[str, str]] = None) -> str:
        """
        Start a new MLflow run
        
        Args:
            run_name: Name for the run
            tags: Tags to add to the run
            
        Returns:
            Run ID
        """
        try:
            with mlflow.start_run(experiment_id=self.experiment_id, run_name=run_name) as run:
                if tags:
                    mlflow.set_tags(tags)
                
                self.current_run_id = run.info.run_id
                logger.info(f"Started run: {self.current_run_id}")
                return self.current_run_id
                
        except Exception as e:
            logger.error(f"Error starting run: {str(e)}")
            raise
    
    def log_model_parameters(self, model_name: str, model_config: Dict[str, Any]):
        """
        Log model parameters
        
        Args:
            model_name: Name of the model
            model_config: Model configuration parameters
        """
        try:
            mlflow.log_param("model_name", model_name)
            mlflow.log_param("model_config", json.dumps(model_config))
            
            # Log individual parameters
            for key, value in model_config.items():
                if isinstance(value, (str, int, float, bool)):
                    mlflow.log_param(key, value)
                else:
                    mlflow.log_param(f"{key}_json", json.dumps(value))
                    
            logger.info("Logged model parameters")
            
        except Exception as e:
            logger.error(f"Error logging parameters: {str(e)}")
    
    def log_prediction_metrics(self, predictions: List[Dict[str, Any]], 
                              ground_truth: Optional[List[bool]] = None):
        """
        Log prediction metrics
        
        Args:
            predictions: List of prediction results
            ground_truth: Optional ground truth labels
        """
        try:
            if not predictions:
                return
            
            # Calculate metrics
            confidences = [pred.get('confidence', 0.0) for pred in predictions]
            is_deepfake_predictions = [pred.get('is_deepfake', False) for pred in predictions]
            
            # Log basic statistics
            mlflow.log_metric("avg_confidence", np.mean(confidences))
            mlflow.log_metric("min_confidence", np.min(confidences))
            mlflow.log_metric("max_confidence", np.max(confidences))
            mlflow.log_metric("std_confidence", np.std(confidences))
            
            # Log prediction distribution
            deepfake_count = sum(is_deepfake_predictions)
            real_count = len(is_deepfake_predictions) - deepfake_count
            
            mlflow.log_metric("predicted_deepfakes", deepfake_count)
            mlflow.log_metric("predicted_real", real_count)
            mlflow.log_metric("total_predictions", len(predictions))
            
            # Calculate accuracy if ground truth is provided
            if ground_truth and len(ground_truth) == len(predictions):
                correct_predictions = sum(
                    1 for pred, truth in zip(is_deepfake_predictions, ground_truth)
                    if pred == truth
                )
                accuracy = correct_predictions / len(predictions)
                mlflow.log_metric("accuracy", accuracy)
                
                # Calculate precision, recall, F1
                true_positives = sum(
                    1 for pred, truth in zip(is_deepfake_predictions, ground_truth)
                    if pred and truth
                )
                false_positives = sum(
                    1 for pred, truth in zip(is_deepfake_predictions, ground_truth)
                    if pred and not truth
                )
                false_negatives = sum(
                    1 for pred, truth in zip(is_deepfake_predictions, ground_truth)
                    if not pred and truth
                )
                
                precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
                recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
                f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
                
                mlflow.log_metric("precision", precision)
                mlflow.log_metric("recall", recall)
                mlflow.log_metric("f1_score", f1_score)
            
            logger.info("Logged prediction metrics")
            
        except Exception as e:
            logger.error(f"Error logging metrics: {str(e)}")
    
    def log_model(self, model, model_name: str = "deepfake_detector"):
        """
        Log the trained model
        
        Args:
            model: The model to log
            model_name: Name for the logged model
        """
        try:
            if isinstance(model, torch.nn.Module):
                mlflow.pytorch.log_model(
                    pytorch_model=model,
                    artifact_path=model_name,
                    registered_model_name=model_name
                )
            else:
                mlflow.sklearn.log_model(
                    sk_model=model,
                    artifact_path=model_name,
                    registered_model_name=model_name
                )
            
            logger.info(f"Logged model: {model_name}")
            
        except Exception as e:
            logger.error(f"Error logging model: {str(e)}")
    
    def log_artifacts(self, artifacts_dir: str):
        """
        Log artifacts (plots, data files, etc.)
        
        Args:
            artifacts_dir: Directory containing artifacts
        """
        try:
            mlflow.log_artifacts(artifacts_dir)
            logger.info(f"Logged artifacts from: {artifacts_dir}")
            
        except Exception as e:
            logger.error(f"Error logging artifacts: {str(e)}")
    
    def log_image(self, image_path: str, artifact_path: str = "images"):
        """
        Log an image artifact
        
        Args:
            image_path: Path to the image file
            artifact_path: Path within the run to store the image
        """
        try:
            mlflow.log_artifact(image_path, artifact_path)
            logger.info(f"Logged image: {image_path}")
            
        except Exception as e:
            logger.error(f"Error logging image: {str(e)}")
    
    def end_run(self):
        """
        End the current run
        """
        try:
            mlflow.end_run()
            logger.info("Ended MLflow run")
            
        except Exception as e:
            logger.error(f"Error ending run: {str(e)}")
    
    def get_run_history(self, limit: int = 10) -> List[Dict[str, Any]]:
        """
        Get run history for the experiment
        
        Args:
            limit: Maximum number of runs to return
            
        Returns:
            List of run information
        """
        try:
            runs = self.client.search_runs(
                experiment_ids=[self.experiment_id],
                max_results=limit
            )
            
            run_history = []
            for run in runs:
                run_info = {
                    'run_id': run.info.run_id,
                    'run_name': run.data.tags.get('mlflow.runName', ''),
                    'start_time': run.info.start_time,
                    'end_time': run.info.end_time,
                    'status': run.info.status,
                    'metrics': run.data.metrics,
                    'params': run.data.params,
                    'tags': run.data.tags
                }
                run_history.append(run_info)
            
            return run_history
            
        except Exception as e:
            logger.error(f"Error getting run history: {str(e)}")
            return []
    
    def compare_runs(self, run_ids: List[str]) -> Dict[str, Any]:
        """
        Compare multiple runs
        
        Args:
            run_ids: List of run IDs to compare
            
        Returns:
            Comparison results
        """
        try:
            comparison = {}
            
            for run_id in run_ids:
                run = self.client.get_run(run_id)
                comparison[run_id] = {
                    'metrics': run.data.metrics,
                    'params': run.data.params,
                    'tags': run.data.tags
                }
            
            return comparison
            
        except Exception as e:
            logger.error(f"Error comparing runs: {str(e)}")
            return {}

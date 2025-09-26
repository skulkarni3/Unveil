"""
Training script for fine-tuning the deepfake detection model
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import logging
from typing import Dict, Any, Tuple
import json
from datetime import datetime
from tqdm import tqdm

from transformers import AutoImageProcessor, AutoModelForImageClassification, TrainingArguments, Trainer
from transformers import EarlyStoppingCallback
import mlflow
import mlflow.pytorch

from ..mlflow_tracker import MLflowTracker
from config import MODEL_NAME, MLFLOW_EXPERIMENT_NAME

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DeepfakeDataset(Dataset):
    """Custom dataset for deepfake detection"""
    
    def __init__(self, dataframe: pd.DataFrame, processor, transform=None):
        """
        Initialize dataset
        
        Args:
            dataframe: DataFrame with image paths and labels
            processor: Image processor from transformers
            transform: Additional transforms to apply
        """
        self.dataframe = dataframe
        self.processor = processor
        self.transform = transform
        
        # Create label mapping
        self.label_to_id = {"real": 0, "fake": 1}
        self.id_to_label = {0: "real", 1: "fake"}
    
    def __len__(self):
        return len(self.dataframe)
    
    def __getitem__(self, idx):
        row = self.dataframe.iloc[idx]
        
        # Load image
        image_path = row['image_path']
        image = Image.open(image_path).convert('RGB')
        
        # Apply transforms if provided
        if self.transform:
            image = self.transform(image)
        
        # Process with the model's processor
        inputs = self.processor(images=image, return_tensors="pt")
        pixel_values = inputs.pixel_values.squeeze(0)
        
        # Get label
        label = self.label_to_id[row['label']]
        
        return {
            'pixel_values': pixel_values,
            'labels': torch.tensor(label, dtype=torch.long)
        }

class DeepfakeTrainer:
    """Trainer for deepfake detection model"""
    
    def __init__(self, model_name: str = MODEL_NAME, output_dir: str = "./models/fine_tuned"):
        """
        Initialize trainer
        
        Args:
            model_name: Hugging Face model name
            output_dir: Directory to save the fine-tuned model
        """
        self.model_name = model_name
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")
        
        # Initialize MLflow tracker
        self.mlflow_tracker = MLflowTracker()
        
        # Load model and processor
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModelForImageClassification.from_pretrained(
            model_name,
            num_labels=2,
            id2label={0: "real", 1: "fake"},
            label2id={"real": 0, "fake": 1}
        )
        self.model.to(self.device)
        
        logger.info("Model and processor loaded successfully")
    
    def prepare_data(self, dataset_path: str) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """
        Prepare data loaders for training, validation, and testing
        
        Args:
            dataset_path: Path to the processed dataset
            
        Returns:
            Tuple of (train_loader, val_loader, test_loader)
        """
        # Load dataset DataFrame
        df_path = Path(dataset_path) / "dataset.csv"
        if not df_path.exists():
            raise FileNotFoundError(f"Dataset CSV not found at: {df_path}")
        
        df = pd.read_csv(df_path)
        logger.info(f"Loaded dataset with {len(df)} images")
        
        # Split data
        train_df = df[df['split'] == 'train'].reset_index(drop=True)
        val_df = df[df['split'] == 'val'].reset_index(drop=True)
        test_df = df[df['split'] == 'test'].reset_index(drop=True)
        
        logger.info(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
        
        # Define transforms
        train_transform = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        ])
        
        val_transform = None
        
        # Create datasets
        train_dataset = DeepfakeDataset(train_df, self.processor, train_transform)
        val_dataset = DeepfakeDataset(val_df, self.processor, val_transform)
        test_dataset = DeepfakeDataset(test_df, self.processor, val_transform)
        
        # Create data loaders
        train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=4)
        val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=4)
        test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=4)
        
        return train_loader, val_loader, test_loader
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader, 
              num_epochs: int = 10, learning_rate: float = 2e-5) -> Dict[str, Any]:
        """
        Train the model
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            num_epochs: Number of training epochs
            learning_rate: Learning rate for training
            
        Returns:
            Training history
        """
        logger.info("Starting training...")
        
        # Start MLflow run
        run_id = self.mlflow_tracker.start_run(
            run_name=f"deepfake_training_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            tags={
                "model_name": self.model_name,
                "num_epochs": str(num_epochs),
                "learning_rate": str(learning_rate)
            }
        )
        
        # Log parameters
        self.mlflow_tracker.log_model_parameters(self.model_name, {
            "num_epochs": num_epochs,
            "learning_rate": learning_rate,
            "batch_size": train_loader.batch_size,
            "device": str(self.device)
        })
        
        # Set up training arguments
        training_args = TrainingArguments(
            output_dir=str(self.output_dir),
            num_train_epochs=num_epochs,
            per_device_train_batch_size=16,
            per_device_eval_batch_size=16,
            warmup_steps=500,
            weight_decay=0.01,
            logging_dir=str(self.output_dir / "logs"),
            logging_steps=100,
            evaluation_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=3,
            load_best_model_at_end=True,
            metric_for_best_model="eval_accuracy",
            greater_is_better=True,
            report_to=None,  # Disable wandb/tensorboard
        )
        
        # Create trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_loader.dataset,
            eval_dataset=val_loader.dataset,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
        )
        
        # Train the model
        training_history = trainer.train()
        
        # Save the model
        trainer.save_model()
        self.processor.save_pretrained(self.output_dir)
        
        # Log the model to MLflow
        self.mlflow_tracker.log_model(self.model, "deepfake_detector_fine_tuned")
        
        # Evaluate on validation set
        val_metrics = trainer.evaluate()
        logger.info(f"Validation metrics: {val_metrics}")
        
        # Log metrics
        self.mlflow_tracker.log_prediction_metrics([val_metrics])
        
        # End MLflow run
        self.mlflow_tracker.end_run()
        
        return {
            "training_history": training_history,
            "validation_metrics": val_metrics,
            "model_path": str(self.output_dir)
        }
    
    def evaluate(self, test_loader: DataLoader) -> Dict[str, Any]:
        """
        Evaluate the model on test set
        
        Args:
            test_loader: Test data loader
            
        Returns:
            Evaluation metrics
        """
        logger.info("Evaluating model on test set...")
        
        self.model.eval()
        all_predictions = []
        all_labels = []
        all_probabilities = []
        
        with torch.no_grad():
            for batch in tqdm(test_loader, desc="Evaluating"):
                pixel_values = batch['pixel_values'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = self.model(pixel_values=pixel_values)
                logits = outputs.logits
                probabilities = torch.softmax(logits, dim=-1)
                predictions = torch.argmax(logits, dim=-1)
                
                all_predictions.extend(predictions.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
        
        # Calculate metrics
        accuracy = accuracy_score(all_labels, all_predictions)
        precision = precision_score(all_labels, all_predictions, average='weighted')
        recall = recall_score(all_labels, all_predictions, average='weighted')
        f1 = f1_score(all_labels, all_predictions, average='weighted')
        
        # Confusion matrix
        cm = confusion_matrix(all_labels, all_predictions)
        
        metrics = {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "confusion_matrix": cm.tolist()
        }
        
        # Plot confusion matrix
        self._plot_confusion_matrix(cm, save_path=self.output_dir / "confusion_matrix.png")
        
        # Plot probability distributions
        self._plot_probability_distributions(all_probabilities, all_labels, 
                                           save_path=self.output_dir / "probability_distributions.png")
        
        logger.info(f"Test metrics: {metrics}")
        return metrics
    
    def _plot_confusion_matrix(self, cm: np.ndarray, save_path: Path):
        """Plot and save confusion matrix"""
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Real', 'Fake'], yticklabels=['Real', 'Fake'])
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_probability_distributions(self, probabilities: list, labels: list, save_path: Path):
        """Plot probability distributions for real vs fake predictions"""
        real_probs = [prob[1] for prob, label in zip(probabilities, labels) if label == 1]
        fake_probs = [prob[1] for prob, label in zip(probabilities, labels) if label == 0]
        
        plt.figure(figsize=(12, 6))
        
        plt.subplot(1, 2, 1)
        plt.hist(real_probs, bins=50, alpha=0.7, label='Real Images', color='green')
        plt.hist(fake_probs, bins=50, alpha=0.7, label='Fake Images', color='red')
        plt.xlabel('Fake Probability')
        plt.ylabel('Frequency')
        plt.title('Probability Distributions')
        plt.legend()
        
        plt.subplot(1, 2, 2)
        plt.boxplot([real_probs, fake_probs], labels=['Real', 'Fake'])
        plt.ylabel('Fake Probability')
        plt.title('Probability Box Plots')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

def main():
    """Main training function"""
    # Initialize trainer
    trainer = DeepfakeTrainer()
    
    # Prepare data
    dataset_path = "./processed_data"
    if not Path(dataset_path).exists():
        logger.error(f"Processed dataset not found at: {dataset_path}")
        logger.info("Please run the data processing script first.")
        return
    
    try:
        train_loader, val_loader, test_loader = trainer.prepare_data(dataset_path)
        
        # Train the model
        training_results = trainer.train(train_loader, val_loader, num_epochs=10)
        
        # Evaluate on test set
        test_metrics = trainer.evaluate(test_loader)
        
        # Save results
        results = {
            "training_results": training_results,
            "test_metrics": test_metrics,
            "timestamp": datetime.now().isoformat()
        }
        
        results_path = trainer.output_dir / "training_results.json"
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"Training complete! Results saved to: {results_path}")
        logger.info(f"Test accuracy: {test_metrics['accuracy']:.4f}")
        
    except Exception as e:
        logger.error(f"Training failed: {str(e)}")
        raise

if __name__ == "__main__":
    main()

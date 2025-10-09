"""
Optimized fast training script for fine-tuning the deepfake detection model on Kaggle dataset
Uses MPS (Metal Performance Shaders) for GPU acceleration on Mac with memory optimization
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
import os
import sys
import gc

# Add the src directory to the path
sys.path.append(str(Path(__file__).parent / "src"))

from transformers import AutoImageProcessor, AutoModelForImageClassification
from config import MODEL_NAME

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class OptimizedKaggleDeepfakeDataset(Dataset):
    """Optimized dataset for Kaggle deepfake detection with memory management"""
    
    def __init__(self, dataframe: pd.DataFrame, processor, transform=None, cache_size: int = 1000):
        """
        Initialize dataset with caching
        
        Args:
            dataframe: DataFrame with image paths and labels
            processor: Image processor from transformers
            transform: Additional transforms to apply
            cache_size: Number of images to cache in memory
        """
        self.dataframe = dataframe
        self.processor = processor
        self.transform = transform
        self.cache_size = cache_size
        self.cache = {}
        
        # Create label mapping
        self.label_to_id = {"real": 0, "fake": 1}
        self.id_to_label = {0: "real", 1: "fake"}
    
    def __len__(self):
        return len(self.dataframe)
    
    def __getitem__(self, idx):
        row = self.dataframe.iloc[idx]
        
        # Check cache first
        if idx in self.cache:
            return self.cache[idx]
        
        # Load image
        image_path = row['image_path']
        try:
            # Handle symbolic links
            if os.path.islink(image_path):
                actual_path = os.readlink(image_path)
                if not os.path.isabs(actual_path):
                    actual_path = os.path.join(os.path.dirname(image_path), actual_path)
                image_path = actual_path
            
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            logger.error(f"Error loading image {image_path}: {str(e)}")
            # Return a black image as fallback
            image = Image.new('RGB', (224, 224), (0, 0, 0))
        
        # Apply transforms if provided
        if self.transform:
            image = self.transform(image)
        
        # Process with the model's processor
        inputs = self.processor(images=image, return_tensors="pt")
        pixel_values = inputs.pixel_values.squeeze(0)
        
        # Get label
        label = self.label_to_id[row['label']]
        
        result = {
            'pixel_values': pixel_values,
            'labels': torch.tensor(label, dtype=torch.long)
        }
        
        # Cache if cache not full
        if len(self.cache) < self.cache_size:
            self.cache[idx] = result
        
        return result

class OptimizedFastKaggleTrainer:
    """Optimized fast trainer for deepfake detection model using MPS acceleration"""
    
    def __init__(self, model_name: str = MODEL_NAME, output_dir: str = "./models/kaggle_fine_tuned"):
        """
        Initialize trainer
        
        Args:
            model_name: Hugging Face model name
            output_dir: Directory to save the fine-tuned model
        """
        self.model_name = model_name
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Set device with MPS priority
        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
            logger.info("Using MPS (Metal Performance Shaders) for GPU acceleration")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
            logger.info("Using CUDA for GPU acceleration")
        else:
            self.device = torch.device("cpu")
            logger.info("Using CPU (no GPU acceleration available)")
        
        logger.info(f"Device: {self.device}")
        
        # Load model and processor
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModelForImageClassification.from_pretrained(
            model_name,
            num_labels=2,
            id2label={0: "real", 1: "fake"},
            label2id={"real": 0, "fake": 1},
            ignore_mismatched_sizes=True
        )
        self.model.to(self.device)
        
        logger.info("Model and processor loaded successfully")
    
    def prepare_data(self, dataset_path: str, sample_size: int = None) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """
        Prepare data loaders for training, validation, and testing
        
        Args:
            dataset_path: Path to the processed dataset
            sample_size: Optional sample size for faster training (for testing)
            
        Returns:
            Tuple of (train_loader, val_loader, test_loader)
        """
        # Load dataset DataFrame
        df_path = Path(dataset_path) / "dataset.csv"
        if not df_path.exists():
            raise FileNotFoundError(f"Dataset CSV not found at: {df_path}")
        
        df = pd.read_csv(df_path)
        logger.info(f"Loaded dataset with {len(df)} images")
        
        # Sample data if requested (for faster training/testing)
        if sample_size and sample_size < len(df):
            logger.info(f"Sampling {sample_size} images for faster training")
            df = df.sample(n=sample_size, random_state=42).reset_index(drop=True)
        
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
        
        # Create datasets with caching
        train_dataset = OptimizedKaggleDeepfakeDataset(train_df, self.processor, train_transform, cache_size=500)
        val_dataset = OptimizedKaggleDeepfakeDataset(val_df, self.processor, val_transform, cache_size=200)
        test_dataset = OptimizedKaggleDeepfakeDataset(test_df, self.processor, val_transform, cache_size=200)
        
        # Create data loaders with optimized settings for MPS
        if self.device.type == "mps":
            batch_size = 16  # Reduced batch size for memory efficiency
            num_workers = 2  # Reduced workers to avoid memory issues
        elif self.device.type == "cuda":
            batch_size = 16
            num_workers = 2
        else:
            batch_size = 8
            num_workers = 1
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
        
        logger.info(f"Using batch size: {batch_size}, num_workers: {num_workers}")
        return train_loader, val_loader, test_loader
    
    def train_epoch(self, train_loader: DataLoader, optimizer: optim.Optimizer, criterion: nn.Module) -> Dict[str, float]:
        """Train for one epoch with memory management"""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        progress_bar = tqdm(train_loader, desc="Training")
        for batch_idx, batch in enumerate(progress_bar):
            pixel_values = batch['pixel_values'].to(self.device, non_blocking=True)
            labels = batch['labels'].to(self.device, non_blocking=True)
            
            optimizer.zero_grad()
            outputs = self.model(pixel_values=pixel_values)
            loss = criterion(outputs.logits, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            _, predicted = torch.max(outputs.logits.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            progress_bar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Acc': f'{100 * correct / total:.2f}%'
            })
            
            # Clear cache periodically to manage memory
            if batch_idx % 100 == 0:
                gc.collect()
                if self.device.type == "mps":
                    torch.mps.empty_cache()
                elif self.device.type == "cuda":
                    torch.cuda.empty_cache()
        
        return {
            'loss': total_loss / len(train_loader),
            'accuracy': correct / total
        }
    
    def validate(self, val_loader: DataLoader, criterion: nn.Module) -> Dict[str, float]:
        """Validate the model with memory management"""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(tqdm(val_loader, desc="Validating")):
                pixel_values = batch['pixel_values'].to(self.device, non_blocking=True)
                labels = batch['labels'].to(self.device, non_blocking=True)
                
                outputs = self.model(pixel_values=pixel_values)
                loss = criterion(outputs.logits, labels)
                
                total_loss += loss.item()
                _, predicted = torch.max(outputs.logits.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
                # Clear cache periodically
                if batch_idx % 50 == 0:
                    gc.collect()
                    if self.device.type == "mps":
                        torch.mps.empty_cache()
                    elif self.device.type == "cuda":
                        torch.cuda.empty_cache()
        
        return {
            'loss': total_loss / len(val_loader),
            'accuracy': correct / total
        }
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader, 
              num_epochs: int = 3, learning_rate: float = 2e-5) -> Dict[str, Any]:
        """
        Train the model using optimized PyTorch training loop with MPS
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            num_epochs: Number of training epochs
            learning_rate: Learning rate for training
            
        Returns:
            Training history
        """
        logger.info("Starting optimized fast training with MPS acceleration...")
        
        # Set up training with optimized settings
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(self.model.parameters(), lr=learning_rate, weight_decay=0.01)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
        
        best_val_acc = 0
        training_history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }
        
        for epoch in range(num_epochs):
            logger.info(f"Epoch {epoch+1}/{num_epochs}")
            
            # Train
            train_metrics = self.train_epoch(train_loader, optimizer, criterion)
            
            # Validate
            val_metrics = self.validate(val_loader, criterion)
            
            # Update scheduler
            scheduler.step()
            
            # Log metrics
            training_history['train_loss'].append(train_metrics['loss'])
            training_history['train_acc'].append(train_metrics['accuracy'])
            training_history['val_loss'].append(val_metrics['loss'])
            training_history['val_acc'].append(val_metrics['accuracy'])
            
            logger.info(f"Epoch {epoch+1} - Train Loss: {train_metrics['loss']:.4f}, Train Acc: {train_metrics['accuracy']:.4f}")
            logger.info(f"Epoch {epoch+1} - Val Loss: {val_metrics['loss']:.4f}, Val Acc: {val_metrics['accuracy']:.4f}")
            
            # Save best model
            if val_metrics['accuracy'] > best_val_acc:
                best_val_acc = val_metrics['accuracy']
                torch.save(self.model.state_dict(), self.output_dir / "best_model.pth")
                logger.info(f"New best model saved with validation accuracy: {best_val_acc:.4f}")
            
            # Clear memory after each epoch
            gc.collect()
            if self.device.type == "mps":
                torch.mps.empty_cache()
            elif self.device.type == "cuda":
                torch.cuda.empty_cache()
        
        # Save final model
        torch.save(self.model.state_dict(), self.output_dir / "final_model.pth")
        self.processor.save_pretrained(self.output_dir)
        
        # Log final metrics
        final_metrics = {
            'final_train_accuracy': training_history['train_acc'][-1],
            'final_val_accuracy': training_history['val_acc'][-1],
            'best_val_accuracy': best_val_acc
        }
        
        return {
            "training_history": training_history,
            "final_metrics": final_metrics,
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
            for batch_idx, batch in enumerate(tqdm(test_loader, desc="Evaluating")):
                pixel_values = batch['pixel_values'].to(self.device, non_blocking=True)
                labels = batch['labels'].to(self.device, non_blocking=True)
                
                outputs = self.model(pixel_values=pixel_values)
                logits = outputs.logits
                probabilities = torch.softmax(logits, dim=-1)
                predictions = torch.argmax(logits, dim=-1)
                
                all_predictions.extend(predictions.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
                
                # Clear memory periodically
                if batch_idx % 50 == 0:
                    gc.collect()
                    if self.device.type == "mps":
                        torch.mps.empty_cache()
                    elif self.device.type == "cuda":
                        torch.cuda.empty_cache()
        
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
        
        logger.info(f"Test metrics: {metrics}")
        return metrics
    
    def _plot_confusion_matrix(self, cm: np.ndarray, save_path: Path):
        """Plot and save confusion matrix"""
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Real', 'Fake'], yticklabels=['Real', 'Fake'])
        plt.title('Confusion Matrix - Kaggle Dataset (MPS Accelerated)')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

def main():
    """Main training function"""
    # Process the dataset first with optimized method
    logger.info("Processing Kaggle dataset with optimization...")
    from process_kaggle_dataset_optimized import process_kaggle_dataset_optimized
    
    try:
        dataset_path = process_kaggle_dataset_optimized()
        logger.info(f"Dataset processed at: {dataset_path}")
    except Exception as e:
        logger.error(f"Error processing dataset: {str(e)}")
        return
    
    # Initialize trainer
    trainer = OptimizedFastKaggleTrainer()
    
    try:
        # Use a smaller sample for faster training (remove this for full training)
        train_loader, val_loader, test_loader = trainer.prepare_data(dataset_path, sample_size=10000)
        
        # Train the model
        training_results = trainer.train(train_loader, val_loader, num_epochs=3)
        
        # Evaluate on test set
        test_metrics = trainer.evaluate(test_loader)
        
        # Save results
        results = {
            "training_results": training_results,
            "test_metrics": test_metrics,
            "timestamp": datetime.now().isoformat(),
            "dataset": "kaggle_deepfake",
            "device": str(trainer.device),
            "optimized": True
        }
        
        results_path = trainer.output_dir / "training_results.json"
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"Training complete! Results saved to: {results_path}")
        logger.info(f"Test accuracy: {test_metrics['accuracy']:.4f}")
        logger.info(f"Test F1 score: {test_metrics['f1_score']:.4f}")
        
    except Exception as e:
        logger.error(f"Training failed: {str(e)}")
        raise

if __name__ == "__main__":
    main()

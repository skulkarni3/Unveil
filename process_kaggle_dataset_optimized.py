"""
Optimized data processing script for Kaggle deepfake dataset
Uses symbolic links instead of copying images to save disk space
"""
import pandas as pd
import numpy as np
from pathlib import Path
import os
from sklearn.model_selection import train_test_split
import logging
from typing import Tuple
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def process_kaggle_dataset_optimized(
    images_dir: str = "/Users/shruti/Downloads/faces_224",
    metadata_path: str = "/Users/shruti/Downloads/metadata.csv",
    output_dir: str = "/Users/shruti/Data Engineering/Gen AI Security/Unveil/processed_kaggle_data",
    test_size: float = 0.2,
    val_size: float = 0.1,
    random_state: int = 42,
    use_symlinks: bool = True
) -> str:
    """
    Process Kaggle deepfake dataset and create train/val/test splits
    Uses symbolic links to avoid duplicating images
    
    Args:
        images_dir: Path to directory containing face images
        metadata_path: Path to metadata.csv file
        output_dir: Output directory for processed data
        test_size: Fraction of data for test set
        val_size: Fraction of remaining data for validation set
        random_state: Random seed for reproducibility
        use_symlinks: Whether to use symbolic links (saves space)
        
    Returns:
        Path to the processed dataset directory
    """
    logger.info("Starting optimized Kaggle dataset processing...")
    
    # Create output directory structure
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Create subdirectories
    for split in ['train', 'val', 'test']:
        for label in ['real', 'fake']:
            (output_path / split / label).mkdir(parents=True, exist_ok=True)
    
    # Load metadata
    logger.info(f"Loading metadata from {metadata_path}")
    df = pd.read_csv(metadata_path)
    
    # Remove header row if it exists in data
    df = df[df['label'] != 'label'].reset_index(drop=True)
    
    # Convert video names to image names (replace .mp4 with .jpg)
    df['image_name'] = df['videoname'].str.replace('.mp4', '.jpg')
    
    # Map labels to lowercase
    df['label'] = df['label'].str.lower()
    
    # Filter to only include images that exist
    images_path = Path(images_dir)
    existing_images = set([f.name for f in images_path.glob('*.jpg')])
    df = df[df['image_name'].isin(existing_images)].reset_index(drop=True)
    
    logger.info(f"Found {len(df)} images with metadata")
    logger.info(f"Label distribution: {df['label'].value_counts().to_dict()}")
    
    # Create image paths
    df['image_path'] = df['image_name'].apply(lambda x: images_path / x)
    
    # Verify all image paths exist
    df = df[df['image_path'].apply(lambda x: x.exists())].reset_index(drop=True)
    logger.info(f"Verified {len(df)} images exist")
    
    # Split data by label to maintain class balance
    real_df = df[df['label'] == 'real'].reset_index(drop=True)
    fake_df = df[df['label'] == 'fake'].reset_index(drop=True)
    
    logger.info(f"Real images: {len(real_df)}, Fake images: {len(fake_df)}")
    
    # Split each class separately
    real_train, real_temp = train_test_split(
        real_df, test_size=test_size + val_size, random_state=random_state, stratify=None
    )
    real_val, real_test = train_test_split(
        real_temp, test_size=test_size/(test_size + val_size), random_state=random_state, stratify=None
    )
    
    fake_train, fake_temp = train_test_split(
        fake_df, test_size=test_size + val_size, random_state=random_state, stratify=None
    )
    fake_val, fake_test = train_test_split(
        fake_temp, test_size=test_size/(test_size + val_size), random_state=random_state, stratify=None
    )
    
    # Combine splits
    train_df = pd.concat([real_train, fake_train]).reset_index(drop=True)
    val_df = pd.concat([real_val, fake_val]).reset_index(drop=True)
    test_df = pd.concat([real_test, fake_test]).reset_index(drop=True)
    
    # Shuffle each split
    train_df = train_df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    val_df = val_df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    test_df = test_df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    
    logger.info(f"Data splits - Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    logger.info(f"Train distribution: {train_df['label'].value_counts().to_dict()}")
    logger.info(f"Val distribution: {val_df['label'].value_counts().to_dict()}")
    logger.info(f"Test distribution: {test_df['label'].value_counts().to_dict()}")
    
    # Create symbolic links or copy images to organized directories
    logger.info("Creating symbolic links to organized directories...")
    
    def create_links(df, split_name):
        for idx, row in df.iterrows():
            src_path = row['image_path']
            dst_path = output_path / split_name / row['label'] / row['image_name']
            
            if use_symlinks:
                # Create symbolic link
                try:
                    if dst_path.exists():
                        dst_path.unlink()  # Remove existing link
                    dst_path.symlink_to(src_path)
                except OSError as e:
                    logger.warning(f"Could not create symlink for {row['image_name']}: {e}")
                    # Fallback to copying
                    import shutil
                    shutil.copy2(src_path, dst_path)
            else:
                # Copy file
                import shutil
                shutil.copy2(src_path, dst_path)
            
            if (idx + 1) % 1000 == 0:
                logger.info(f"Processed {idx + 1}/{len(df)} images for {split_name}")
    
    create_links(train_df, 'train')
    create_links(val_df, 'val')
    create_links(test_df, 'test')
    
    # Add split information to dataframes
    train_df['split'] = 'train'
    val_df['split'] = 'val'
    test_df['split'] = 'test'
    
    # Combine all dataframes
    all_df = pd.concat([train_df, val_df, test_df]).reset_index(drop=True)
    
    # Update image paths to new locations
    all_df['image_path'] = all_df.apply(
        lambda row: output_path / row['split'] / row['label'] / row['image_name'], 
        axis=1
    )
    
    # Save dataset CSV
    dataset_csv_path = output_path / "dataset.csv"
    all_df.to_csv(dataset_csv_path, index=False)
    logger.info(f"Saved dataset CSV to {dataset_csv_path}")
    
    # Save individual split CSVs
    train_df.to_csv(output_path / "train.csv", index=False)
    val_df.to_csv(output_path / "val.csv", index=False)
    test_df.to_csv(output_path / "test.csv", index=False)
    
    # Create summary statistics
    summary = {
        'total_images': len(all_df),
        'train_images': len(train_df),
        'val_images': len(val_df),
        'test_images': len(test_df),
        'real_images': len(df[df['label'] == 'real']),
        'fake_images': len(df[df['label'] == 'fake']),
        'train_real': len(train_df[train_df['label'] == 'real']),
        'train_fake': len(train_df[train_df['label'] == 'fake']),
        'val_real': len(val_df[val_df['label'] == 'real']),
        'val_fake': len(val_df[val_df['label'] == 'fake']),
        'test_real': len(test_df[test_df['label'] == 'real']),
        'test_fake': len(test_df[test_df['label'] == 'fake']),
        'used_symlinks': use_symlinks
    }
    
    # Save summary
    with open(output_path / "dataset_summary.json", 'w') as f:
        json.dump(summary, f, indent=2)
    
    logger.info("Dataset processing complete!")
    logger.info(f"Summary: {summary}")
    
    return str(output_path)

def main():
    """Main function to process the dataset"""
    try:
        output_dir = process_kaggle_dataset_optimized()
        print(f"Dataset processed successfully! Output directory: {output_dir}")
    except Exception as e:
        logger.error(f"Error processing dataset: {str(e)}")
        raise

if __name__ == "__main__":
    main()

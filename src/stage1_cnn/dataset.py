"""
Dataset classes and data loading utilities for Stage 1 CNN training.
"""

import os
import cv2
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, List, Dict, Any, Optional
from sklearn.model_selection import StratifiedKFold

import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2


class ISICDataset(Dataset):
    """ISIC dataset for lesion-level classification."""
    
    def __init__(self, 
                 csv_file: str,
                 image_dir: str,
                 mode: str = 'train',
                 transform: Optional[A.Compose] = None):
        """
        Args:
            csv_file: Path to CSV file with image names and targets
            image_dir: Directory containing images
            mode: 'train', 'val', or 'test'
            transform: Albumentations transform pipeline
        """
        self.df = pd.read_csv(csv_file)
        self.image_dir = Path(image_dir)
        self.mode = mode
        self.transform = transform
        
        # Ensure required columns exist
        required_cols = ['image_name', 'target']
        for col in required_cols:
            if col not in self.df.columns:
                raise ValueError(f"Missing required column: {col}")
    
    def __len__(self) -> int:
        return len(self.df)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.df.iloc[idx]
        
        # Load image
        image_name = row['image_name']
        if not image_name.endswith('.jpg'):
            image_name += '.jpg'
            
        image_path = self.image_dir / image_name
        
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
            
        image = cv2.imread(str(image_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Apply transforms
        if self.transform:
            image = self.transform(image=image)['image']
        
        # Get target
        target = torch.tensor(row['target'], dtype=torch.float32)
        
        return image, target


def get_transforms(image_size: int = 256) -> Tuple[A.Compose, A.Compose]:
    """Get training and validation transforms."""
    
    train_transforms = A.Compose([
        A.Resize(image_size, image_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.1,
            scale_limit=0.1,
            rotate_limit=45,
            p=0.5
        ),
        A.OneOf([
            A.ElasticTransform(p=0.5),
            A.OpticalDistortion(p=0.5),
        ], p=0.3),
        A.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
            hue=0.1,
            p=0.5
        ),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
        ToTensorV2()
    ])
    
    val_transforms = A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
        ToTensorV2()
    ])
    
    return train_transforms, val_transforms


def get_data_splits(csv_file: str, 
                   n_folds: int = 5, 
                   seed: int = 2022) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
    """
    Create stratified k-fold splits for cross-validation.
    
    Args:
        csv_file: Path to CSV file with image data
        n_folds: Number of folds for cross-validation
        seed: Random seed for reproducibility
        
    Returns:
        List of (train_df, val_df) tuples for each fold
    """
    df = pd.read_csv(csv_file)
    
    # Create stratified k-fold splits
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    
    splits = []
    for train_idx, val_idx in skf.split(df, df['target']):
        train_df = df.iloc[train_idx].reset_index(drop=True)
        val_df = df.iloc[val_idx].reset_index(drop=True)
        splits.append((train_df, val_df))
    
    return splits


def create_fold_csvs(input_csv: str, 
                    output_dir: str, 
                    n_folds: int = 5, 
                    seed: int = 2022) -> None:
    """
    Create separate CSV files for each fold.
    
    Args:
        input_csv: Path to input CSV file
        output_dir: Directory to save fold CSV files
        n_folds: Number of folds
        seed: Random seed
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    splits = get_data_splits(input_csv, n_folds, seed)
    
    for fold, (train_df, val_df) in enumerate(splits, 1):
        train_df.to_csv(output_dir / f'train_fold{fold}.csv', index=False)
        val_df.to_csv(output_dir / f'val_fold{fold}.csv', index=False)
    
    print(f"Created {n_folds} fold CSV files in {output_dir}")


class WeightedBCELoss(torch.nn.Module):
    """Weighted Binary Cross Entropy Loss for imbalanced datasets."""
    
    def __init__(self, pos_weight: Optional[float] = None):
        super(WeightedBCELoss, self).__init__()
        self.pos_weight = pos_weight
        
    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.pos_weight is not None:
            pos_weight = torch.tensor(self.pos_weight, device=input.device)
            return torch.nn.functional.binary_cross_entropy_with_logits(
                input, target, pos_weight=pos_weight
            )
        else:
            return torch.nn.functional.binary_cross_entropy_with_logits(input, target)


def calculate_class_weights(targets: np.ndarray) -> float:
    """Calculate positive class weight for imbalanced dataset."""
    n_positive = np.sum(targets)
    n_negative = len(targets) - n_positive
    
    if n_positive == 0:
        return 1.0
    
    return n_negative / n_positive
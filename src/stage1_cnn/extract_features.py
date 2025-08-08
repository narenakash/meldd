"""
Feature extraction using trained CNN models.
"""

import os
import cv2
import logging
from pathlib import Path
from typing import Dict, Any, List

import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm

from .models.backbone_models import get_model
from .dataset import get_transforms
from ..utils import load_checkpoint


@torch.no_grad()
def extract_features_for_fold(config: Dict[str, Any],
                             fold: int,
                             model_path: str,
                             image_dirs: List[str],
                             output_dir: str) -> None:
    """
    Extract features using trained CNN model for a specific fold.
    
    Args:
        config: Configuration dictionary
        fold: Fold number
        model_path: Path to trained model checkpoint
        image_dirs: List of directories containing images
        output_dir: Directory to save extracted features
    """
    # Setup
    device = torch.device(config['system']['device'])
    
    # Create model
    model_config = config['stage1']['model']
    model = get_model(
        model_config['backbone'],
        out_dim=model_config['output_dim'],
        dropout=model_config['dropout'],
        pretrained=model_config['pretrained']
    )
    model = nn.DataParallel(model)
    
    # Load trained weights
    checkpoint = load_checkpoint(model_path, model)
    model.to(device)
    model.eval()
    
    # Disable gradients
    for param in model.parameters():
        param.requires_grad = False
    
    # Setup transforms
    _, val_transforms = get_transforms(config['stage1']['training']['image_size'])
    
    # Create output directory
    fold_output_dir = Path(output_dir) / f'fold_{fold}'
    fold_output_dir.mkdir(parents=True, exist_ok=True)
    
    # Check if features already exist
    if list(fold_output_dir.glob('*.pt')):
        logging.warning(f"Features already exist in {fold_output_dir}. Skipping extraction.")
        return
    
    # Collect all image paths
    image_paths = []
    for image_dir in image_dirs:
        image_dir = Path(image_dir)
        if image_dir.exists():
            for ext in ['*.jpg', '*.jpeg', '*.png']:
                image_paths.extend(image_dir.glob(ext))
    
    if not image_paths:
        logging.error(f"No images found in directories: {image_dirs}")
        return
    
    logging.info(f"Extracting features for {len(image_paths)} images using fold {fold} model")
    
    # Extract features
    for image_path in tqdm(image_paths, desc=f"Extracting features (fold {fold})"):
        try:
            # Load and preprocess image
            image = cv2.imread(str(image_path))
            if image is None:
                logging.warning(f"Could not load image: {image_path}")
                continue
                
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Apply transforms
            transformed = val_transforms(image=image)
            image_tensor = transformed['image'].unsqueeze(0).to(device)
            
            # Extract features
            features = model.module.extract(image_tensor)
            features = features.squeeze().cpu()
            
            # Save features
            feature_filename = image_path.stem + '.pt'
            feature_path = fold_output_dir / feature_filename
            torch.save(features, feature_path)
            
        except Exception as e:
            logging.error(f"Error processing {image_path}: {str(e)}")
            continue
    
    logging.info(f"Feature extraction completed for fold {fold}")


def extract_features_all_folds(config: Dict[str, Any],
                              model_paths: Dict[int, str],
                              image_dirs: List[str],
                              output_dir: str) -> None:
    """
    Extract features using all fold models.
    
    Args:
        config: Configuration dictionary
        model_paths: Dictionary mapping fold numbers to model paths
        image_dirs: List of directories containing images
        output_dir: Directory to save extracted features
    """
    for fold, model_path in model_paths.items():
        if not Path(model_path).exists():
            logging.error(f"Model path does not exist: {model_path}")
            continue
            
        extract_features_for_fold(config, fold, model_path, image_dirs, output_dir)


def load_features(feature_dir: str, image_names: List[str]) -> torch.Tensor:
    """
    Load extracted features for given image names.
    
    Args:
        feature_dir: Directory containing feature files
        image_names: List of image names (without extension)
        
    Returns:
        Tensor of shape (n_images, feature_dim)
    """
    feature_dir = Path(feature_dir)
    features = []
    
    for image_name in image_names:
        feature_path = feature_dir / f'{image_name}.pt'
        
        if not feature_path.exists():
            raise FileNotFoundError(f"Feature file not found: {feature_path}")
        
        feature = torch.load(feature_path, map_location='cpu')
        if feature.dim() > 1:
            feature = feature.flatten()
        features.append(feature)
    
    return torch.stack(features)


def get_feature_dimension(config: Dict[str, Any]) -> int:
    """Get feature dimension based on backbone model."""
    backbone = config['stage1']['model']['backbone']
    
    feature_dims = {
        'resnet101': 2048,
        'densenet161': 2208,
        'resnet18': 512,
        'vgg16': 4096,
        'efficientnet_b3': 1536,
    }
    
    if backbone not in feature_dims:
        raise ValueError(f"Unknown backbone: {backbone}")
    
    return feature_dims[backbone]
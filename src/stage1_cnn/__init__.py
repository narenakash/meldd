"""
Stage 1: CNN Feature Extraction Module

This module contains the CNN-based lesion feature extraction components
for the melanoma diagnosis framework.
"""

from .models.backbone_models import ResNet101, DenseNet, EffNet, ResNet18, VGG16
from .train import train_stage1
from .extract_features import extract_features_for_fold
from .dataset import ISICDataset, get_data_splits

__all__ = [
    'ResNet101', 'DenseNet', 'EffNet', 'ResNet18', 'VGG16',
    'train_stage1', 'extract_features_for_fold',
    'ISICDataset', 'get_data_splits'
]
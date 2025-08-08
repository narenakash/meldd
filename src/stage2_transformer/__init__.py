"""
Stage 2: Transformer Module

This module contains the transformer-based patient-level classification components
for the melanoma diagnosis framework.
"""

from .models.transformer import TransformerEncoder, PositionalEncoding
from .models.lightning_module import MelanomaPredictor
from .train import train_stage2
from .predict import predict_patient
from .dataset import PatientDataset, create_patient_data

__all__ = [
    'TransformerEncoder', 'PositionalEncoding', 'MelanomaPredictor',
    'train_stage2', 'predict_patient',
    'PatientDataset', 'create_patient_data'
]
"""
Training script for Stage 2 Transformer models.
"""

import logging
from pathlib import Path
from typing import Dict, Any

import torch
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import TensorBoardLogger

from .models.lightning_module import MelanomaPredictor
from .dataset import PatientDataset, PatientDatasetWithMetadata, collate_patient_data
from ..utils import set_seed


def train_stage2(config: Dict[str, Any],
                fold: int,
                train_csv: str,
                val_csv: str,
                features_dir: str) -> str:
    """
    Train Stage 2 transformer model for a specific fold.
    
    Args:
        config: Configuration dictionary
        fold: Fold number
        train_csv: Path to training CSV
        val_csv: Path to validation CSV
        features_dir: Directory containing extracted features
        
    Returns:
        Path to best model checkpoint
    """
    # Setup
    set_seed(config['system']['seed'])
    
    # Model configuration
    stage2_config = config['stage2']
    feature_dim = config['stage2']['model']['input_dim']
    
    # Create datasets
    use_metadata = stage2_config['features'].get('use_metadata', False)
    
    if use_metadata:
        train_dataset = PatientDatasetWithMetadata(
            train_csv, features_dir, 
            max_lesions=stage2_config['model']['max_sequence_length'],
            feature_dim=feature_dim,
            use_metadata=True
        )
        val_dataset = PatientDatasetWithMetadata(
            val_csv, features_dir,
            max_lesions=stage2_config['model']['max_sequence_length'],
            feature_dim=feature_dim,
            use_metadata=True
        )
    else:
        train_dataset = PatientDataset(
            train_csv, features_dir,
            max_lesions=stage2_config['model']['max_sequence_length'],
            feature_dim=feature_dim
        )
        val_dataset = PatientDataset(
            val_csv, features_dir,
            max_lesions=stage2_config['model']['max_sequence_length'],
            feature_dim=feature_dim
        )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=stage2_config['training']['batch_size'],
        shuffle=True,
        num_workers=4,
        collate_fn=collate_patient_data,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=stage2_config['training']['batch_size'],
        shuffle=False,
        num_workers=4,
        collate_fn=collate_patient_data,
        pin_memory=True
    )
    
    # Calculate steps for scheduler
    steps_per_epoch = len(train_loader)
    max_steps = steps_per_epoch * stage2_config['training']['max_epochs']
    
    # Create model
    model = MelanomaPredictor(
        input_dim=feature_dim,
        model_dim=stage2_config['model']['model_dim'],
        num_heads=stage2_config['model']['num_heads'],
        num_layers=stage2_config['model']['num_layers'],
        num_classes=stage2_config['model']['num_classes'],
        dropout=stage2_config['model']['dropout'],
        input_dropout=stage2_config['model']['input_dropout'],
        lr=stage2_config['training']['learning_rate'],
        warmup_steps=stage2_config['training']['warmup_steps'],
        max_iters=max_steps
    )
    
    # Setup logging
    log_dir = Path("logs") / "stage2_transformer"
    logger = TensorBoardLogger(log_dir, name=f"fold_{fold}")
    
    # Setup callbacks
    checkpoint_dir = Path(config['data']['weights_dir']) / 'stage2' / f'fold_{fold}'
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    checkpoint_callback = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename='best_model_epoch{epoch:02d}_auc{val_auc:.4f}',
        monitor='val_auc',
        mode='max',
        save_top_k=1,
        save_last=True,
        auto_insert_metric_name=False
    )
    
    early_stop_callback = EarlyStopping(
        monitor='val_auc',
        patience=20,
        mode='max',
        verbose=True
    )
    
    # Setup trainer
    trainer = pl.Trainer(
        max_epochs=stage2_config['training']['max_epochs'],
        accelerator='gpu' if torch.cuda.is_available() else 'cpu',
        devices=1,
        logger=logger,
        callbacks=[checkpoint_callback, early_stop_callback],
        precision=16 if torch.cuda.is_available() else 32,
        gradient_clip_val=1.0,
        deterministic=True,
        log_every_n_steps=10
    )
    
    logging.info(f"Starting Stage 2 training for fold {fold}")
    logging.info(f"Train patients: {len(train_dataset)}, Val patients: {len(val_dataset)}")
    
    # Train the model
    trainer.fit(model, train_loader, val_loader)
    
    # Return path to best checkpoint
    best_model_path = checkpoint_callback.best_model_path
    
    logging.info(f"Stage 2 training completed for fold {fold}")
    logging.info(f"Best model saved at: {best_model_path}")
    
    return best_model_path


def train_all_folds(config: Dict[str, Any],
                   train_csvs: Dict[int, str],
                   val_csvs: Dict[int, str],
                   features_dirs: Dict[int, str]) -> Dict[int, str]:
    """
    Train Stage 2 models for all folds.
    
    Args:
        config: Configuration dictionary
        train_csvs: Dictionary mapping fold numbers to training CSV paths
        val_csvs: Dictionary mapping fold numbers to validation CSV paths
        features_dirs: Dictionary mapping fold numbers to features directories
        
    Returns:
        Dictionary mapping fold numbers to best model paths
    """
    best_models = {}
    
    for fold in sorted(train_csvs.keys()):
        if fold not in val_csvs or fold not in features_dirs:
            logging.warning(f"Missing data for fold {fold}, skipping")
            continue
        
        try:
            best_model_path = train_stage2(
                config, fold, train_csvs[fold], val_csvs[fold], features_dirs[fold]
            )
            best_models[fold] = best_model_path
            
        except Exception as e:
            logging.error(f"Error training fold {fold}: {e}")
            continue
    
    return best_models


class CrossValidationTrainer:
    """Helper class for cross-validation training."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.fold_results = {}
    
    def train_fold(self, fold: int, train_csv: str, val_csv: str, features_dir: str) -> Dict[str, Any]:
        """Train a single fold and return results."""
        try:
            best_model_path = train_stage2(
                self.config, fold, train_csv, val_csv, features_dir
            )
            
            # Load best model and evaluate on validation set
            model = MelanomaPredictor.load_from_checkpoint(best_model_path)
            
            # You could add validation evaluation here
            
            result = {
                'fold': fold,
                'best_model_path': best_model_path,
                'status': 'success'
            }
            
        except Exception as e:
            logging.error(f"Error in fold {fold}: {e}")
            result = {
                'fold': fold,
                'error': str(e),
                'status': 'failed'
            }
        
        self.fold_results[fold] = result
        return result
    
    def get_summary(self) -> Dict[str, Any]:
        """Get summary of all fold results."""
        successful_folds = [r for r in self.fold_results.values() if r['status'] == 'success']
        failed_folds = [r for r in self.fold_results.values() if r['status'] == 'failed']
        
        return {
            'total_folds': len(self.fold_results),
            'successful_folds': len(successful_folds),
            'failed_folds': len(failed_folds),
            'success_rate': len(successful_folds) / len(self.fold_results) if self.fold_results else 0,
            'results': self.fold_results
        }
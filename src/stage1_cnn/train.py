"""
Training script for Stage 1 CNN models.
"""

import os
import time
import logging
from pathlib import Path
from typing import Dict, Any, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, accuracy_score

from .models.backbone_models import get_model
from .dataset import ISICDataset, get_transforms, WeightedBCELoss, calculate_class_weights
from ..utils import set_seed, save_checkpoint


class EarlyStopping:
    """Early stopping utility."""
    
    def __init__(self, patience: int = 10, min_delta: float = 0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.best_score = None
        self.counter = 0
        self.early_stop = False
    
    def __call__(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0
        
        return self.early_stop


def train_epoch(model: nn.Module,
               dataloader: DataLoader,
               criterion: nn.Module,
               optimizer: optim.Optimizer,
               device: torch.device) -> Tuple[float, float, float]:
    """Train for one epoch."""
    model.train()
    running_loss = 0.0
    all_targets = []
    all_predictions = []
    
    for batch_idx, (images, targets) in enumerate(dataloader):
        images = images.to(device)
        targets = targets.to(device).unsqueeze(1)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        
        # Store predictions for metrics
        predictions = torch.sigmoid(outputs).detach().cpu().numpy()
        all_predictions.extend(predictions.flatten())
        all_targets.extend(targets.detach().cpu().numpy().flatten())
    
    avg_loss = running_loss / len(dataloader)
    auc = roc_auc_score(all_targets, all_predictions)
    bacc = balanced_accuracy_score(all_targets, [1 if p > 0.5 else 0 for p in all_predictions])
    
    return avg_loss, auc, bacc


def validate_epoch(model: nn.Module,
                  dataloader: DataLoader,
                  criterion: nn.Module,
                  device: torch.device) -> Tuple[float, float, float]:
    """Validate for one epoch."""
    model.eval()
    running_loss = 0.0
    all_targets = []
    all_predictions = []
    
    with torch.no_grad():
        for images, targets in dataloader:
            images = images.to(device)
            targets = targets.to(device).unsqueeze(1)
            
            outputs = model(images)
            loss = criterion(outputs, targets)
            
            running_loss += loss.item()
            
            # Store predictions for metrics
            predictions = torch.sigmoid(outputs).detach().cpu().numpy()
            all_predictions.extend(predictions.flatten())
            all_targets.extend(targets.detach().cpu().numpy().flatten())
    
    avg_loss = running_loss / len(dataloader)
    auc = roc_auc_score(all_targets, all_predictions)
    bacc = balanced_accuracy_score(all_targets, [1 if p > 0.5 else 0 for p in all_predictions])
    
    return avg_loss, auc, bacc


def train_stage1(config: Dict[str, Any], 
                fold: int,
                train_csv: str,
                val_csv: str,
                image_dir: str) -> str:
    """
    Train Stage 1 CNN model for a specific fold.
    
    Args:
        config: Configuration dictionary
        fold: Fold number
        train_csv: Path to training CSV
        val_csv: Path to validation CSV
        image_dir: Directory containing images
        
    Returns:
        Path to best model checkpoint
    """
    # Setup
    set_seed(config['system']['seed'])
    device = torch.device(config['system']['device'])
    
    # Create model
    model_config = config['stage1']['model']
    model = get_model(
        model_config['backbone'],
        out_dim=model_config['output_dim'],
        dropout=model_config['dropout'],
        pretrained=model_config['pretrained']
    )
    model = nn.DataParallel(model).to(device)
    
    # Setup data
    train_transforms, val_transforms = get_transforms(config['stage1']['training']['image_size'])
    
    train_dataset = ISICDataset(train_csv, image_dir, 'train', train_transforms)
    val_dataset = ISICDataset(val_csv, image_dir, 'val', val_transforms)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['stage1']['training']['batch_size'],
        shuffle=True,
        num_workers=config['stage1']['training']['num_workers'],
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['stage1']['training']['batch_size'],
        shuffle=False,
        num_workers=config['stage1']['training']['num_workers'],
        pin_memory=True
    )
    
    # Setup loss and optimizer
    train_targets = train_dataset.df['target'].values
    pos_weight = calculate_class_weights(train_targets)
    criterion = WeightedBCELoss(pos_weight=pos_weight)
    
    optimizer = optim.Adam(
        model.parameters(),
        lr=config['stage1']['training']['learning_rate']
    )
    
    # Setup learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=5, verbose=True
    )
    
    # Setup training
    max_epochs = config['stage1']['training']['max_epochs']
    early_stopping = EarlyStopping(
        patience=config['stage1']['training']['early_stopping_patience']
    )
    
    best_auc = 0.0
    best_bacc = 0.0
    best_model_path = None
    
    # Create checkpoint directory
    checkpoint_dir = Path(config['data']['weights_dir']) / 'stage1' / f'fold_{fold}'
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    logging.info(f"Starting training for fold {fold}")
    logging.info(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    logging.info(f"Positive weight: {pos_weight:.4f}")
    logging.info(f"Model: {model_config['backbone']}")
    logging.info(f"Device: {device}")
    
    # Training loop
    for epoch in range(max_epochs):
        start_time = time.time()
        
        # Train
        train_loss, train_auc, train_bacc = train_epoch(
            model, train_loader, criterion, optimizer, device
        )
        
        # Validate
        val_loss, val_auc, val_bacc = validate_epoch(
            model, val_loader, criterion, device
        )
        
        # Update learning rate scheduler
        scheduler.step(val_auc)
        
        epoch_time = time.time() - start_time
        current_lr = optimizer.param_groups[0]['lr']
        
        logging.info(
            f"Epoch {epoch+1:3d}/{max_epochs} ({epoch_time:.1f}s) | "
            f"LR: {current_lr:.2e} | "
            f"Train - Loss: {train_loss:.4f}, AUC: {train_auc:.4f}, BACC: {train_bacc:.4f} | "
            f"Val - Loss: {val_loss:.4f}, AUC: {val_auc:.4f}, BACC: {val_bacc:.4f}"
        )
        
        # Save best model based on validation AUC
        if val_auc > best_auc:
            best_auc = val_auc
            best_bacc = val_bacc
            
            # Create model filename with epoch and metrics
            model_filename = (
                f"best_model_fold{fold}_"
                f"epoch{epoch+1:02d}_"
                f"auc{val_auc:.4f}_"
                f"bacc{val_bacc:.4f}.pth"
            )
            best_model_path = checkpoint_dir / model_filename
            
            # Save checkpoint
            save_checkpoint(model, optimizer, epoch, val_loss, str(best_model_path))
            
            logging.info(
                f"✓ New best model saved! AUC: {val_auc:.4f}, BACC: {val_bacc:.4f}"
            )
        
        # Save latest model every 10 epochs
        if (epoch + 1) % 10 == 0:
            latest_model_path = checkpoint_dir / f"latest_model_fold{fold}_epoch{epoch+1}.pth"
            save_checkpoint(model, optimizer, epoch, val_loss, str(latest_model_path))
        
        # Early stopping check
        if early_stopping(val_auc):
            logging.info(f"Early stopping triggered at epoch {epoch+1}")
            break
        
        # Stop if learning rate becomes too small
        if current_lr < 1e-7:
            logging.info(f"Learning rate too small ({current_lr:.2e}), stopping training")
            break
    
    # Save final model
    final_model_path = checkpoint_dir / f"final_model_fold{fold}.pth"
    save_checkpoint(model, optimizer, epoch, val_loss, str(final_model_path))
    
    # Training summary
    logging.info("=" * 80)
    logging.info(f"Training completed for fold {fold}")
    logging.info(f"Best validation AUC: {best_auc:.4f}")
    logging.info(f"Best validation BACC: {best_bacc:.4f}")
    logging.info(f"Best model saved at: {best_model_path}")
    logging.info("=" * 80)
    
    return str(best_model_path)


def train_all_folds(config: Dict[str, Any],
                   train_csvs: Dict[int, str],
                   val_csvs: Dict[int, str],
                   image_dir: str) -> Dict[int, str]:
    """
    Train Stage 1 models for all folds.
    
    Args:
        config: Configuration dictionary
        train_csvs: Dictionary mapping fold numbers to training CSV paths
        val_csvs: Dictionary mapping fold numbers to validation CSV paths
        image_dir: Directory containing images
        
    Returns:
        Dictionary mapping fold numbers to best model paths
    """
    best_models = {}
    fold_results = {}
    
    total_folds = len(train_csvs)
    logging.info(f"Starting training for {total_folds} folds")
    
    for fold in sorted(train_csvs.keys()):
        if fold not in val_csvs:
            logging.warning(f"Missing validation CSV for fold {fold}, skipping")
            continue
        
        fold_start_time = time.time()
        
        try:
            logging.info(f"\n{'='*20} FOLD {fold}/{total_folds} {'='*20}")
            
            best_model_path = train_stage1(
                config, fold, train_csvs[fold], val_csvs[fold], image_dir
            )
            
            fold_time = time.time() - fold_start_time
            
            best_models[fold] = best_model_path
            fold_results[fold] = {
                'status': 'success',
                'best_model_path': best_model_path,
                'training_time': fold_time
            }
            
            logging.info(f"Fold {fold} completed successfully in {fold_time/60:.1f} minutes")
            
        except Exception as e:
            fold_time = time.time() - fold_start_time
            logging.error(f"Error training fold {fold}: {e}")
            fold_results[fold] = {
                'status': 'failed',
                'error': str(e),
                'training_time': fold_time
            }
            continue
    
    # Print final summary
    successful_folds = [f for f, r in fold_results.items() if r['status'] == 'success']
    failed_folds = [f for f, r in fold_results.items() if r['status'] == 'failed']
    
    logging.info("\n" + "="*80)
    logging.info("TRAINING SUMMARY")
    logging.info("="*80)
    logging.info(f"Total folds: {total_folds}")
    logging.info(f"Successful: {len(successful_folds)} {successful_folds}")
    logging.info(f"Failed: {len(failed_folds)} {failed_folds}")
    
    if successful_folds:
        avg_time = sum(fold_results[f]['training_time'] for f in successful_folds) / len(successful_folds)
        logging.info(f"Average training time: {avg_time/60:.1f} minutes per fold")
    
    logging.info("="*80)
    
    return best_models


class StageOneTrainer:
    """Enhanced trainer class for Stage 1 CNN training with additional features."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.fold_results = {}
        self.best_models = {}
    
    def train_single_fold(self, fold: int, train_csv: str, val_csv: str, image_dir: str) -> Dict[str, Any]:
        """Train a single fold with comprehensive logging."""
        try:
            best_model_path = train_stage1(self.config, fold, train_csv, val_csv, image_dir)
            
            # Load and evaluate the best model
            metrics = self._evaluate_best_model(best_model_path, val_csv, image_dir)
            
            result = {
                'fold': fold,
                'status': 'success',
                'best_model_path': best_model_path,
                'metrics': metrics
            }
            
        except Exception as e:
            logging.error(f"Error in fold {fold}: {e}")
            result = {
                'fold': fold,
                'status': 'failed',
                'error': str(e)
            }
        
        self.fold_results[fold] = result
        if result['status'] == 'success':
            self.best_models[fold] = result['best_model_path']
        
        return result
    
    def _evaluate_best_model(self, model_path: str, val_csv: str, image_dir: str) -> Dict[str, float]:
        """Evaluate the best model on validation set."""
        try:
            # Load model
            device = torch.device(self.config['system']['device'])
            model_config = self.config['stage1']['model']
            
            model = get_model(
                model_config['backbone'],
                out_dim=model_config['output_dim'],
                dropout=model_config['dropout'],
                pretrained=False  # Don't need pretrained for evaluation
            )
            model = nn.DataParallel(model)
            
            # Load checkpoint
            checkpoint = torch.load(model_path, map_location='cpu')
            model.load_state_dict(checkpoint['model_state_dict'])
            model = model.to(device)
            model.eval()
            
            # Load validation data
            _, val_transforms = get_transforms(self.config['stage1']['training']['image_size'])
            val_dataset = ISICDataset(val_csv, image_dir, 'val', val_transforms)
            val_loader = DataLoader(
                val_dataset,
                batch_size=self.config['stage1']['training']['batch_size'],
                shuffle=False,
                num_workers=self.config['stage1']['training']['num_workers']
            )
            
            # Evaluate
            all_targets = []
            all_predictions = []
            
            with torch.no_grad():
                for images, targets in val_loader:
                    images = images.to(device)
                    outputs = model(images)
                    predictions = torch.sigmoid(outputs).cpu().numpy()
                    
                    all_predictions.extend(predictions.flatten())
                    all_targets.extend(targets.numpy())
            
            # Calculate metrics
            auc = roc_auc_score(all_targets, all_predictions)
            binary_preds = [1 if p > 0.5 else 0 for p in all_predictions]
            acc = accuracy_score(all_targets, binary_preds)
            bacc = balanced_accuracy_score(all_targets, binary_preds)
            
            return {
                'auc': auc,
                'accuracy': acc,
                'balanced_accuracy': bacc
            }
            
        except Exception as e:
            logging.warning(f"Could not evaluate model {model_path}: {e}")
            return {}
    
    def get_summary(self) -> Dict[str, Any]:
        """Get comprehensive training summary."""
        successful_folds = [r for r in self.fold_results.values() if r['status'] == 'success']
        failed_folds = [r for r in self.fold_results.values() if r['status'] == 'failed']
        
        summary = {
            'total_folds': len(self.fold_results),
            'successful_folds': len(successful_folds),
            'failed_folds': len(failed_folds),
            'success_rate': len(successful_folds) / len(self.fold_results) if self.fold_results else 0,
            'fold_results': self.fold_results,
            'best_models': self.best_models
        }
        
        # Calculate average metrics if available
        if successful_folds:
            metrics_available = all('metrics' in fold for fold in successful_folds)
            if metrics_available:
                avg_metrics = {}
                for metric in ['auc', 'accuracy', 'balanced_accuracy']:
                    values = [fold['metrics'][metric] for fold in successful_folds if metric in fold['metrics']]
                    if values:
                        avg_metrics[f'avg_{metric}'] = sum(values) / len(values)
                        avg_metrics[f'std_{metric}'] = (sum((x - avg_metrics[f'avg_{metric}'])**2 for x in values) / len(values))**0.5
                
                summary['average_metrics'] = avg_metrics
        
        return summary
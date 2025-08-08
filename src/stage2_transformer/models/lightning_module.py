"""
PyTorch Lightning module for transformer training.
"""

import torch
import torch.nn as nn
import pytorch_lightning as pl
from sklearn.metrics import (
    roc_auc_score, balanced_accuracy_score, accuracy_score,
    confusion_matrix, roc_curve
)
import numpy as np
from typing import Dict, Any, Tuple

from .transformer import MelanomaTransformer


class MelanomaPredictor(pl.LightningModule):
    """PyTorch Lightning module for melanoma prediction."""
    
    def __init__(self,
                 input_dim: int,
                 model_dim: int = 64,
                 num_heads: int = 4,
                 num_layers: int = 4,
                 num_classes: int = 1,
                 dropout: float = 0.0,
                 input_dropout: float = 0.0,
                 lr: float = 8e-5,
                 warmup_steps: int = 50,
                 max_iters: int = 1000,
                 **kwargs):
        super(MelanomaPredictor, self).__init__()
        
        self.save_hyperparameters()
        
        # Create model
        self.model = MelanomaTransformer(
            input_dim=input_dim,
            model_dim=model_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            num_classes=num_classes,
            dropout=dropout,
            input_dropout=input_dropout
        )
        
        # Loss function
        self.criterion = nn.BCEWithLogitsLoss()
        
        # Metrics storage
        self.training_step_outputs = []
        self.validation_step_outputs = []
        self.test_step_outputs = []
    
    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass."""
        return self.model(x, mask)
    
    def _calculate_loss(self, batch: Dict[str, torch.Tensor], mode: str = "train") -> Dict[str, torch.Tensor]:
        """Calculate loss and predictions for a batch."""
        features = batch['features']  # (batch_size, seq_len, feature_dim)
        patient_targets = batch['patient_target']  # (batch_size,)
        lesion_targets = batch['lesion_targets']  # (batch_size, seq_len)
        mask = batch['mask']  # (batch_size, seq_len)
        
        # Forward pass
        lesion_preds, patient_pred = self(features, mask)
        
        # Calculate patient-level loss
        patient_pred = patient_pred.squeeze(-1)
        patient_loss = self.criterion(patient_pred, patient_targets.float())
        
        # Calculate lesion-level loss (only for non-padded positions)
        lesion_preds = lesion_preds.squeeze(-1)
        lesion_loss = 0.0
        valid_lesions = 0
        
        for i in range(features.size(0)):
            valid_length = mask[i].sum().item()
            if valid_length > 0:
                lesion_loss += self.criterion(
                    lesion_preds[i, :valid_length],
                    lesion_targets[i, :valid_length].float()
                )
                valid_lesions += 1
        
        if valid_lesions > 0:
            lesion_loss /= valid_lesions
        
        # Total loss
        total_loss = patient_loss + 0.1 * lesion_loss  # Weight lesion loss lower
        
        # Convert predictions to probabilities
        patient_probs = torch.sigmoid(patient_pred)
        
        return {
            'loss': total_loss,
            'patient_loss': patient_loss,
            'lesion_loss': lesion_loss,
            'patient_preds': patient_probs.detach().cpu(),
            'patient_targets': patient_targets.detach().cpu(),
            'patient_logits': patient_pred.detach().cpu()
        }
    
    def training_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        """Training step."""
        outputs = self._calculate_loss(batch, "train")
        
        self.log('train_loss', outputs['loss'], prog_bar=True)
        self.log('train_patient_loss', outputs['patient_loss'])
        self.log('train_lesion_loss', outputs['lesion_loss'])
        
        self.training_step_outputs.append(outputs)
        return outputs['loss']
    
    def validation_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        """Validation step."""
        outputs = self._calculate_loss(batch, "val")
        
        self.log('val_loss', outputs['loss'], prog_bar=True)
        self.log('val_patient_loss', outputs['patient_loss'])
        
        self.validation_step_outputs.append(outputs)
        return outputs['loss']
    
    def test_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        """Test step."""
        outputs = self._calculate_loss(batch, "test")
        
        self.test_step_outputs.append(outputs)
        return outputs['loss']
    
    def _calculate_epoch_metrics(self, outputs: list, mode: str) -> Dict[str, float]:
        """Calculate metrics at the end of an epoch."""
        # Concatenate all predictions and targets
        all_preds = torch.cat([x['patient_preds'] for x in outputs])
        all_targets = torch.cat([x['patient_targets'] for x in outputs])
        
        # Convert to numpy
        preds_np = all_preds.numpy()
        targets_np = all_targets.numpy()
        
        # Calculate metrics
        auc = roc_auc_score(targets_np, preds_np)
        
        # Binary predictions using 0.5 threshold
        binary_preds = (preds_np > 0.5).astype(int)
        acc = accuracy_score(targets_np, binary_preds)
        bacc = balanced_accuracy_score(targets_np, binary_preds)
        
        # Confusion matrix
        tn, fp, fn, tp = confusion_matrix(targets_np, binary_preds).ravel()
        
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        
        # Youden's J statistic
        fpr, tpr, thresholds = roc_curve(targets_np, preds_np)
        youden_j = tpr - fpr
        best_threshold_idx = np.argmax(youden_j)
        best_threshold = thresholds[best_threshold_idx]
        
        # Calculate metrics at best threshold
        youden_binary_preds = (preds_np > best_threshold).astype(int)
        youden_bacc = balanced_accuracy_score(targets_np, youden_binary_preds)
        
        tn_y, fp_y, fn_y, tp_y = confusion_matrix(targets_np, youden_binary_preds).ravel()
        youden_sensitivity = tp_y / (tp_y + fn_y) if (tp_y + fn_y) > 0 else 0.0
        youden_specificity = tn_y / (tn_y + fp_y) if (tn_y + fp_y) > 0 else 0.0
        
        metrics = {
            f'{mode}_auc': auc,
            f'{mode}_acc': acc,
            f'{mode}_bacc': bacc,
            f'{mode}_sensitivity': sensitivity,
            f'{mode}_specificity': specificity,
            f'{mode}_youden_bacc': youden_bacc,
            f'{mode}_youden_sensitivity': youden_sensitivity,
            f'{mode}_youden_specificity': youden_specificity,
            f'{mode}_best_threshold': best_threshold
        }
        
        return metrics
    
    def on_training_epoch_end(self):
        """Called at the end of training epoch."""
        if self.training_step_outputs:
            metrics = self._calculate_epoch_metrics(self.training_step_outputs, 'train')
            for key, value in metrics.items():
                self.log(key, value)
            
            self.training_step_outputs.clear()
    
    def on_validation_epoch_end(self):
        """Called at the end of validation epoch."""
        if self.validation_step_outputs:
            metrics = self._calculate_epoch_metrics(self.validation_step_outputs, 'val')
            for key, value in metrics.items():
                self.log(key, value)
            
            # Log key metrics to progress bar
            self.log('val_auc', metrics['val_auc'], prog_bar=True)
            self.log('val_bacc', metrics['val_bacc'], prog_bar=True)
            
            self.validation_step_outputs.clear()
    
    def on_test_epoch_end(self):
        """Called at the end of test epoch."""
        if self.test_step_outputs:
            metrics = self._calculate_epoch_metrics(self.test_step_outputs, 'test')
            for key, value in metrics.items():
                self.log(key, value)
            
            self.test_step_outputs.clear()
    
    def configure_optimizers(self):
        """Configure optimizer and scheduler."""
        optimizer = torch.optim.Adam(self.parameters(), lr=self.hparams.lr)
        
        # Cosine annealing with warmup
        def lr_lambda(current_step):
            if current_step < self.hparams.warmup_steps:
                return current_step / self.hparams.warmup_steps
            else:
                progress = (current_step - self.hparams.warmup_steps) / (self.hparams.max_iters - self.hparams.warmup_steps)
                return 0.5 * (1 + np.cos(np.pi * progress))
        
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'interval': 'step',
            }
        }
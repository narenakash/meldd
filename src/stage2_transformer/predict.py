"""
Prediction and inference utilities for Stage 2 Transformer models.
"""

import logging
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional, Union

import torch
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import (
    roc_auc_score, balanced_accuracy_score, accuracy_score,
    confusion_matrix, roc_curve, classification_report
)

from .models.lightning_module import MelanomaPredictor
from .dataset import PatientDataset, PatientDatasetWithMetadata, collate_patient_data
from ..utils import set_seed


def predict_patient(model: MelanomaPredictor,
                   features: torch.Tensor,
                   mask: torch.Tensor = None,
                   return_attention: bool = False) -> Dict[str, torch.Tensor]:
    """
    Predict melanoma for a single patient.
    
    Args:
        model: Trained MelanomaPredictor model
        features: Patient lesion features [seq_len, feature_dim]
        mask: Optional mask for valid lesions [seq_len]
        return_attention: Whether to return attention weights
        
    Returns:
        Dictionary with predictions and optional attention weights
    """
    model.eval()
    
    # Add batch dimension
    features = features.unsqueeze(0)  # [1, seq_len, feature_dim]
    if mask is not None:
        mask = mask.unsqueeze(0)  # [1, seq_len]
    
    with torch.no_grad():
        lesion_preds, patient_pred = model(features, mask)
        
        # Convert to probabilities
        patient_prob = torch.sigmoid(patient_pred).squeeze()
        lesion_probs = torch.sigmoid(lesion_preds).squeeze()
        
        result = {
            'patient_probability': patient_prob,
            'patient_prediction': (patient_prob > 0.5).long(),
            'lesion_probabilities': lesion_probs,
            'lesion_predictions': (lesion_probs > 0.5).long()
        }
        
        if return_attention:
            # Extract attention weights from transformer layers
            attention_weights = extract_attention_weights(model, features, mask)
            result['attention_weights'] = attention_weights
    
    return result


def predict_dataset(model_path: str,
                   test_csv: str,
                   features_dir: str,
                   config: Dict[str, Any],
                   batch_size: int = 32,
                   use_metadata: bool = False,
                   return_detailed: bool = False) -> pd.DataFrame:
    """
    Run prediction on a dataset.
    
    Args:
        model_path: Path to trained model checkpoint
        test_csv: Path to test CSV file
        features_dir: Directory containing extracted features
        config: Configuration dictionary
        batch_size: Batch size for inference
        use_metadata: Whether to use metadata features
        return_detailed: Whether to return detailed predictions
        
    Returns:
        DataFrame with predictions
    """
    # Set up device and seed
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    set_seed(config['system']['seed'])
    
    # Load model
    logging.info(f"Loading model from: {model_path}")
    model = MelanomaPredictor.load_from_checkpoint(model_path, map_location=device)
    model.eval()
    model = model.to(device)
    
    # Create dataset
    if use_metadata:
        test_dataset = PatientDatasetWithMetadata(
            test_csv, features_dir,
            max_lesions=config['stage2']['model']['max_sequence_length'],
            feature_dim=config['stage2']['model']['input_dim'],
            use_metadata=True
        )
    else:
        test_dataset = PatientDataset(
            test_csv, features_dir,
            max_lesions=config['stage2']['model']['max_sequence_length'],
            feature_dim=config['stage2']['model']['input_dim']
        )
    
    # Create data loader
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        collate_fn=collate_patient_data,
        pin_memory=True
    )
    
    logging.info(f"Running inference on {len(test_dataset)} patients")
    
    # Run inference
    all_predictions = []
    all_patient_ids = []
    all_targets = []
    all_lesion_counts = []
    
    if return_detailed:
        all_lesion_probs = []
        all_patient_logits = []
    
    with torch.no_grad():
        for batch in test_loader:
            patient_ids = batch['patient_ids']
            features = batch['features'].to(device)
            mask = batch['mask'].to(device)
            num_lesions = batch['num_lesions']
            
            # Include targets if available
            if 'patient_target' in batch:
                targets = batch['patient_target'].cpu().numpy()
                all_targets.extend(targets)
            
            # Forward pass
            lesion_preds, patient_preds = model(features, mask)
            
            # Convert to probabilities
            patient_probs = torch.sigmoid(patient_preds).squeeze(-1).cpu().numpy()
            
            all_predictions.extend(patient_probs)
            all_patient_ids.extend(patient_ids)
            all_lesion_counts.extend(num_lesions)
            
            if return_detailed:
                lesion_probs = torch.sigmoid(lesion_preds).cpu().numpy()
                patient_logits = patient_preds.squeeze(-1).cpu().numpy()
                all_lesion_probs.extend(lesion_probs)
                all_patient_logits.extend(patient_logits)
    
    # Create results DataFrame
    results_data = {
        'patient_id': all_patient_ids,
        'melanoma_probability': all_predictions,
        'predicted_class': [1 if p > 0.5 else 0 for p in all_predictions],
        'num_lesions': all_lesion_counts
    }
    
    if all_targets:
        results_data['true_label'] = all_targets
    
    if return_detailed:
        results_data['patient_logits'] = all_patient_logits
        # Note: lesion probabilities are variable length, handled separately
    
    results_df = pd.DataFrame(results_data)
    
    logging.info("Inference completed successfully")
    return results_df


def ensemble_predict(model_paths: List[str],
                    test_csv: str,
                    features_dirs: List[str],
                    config: Dict[str, Any],
                    weights: Optional[List[float]] = None,
                    use_metadata: bool = False) -> pd.DataFrame:
    """
    Run ensemble prediction using multiple models.
    
    Args:
        model_paths: List of model checkpoint paths
        test_csv: Path to test CSV file
        features_dirs: List of feature directories corresponding to models
        config: Configuration dictionary
        weights: Optional weights for ensemble averaging
        use_metadata: Whether to use metadata features
        
    Returns:
        DataFrame with ensemble predictions
    """
    if len(model_paths) != len(features_dirs):
        raise ValueError("Number of model paths must match number of feature directories")
    
    if weights is not None and len(weights) != len(model_paths):
        raise ValueError("Number of weights must match number of models")
    
    if weights is None:
        weights = [1.0 / len(model_paths)] * len(model_paths)
    
    logging.info(f"Running ensemble inference with {len(model_paths)} models")
    
    all_fold_predictions = []
    patient_ids = None
    true_labels = None
    
    for i, (model_path, features_dir) in enumerate(zip(model_paths, features_dirs)):
        logging.info(f"Processing model {i+1}/{len(model_paths)}: {Path(model_path).name}")
        
        fold_results = predict_dataset(
            model_path, test_csv, features_dir, config,
            use_metadata=use_metadata
        )
        
        # Store patient IDs and true labels from first fold
        if patient_ids is None:
            patient_ids = fold_results['patient_id'].values
            if 'true_label' in fold_results.columns:
                true_labels = fold_results['true_label'].values
        
        all_fold_predictions.append(fold_results['melanoma_probability'].values)
    
    # Weighted ensemble averaging
    ensemble_predictions = np.average(all_fold_predictions, axis=0, weights=weights)
    
    # Create results DataFrame
    results_data = {
        'patient_id': patient_ids,
        'melanoma_probability': ensemble_predictions,
        'predicted_class': [1 if p > 0.5 else 0 for p in ensemble_predictions],
        'ensemble_std': np.std(all_fold_predictions, axis=0),
        'model_agreement': calculate_model_agreement(all_fold_predictions)
    }
    
    if true_labels is not None:
        results_data['true_label'] = true_labels
    
    # Add individual fold predictions
    for i, fold_preds in enumerate(all_fold_predictions):
        results_data[f'fold_{i+1}_probability'] = fold_preds
    
    results_df = pd.DataFrame(results_data)
    
    logging.info("Ensemble inference completed successfully")
    return results_df


def calculate_model_agreement(predictions: List[np.ndarray], threshold: float = 0.5) -> np.ndarray:
    """
    Calculate agreement between models based on binary predictions.
    
    Args:
        predictions: List of prediction arrays from different models
        threshold: Threshold for binary classification
        
    Returns:
        Array of agreement scores (0-1)
    """
    binary_preds = [(preds > threshold).astype(int) for preds in predictions]
    binary_preds = np.array(binary_preds)
    
    # Calculate agreement as fraction of models that agree with majority
    majority_vote = (np.mean(binary_preds, axis=0) > 0.5).astype(int)
    agreement = np.mean(binary_preds == majority_vote, axis=0)
    
    return agreement


def evaluate_predictions(predictions_df: pd.DataFrame,
                        target_col: str = 'true_label',
                        prob_col: str = 'melanoma_probability',
                        pred_col: str = 'predicted_class') -> Dict[str, Any]:
    """
    Evaluate predictions and calculate comprehensive metrics.
    
    Args:
        predictions_df: DataFrame with predictions and true labels
        target_col: Column name for true labels
        prob_col: Column name for predicted probabilities
        pred_col: Column name for predicted classes
        
    Returns:
        Dictionary with evaluation metrics
    """
    if target_col not in predictions_df.columns:
        logging.warning(f"Target column '{target_col}' not found. Cannot calculate metrics.")
        return {}
    
    y_true = predictions_df[target_col].values
    y_prob = predictions_df[prob_col].values
    y_pred = predictions_df[pred_col].values
    
    # Basic metrics
    auc = roc_auc_score(y_true, y_prob)
    accuracy = accuracy_score(y_true, y_pred)
    balanced_acc = balanced_accuracy_score(y_true, y_pred)
    
    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    # Sensitivity and specificity
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    
    # PPV and NPV
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    
    # F1 score
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    
    # Youden's J statistic and optimal threshold
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    youden_j = tpr - fpr
    best_threshold_idx = np.argmax(youden_j)
    best_threshold = thresholds[best_threshold_idx]
    best_youden_j = youden_j[best_threshold_idx]
    
    # Metrics at optimal threshold
    y_pred_optimal = (y_prob >= best_threshold).astype(int)
    tn_opt, fp_opt, fn_opt, tp_opt = confusion_matrix(y_true, y_pred_optimal).ravel()
    
    sensitivity_opt = tp_opt / (tp_opt + fn_opt) if (tp_opt + fn_opt) > 0 else 0.0
    specificity_opt = tn_opt / (tn_opt + fp_opt) if (tn_opt + fp_opt) > 0 else 0.0
    balanced_acc_opt = balanced_accuracy_score(y_true, y_pred_optimal)
    
    metrics = {
        # Basic metrics
        'auc': auc,
        'accuracy': accuracy,
        'balanced_accuracy': balanced_acc,
        'sensitivity': sensitivity,
        'specificity': specificity,
        'ppv': ppv,
        'npv': npv,
        'f1_score': f1,
        
        # Confusion matrix
        'true_positives': int(tp),
        'true_negatives': int(tn),
        'false_positives': int(fp),
        'false_negatives': int(fn),
        
        # Optimal threshold metrics
        'optimal_threshold': best_threshold,
        'youden_j': best_youden_j,
        'sensitivity_optimal': sensitivity_opt,
        'specificity_optimal': specificity_opt,
        'balanced_accuracy_optimal': balanced_acc_opt,
        
        # Dataset statistics
        'total_samples': len(y_true),
        'positive_samples': int(np.sum(y_true)),
        'negative_samples': int(len(y_true) - np.sum(y_true)),
        'positive_rate': float(np.mean(y_true))
    }
    
    return metrics


def extract_attention_weights(model: MelanomaPredictor,
                            features: torch.Tensor,
                            mask: torch.Tensor = None) -> Dict[str, torch.Tensor]:
    """
    Extract attention weights from transformer layers.
    
    Args:
        model: Trained MelanomaPredictor model
        features: Input features [batch_size, seq_len, feature_dim]
        mask: Optional attention mask [batch_size, seq_len]
        
    Returns:
        Dictionary with attention weights from each layer
    """
    model.eval()
    attention_weights = {}
    
    def hook_fn(module, input, output, layer_name):
        if hasattr(module, 'self_attn'):
            # This is a transformer layer, extract attention
            attention_weights[layer_name] = output
    
    # Register hooks
    hooks = []
    for i, layer in enumerate(model.model.transformer.layers):
        hook = layer.register_forward_hook(
            lambda module, input, output, name=f'layer_{i}': hook_fn(module, input, output, name)
        )
        hooks.append(hook)
    
    try:
        with torch.no_grad():
            _ = model(features, mask)
    finally:
        # Remove hooks
        for hook in hooks:
            hook.remove()
    
    return attention_weights


def save_predictions(predictions_df: pd.DataFrame,
                    output_path: str,
                    include_metrics: bool = True) -> None:
    """
    Save predictions to CSV file with optional metrics.
    
    Args:
        predictions_df: DataFrame with predictions
        output_path: Path to save CSV file
        include_metrics: Whether to include evaluation metrics in filename
    """
    output_path = Path(output_path)
    
    # Calculate metrics if true labels are available
    metrics = {}
    if 'true_label' in predictions_df.columns:
        metrics = evaluate_predictions(predictions_df)
        
        if include_metrics and metrics:
            # Add metrics to filename
            auc = metrics.get('auc', 0)
            bacc = metrics.get('balanced_accuracy', 0)
            
            stem = output_path.stem
            suffix = output_path.suffix
            new_name = f"{stem}_auc{auc:.4f}_bacc{bacc:.4f}{suffix}"
            output_path = output_path.parent / new_name
    
    # Save predictions
    predictions_df.to_csv(output_path, index=False)
    logging.info(f"Predictions saved to: {output_path}")
    
    # Save metrics separately if available
    if metrics:
        metrics_path = output_path.with_suffix('.json')
        import json
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        logging.info(f"Metrics saved to: {metrics_path}")


def predict_single_patient_from_images(model_path: str,
                                     image_paths: List[str],
                                     cnn_model_path: str,
                                     config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Predict melanoma for a single patient from raw images.
    
    This function handles the complete pipeline from images to prediction.
    
    Args:
        model_path: Path to trained transformer model
        image_paths: List of image paths for the patient
        cnn_model_path: Path to trained CNN model for feature extraction
        config: Configuration dictionary
        
    Returns:
        Dictionary with prediction results
    """
    # This would require implementing the complete pipeline
    # from image preprocessing to feature extraction to prediction
    # For brevity, this is a placeholder implementation
    
    logging.info(f"Predicting melanoma for patient with {len(image_paths)} lesions")
    
    # 1. Load and preprocess images
    # 2. Extract features using CNN model
    # 3. Run transformer prediction
    # 4. Return results
    
    # Placeholder return
    return {
        'patient_probability': 0.5,
        'patient_prediction': 0,
        'lesion_probabilities': [0.5] * len(image_paths),
        'confidence': 0.5
    }


class PredictionPipeline:
    """Complete prediction pipeline for melanoma diagnosis."""
    
    def __init__(self, 
                 transformer_models: Dict[int, str],
                 cnn_models: Dict[int, str],
                 config: Dict[str, Any]):
        """
        Initialize prediction pipeline.
        
        Args:
            transformer_models: Dictionary mapping fold to transformer model paths
            cnn_models: Dictionary mapping fold to CNN model paths
            config: Configuration dictionary
        """
        self.transformer_models = transformer_models
        self.cnn_models = cnn_models
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    def predict_from_features(self, 
                            test_csv: str,
                            features_dirs: List[str],
                            ensemble: bool = True) -> pd.DataFrame:
        """Predict from pre-extracted features."""
        if ensemble:
            model_paths = list(self.transformer_models.values())
            return ensemble_predict(
                model_paths, test_csv, features_dirs, self.config
            )
        else:
            # Use first model
            model_path = list(self.transformer_models.values())[0]
            features_dir = features_dirs[0]
            return predict_dataset(
                model_path, test_csv, features_dir, self.config
            )
    
    def predict_from_images(self, patient_data: Dict[str, List[str]]) -> pd.DataFrame:
        """Predict from raw images (requires full pipeline)."""
        # Placeholder for complete pipeline implementation
        logging.warning("Prediction from raw images not fully implemented")
        return pd.DataFrame()
    
    def get_model_summary(self) -> Dict[str, Any]:
        """Get summary of loaded models."""
        return {
            'num_transformer_models': len(self.transformer_models),
            'num_cnn_models': len(self.cnn_models),
            'transformer_models': self.transformer_models,
            'cnn_models': self.cnn_models,
            'device': str(self.device)
        }
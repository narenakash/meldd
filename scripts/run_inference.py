#!/usr/bin/env python3
"""
Inference script for melanoma diagnosis using trained models.
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, List

import torch
import pandas as pd
import numpy as np

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.utils import load_config, setup_logging, set_seed
from src.stage2_transformer.models.lightning_module import MelanomaPredictor
from src.stage2_transformer.dataset import PatientDataset, collate_patient_data
from torch.utils.data import DataLoader


def run_inference(model_path: str,
                 test_csv: str,
                 features_dir: str,
                 config: Dict,
                 output_path: str = None) -> pd.DataFrame:
    """
    Run inference using trained transformer model.
    
    Args:
        model_path: Path to trained model checkpoint
        test_csv: Path to test CSV file
        features_dir: Directory containing features
        config: Configuration dictionary
        output_path: Optional path to save results
        
    Returns:
        DataFrame with predictions
    """
    # Load model
    model = MelanomaPredictor.load_from_checkpoint(model_path)
    model.eval()
    
    # Create dataset
    test_dataset = PatientDataset(
        test_csv, features_dir,
        max_lesions=config['stage2']['model']['max_sequence_length'],
        feature_dim=config['stage2']['model']['input_dim']
    )
    
    # Create data loader
    test_loader = DataLoader(
        test_dataset,
        batch_size=config['stage2']['training']['batch_size'],
        shuffle=False,
        num_workers=4,
        collate_fn=collate_patient_data
    )
    
    # Run inference
    all_predictions = []
    all_patient_ids = []
    
    with torch.no_grad():
        for batch in test_loader:
            patient_ids = batch['patient_ids']
            features = batch['features']
            mask = batch['mask']
            
            # Forward pass
            lesion_preds, patient_preds = model(features, mask)
            
            # Convert to probabilities
            patient_probs = torch.sigmoid(patient_preds).squeeze(-1)
            
            all_predictions.extend(patient_probs.cpu().numpy())
            all_patient_ids.extend(patient_ids)
    
    # Create results DataFrame
    results_df = pd.DataFrame({
        'patient_id': all_patient_ids,
        'melanoma_probability': all_predictions,
        'predicted_class': [1 if p > 0.5 else 0 for p in all_predictions]
    })
    
    # Save results if output path provided
    if output_path:
        results_df.to_csv(output_path, index=False)
        logging.info(f"Results saved to: {output_path}")
    
    return results_df


def ensemble_inference(model_paths: List[str],
                      test_csv: str,
                      features_dirs: List[str],
                      config: Dict,
                      output_path: str = None) -> pd.DataFrame:
    """
    Run ensemble inference using multiple fold models.
    
    Args:
        model_paths: List of model checkpoint paths
        test_csv: Path to test CSV file
        features_dirs: List of features directories for each fold
        config: Configuration dictionary
        output_path: Optional path to save results
        
    Returns:
        DataFrame with ensemble predictions
    """
    all_fold_predictions = []
    
    for i, (model_path, features_dir) in enumerate(zip(model_paths, features_dirs)):
        logging.info(f"Running inference with fold {i+1} model")
        
        fold_results = run_inference(model_path, test_csv, features_dir, config)
        all_fold_predictions.append(fold_results['melanoma_probability'].values)
    
    # Ensemble predictions (average)
    ensemble_predictions = np.mean(all_fold_predictions, axis=0)
    
    # Create results DataFrame
    patient_ids = pd.read_csv(test_csv)['patient_id'].unique()
    
    results_df = pd.DataFrame({
        'patient_id': patient_ids,
        'melanoma_probability': ensemble_predictions,
        'predicted_class': [1 if p > 0.5 else 0 for p in ensemble_predictions]
    })
    
    # Add individual fold predictions
    for i, fold_preds in enumerate(all_fold_predictions):
        results_df[f'fold_{i+1}_probability'] = fold_preds
    
    # Save results if output path provided
    if output_path:
        results_df.to_csv(output_path, index=False)
        logging.info(f"Ensemble results saved to: {output_path}")
    
    return results_df


def main():
    parser = argparse.ArgumentParser(description="Run inference with trained models")
    parser.add_argument("--config", type=str, default="configs/config.yaml",
                        help="Path to configuration file")
    parser.add_argument("--model-path", type=str,
                        help="Path to trained model checkpoint")
    parser.add_argument("--models-dir", type=str,
                        help="Directory containing fold models for ensemble")
    parser.add_argument("--test-csv", type=str, required=True,
                        help="Path to test CSV file")
    parser.add_argument("--features-dir", type=str,
                        help="Directory containing features (for single model)")
    parser.add_argument("--features-base-dir", type=str,
                        help="Base directory containing fold feature directories (for ensemble)")
    parser.add_argument("--output", type=str, default="predictions.csv",
                        help="Output CSV file for predictions")
    parser.add_argument("--ensemble", action="store_true",
                        help="Run ensemble inference using all fold models")
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Setup logging
    setup_logging(config['system']['logging_level'])
    logging.info("Starting inference")
    
    # Set seed
    set_seed(config['system']['seed'])
    
    if args.ensemble:
        # Ensemble inference
        if not args.models_dir or not args.features_base_dir:
            logging.error("--models-dir and --features-base-dir required for ensemble inference")
            sys.exit(1)
        
        # Find all fold models
        models_dir = Path(args.models_dir)
        model_paths = []
        features_dirs = []
        
        for fold in range(1, 6):
            fold_model_dir = models_dir / f"fold_{fold}"
            fold_features_dir = Path(args.features_base_dir) / f"fold_{fold}"
            
            if fold_model_dir.exists() and fold_features_dir.exists():
                # Find best model in fold directory
                model_files = list(fold_model_dir.glob("best_model*.ckpt"))
                if model_files:
                    model_paths.append(str(model_files[0]))
                    features_dirs.append(str(fold_features_dir))
                    logging.info(f"Found fold {fold} model: {model_files[0]}")
        
        if not model_paths:
            logging.error("No fold models found")
            sys.exit(1)
        
        # Run ensemble inference
        results = ensemble_inference(model_paths, args.test_csv, features_dirs, config, args.output)
        
        logging.info(f"Ensemble inference completed using {len(model_paths)} models")
        
    else:
        # Single model inference
        if not args.model_path or not args.features_dir:
            logging.error("--model-path and --features-dir required for single model inference")
            sys.exit(1)
        
        # Run single model inference
        results = run_inference(args.model_path, args.test_csv, args.features_dir, config, args.output)
        
        logging.info("Single model inference completed")
    
    # Print summary statistics
    logging.info("Prediction Summary:")
    logging.info(f"Total patients: {len(results)}")
    logging.info(f"Predicted melanoma cases: {results['predicted_class'].sum()}")
    logging.info(f"Melanoma rate: {results['predicted_class'].mean():.2%}")
    logging.info(f"Average probability: {results['melanoma_probability'].mean():.4f}")
    logging.info(f"Probability std: {results['melanoma_probability'].std():.4f}")


if __name__ == "__main__":
    main()